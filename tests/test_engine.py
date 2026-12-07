"""Hand-checked arithmetic for the memory estimate."""

import math

import pytest

from will_it_fit.engine import (
    GIB,
    RUNTIME_FIXED_BYTES,
    FitError,
    activation_bytes,
    bytes_per_param,
    diffusion_tokens,
    estimate,
    format_gib,
    heuristic_layers,
    kv_cache_bytes,
    parse_context,
    parse_count,
    parse_gib,
    place,
    precision_by_id,
    round_half_up,
    run,
)
from will_it_fit.presets import load_presets


def test_round_half_up_matches_common_positive_cases():
    assert round_half_up(0.5) == 1
    assert round_half_up(1.5) == 2
    assert round_half_up(2.5) == 3
    assert round_half_up(38.9062) == 39


def test_parse_parameter_counts_use_decimal_units():
    assert parse_count("27b") == 27_000_000_000
    assert parse_count("7.61B") == 7_610_000_000
    assert parse_count("123m") == 123_000_000
    assert parse_count("860M") == 860_000_000
    assert parse_count("512k") == 512_000
    assert parse_count("8_030_261_248") == 8_030_261_248
    assert parse_count("0.5b") == 500_000_000


def test_parse_context_uses_binary_k():
    assert parse_context("32k") == 32 * 1024
    assert parse_context("8K") == 8192
    assert parse_context("128k") == 131072
    assert parse_context("1m") == 1024 * 1024
    assert parse_context("8192") == 8192
    assert parse_context(4096) == 4096
    with pytest.raises(FitError):
        parse_context("2b")


def test_parse_gib_rejects_negatives():
    assert parse_gib("24") == 24
    assert parse_gib(1.5) == 1.5
    with pytest.raises(FitError):
        parse_gib(-1)


def test_precision_bytes_per_parameter():
    assert bytes_per_param(precision_by_id("fp32")) == 4
    assert bytes_per_param(precision_by_id("bf16")) == 2
    assert bytes_per_param(precision_by_id("fp16")) == 2
    assert bytes_per_param(precision_by_id("bfloat16")) == 2
    assert bytes_per_param(precision_by_id("fp8")) == 1
    assert bytes_per_param(precision_by_id("int8")) == 1
    assert bytes_per_param(precision_by_id("q4_0")) == 4.5 / 8
    assert bytes_per_param(precision_by_id("q5_0")) == 5.5 / 8
    assert bytes_per_param(precision_by_id("q6_k")) == 6.5625 / 8
    assert bytes_per_param(precision_by_id("q8_0")) == 8.5 / 8
    assert bytes_per_param(precision_by_id("Q4_K_M")) == 4.8944 / 8
    with pytest.raises(FitError):
        precision_by_id("fp4")


def test_llama_31_8b_bf16_weights_and_kv_cache_are_exact():
    params = 8_030_261_248
    weights = params * 2
    assert weights == 16_060_522_496
    kv, formula = kv_cache_bytes(32, 8, 128, 8192, 2)
    # 2 * 32 layers * 8 kv heads * 128 dim * 8192 tokens * 2 bytes
    assert kv == 2 * 32 * 8 * 128 * 8192 * 2
    assert kv == 1_073_741_824
    assert "8192" in formula
    kv_32k, _ = kv_cache_bytes(32, 8, 128, 32768, 2)
    assert kv_32k == 4 * GIB


def test_gemma2_9b_splits_the_cache_across_windows():
    # 21 layers at min(8192, 4096) and 21 layers at min(8192, 8192).
    # Per layer per token: 2 * 8 * 256 * 2 = 8192 bytes.
    expected = 21 * 8192 * (4096 + 8192)
    groups = [{"layers": 21, "window": 4096}, {"layers": 21, "window": 8192}]
    kv, _ = kv_cache_bytes(42, 8, 256, 8192, 2, groups)
    assert kv == expected
    assert kv == 2_113_929_216


def test_phi_window_caps_the_cache():
    groups = [{"layers": 32, "window": 2047}]
    capped, _ = kv_cache_bytes(32, 32, 96, 4096, 2, groups)
    short, _ = kv_cache_bytes(32, 32, 96, 2047, 2, groups)
    assert capped == short
    assert capped == 2 * 32 * 32 * 96 * 2047 * 2


def test_heuristic_layer_counts():
    assert heuristic_layers(8_000_000_000) == 39
    assert heuristic_layers(27_000_000_000) == 57
    assert 4 <= heuristic_layers(100_000_000) <= 256


def test_place_covers_the_three_verdicts_and_unified_memory():
    full = place(10, 10, 32, False)
    assert full["verdict"] == "full_gpu"
    assert full["spill_bytes"] == 0
    assert full["headroom_bytes"] == 0

    off = place(30, 24, 64, False)
    assert off["verdict"] == "offload"
    assert off["spill_bytes"] == 6
    assert off["gpu_bytes"] == 24

    over = place(100, 24, 32, False)
    assert over["verdict"] == "wont_fit"
    assert over["shortfall_bytes"] == 44

    ram_only = place(12, 0, 16, False)
    assert ram_only["verdict"] == "offload"
    assert ram_only["spill_bytes"] == 12

    unified = place(40, 24, 64, True)
    assert unified["verdict"] == "full_gpu"
    assert unified["spill_bytes"] == 0
    assert unified["headroom_bytes"] == 48

    unified_over = place(100, 24, 32, True)
    assert unified_over["verdict"] == "wont_fit"
    assert unified_over["shortfall_bytes"] == 44


def test_runtime_overhead_is_fixed_plus_five_percent():
    result = estimate(
        {
            "kind": "llm",
            "params": 1_000_000_000,
            "precision": "fp16",
            "context": 1,
            "kv_precision": "fp16",
            "vram_bytes": 100 * GIB,
            "ram_bytes": 100 * GIB,
            "architecture": {"layers": 4, "kv_heads": 1, "head_dim": 1},
        }
    )
    weights = 1_000_000_000 * 2
    overhead = RUNTIME_FIXED_BYTES + 0.05 * weights
    assert result["items"][0]["bytes"] == weights
    assert result["items"][2]["bytes"] == overhead


def test_partial_architecture_is_rejected_and_head_dim_can_be_derived():
    with pytest.raises(FitError):
        estimate(
            {
                "kind": "llm",
                "params": 1_000_000_000,
                "precision": "bf16",
                "context": 128,
                "vram_bytes": GIB,
                "ram_bytes": GIB,
                "architecture_overrides": {"layers": 8},
            }
        )
    result = estimate(
        {
            "kind": "llm",
            "params": 1_000_000_000,
            "precision": "bf16",
            "context": 128,
            "vram_bytes": 100 * GIB,
            "ram_bytes": GIB,
            "architecture_overrides": {"layers": 4, "hidden": 256, "heads": 8, "kv_heads": 2},
        }
    )
    assert result["architecture"]["head_dim"] == 32
    assert result["architecture"]["source"] == "user"


def test_custom_27b_bf16_offloads_on_a_24gb_gpu():
    presets = load_presets()
    result = run(
        {
            "params": "27b",
            "precision": "bf16",
            "vram_gib": 24,
            "ram_gib": 64,
            "context": "32k",
        },
        presets,
    )
    assert result["rough_estimate"] is True
    assert result["verdict"] == "offload"
    assert result["architecture"]["source"] == "heuristic"
    assert result["architecture"]["layers"] == 57
    assert result["architecture"]["kv_heads"] == 8
    assert result["architecture"]["head_dim"] == 128
    weights = 27_000_000_000 * 2
    kv = 2 * 57 * 8 * 128 * 32768 * 2
    overhead = RUNTIME_FIXED_BYTES + 0.05 * weights
    assert result["items"][0]["bytes"] == weights
    assert result["items"][1]["bytes"] == kv
    assert result["total_bytes"] == weights + kv + overhead
    assert result["spill_bytes"] == result["total_bytes"] - 24 * GIB
    assert result["layers_on_gpu"] is not None
    assert "gqa8-h128" in " ".join(result["assumptions"])
    assert format_gib(kv) == "7.13 GiB"


def test_q4_k_m_llama_8b_fits_in_8gib():
    presets = load_presets()
    result = run(
        {
            "preset": "llama-3.1-8b",
            "precision": "q4_k_m",
            "vram_gib": 8,
            "ram_gib": 16,
            "context": "8k",
        },
        presets,
    )
    params = 8_030_261_248
    weights = params * 4.8944 / 8
    kv = 1_073_741_824
    overhead = RUNTIME_FIXED_BYTES + 0.05 * weights
    assert result["verdict"] == "full_gpu"
    assert result["items"][0]["bytes"] == pytest.approx(weights)
    assert result["items"][1]["bytes"] == kv
    assert result["total_bytes"] == pytest.approx(weights + kv + overhead)
    assert result["spill_bytes"] == 0
    assert result["source"].startswith("https://")


def test_missing_context_defaults_and_is_labelled():
    result = run(
        {"params": "1b", "precision": "fp16", "vram_gib": 24, "ram_gib": 64},
        load_presets(),
    )
    assert result["shape"]["context"] == 4096
    assert any("defaulted to 4096" in item for item in result["assumptions"])


def test_diffusion_reference_activations_and_component_precision():
    tokens, formula = diffusion_tokens(512, 512, 1, 8, 1, False)
    assert tokens == 64 * 64
    assert "512" in formula
    act, _ = activation_bytes(tokens, 524288, 16)
    assert act == 2 * GIB

    sdxl_tokens, _ = diffusion_tokens(1024, 1024, 1, 8, 1, False)
    assert activation_bytes(sdxl_tokens, 163840, 16)[0] == int(2.5 * GIB)

    wan_tokens, _ = diffusion_tokens(832, 480, 81, 16, 4, True)
    assert wan_tokens == 52 * 30 * 21
    assert activation_bytes(wan_tokens, 131072, 16)[0] == 4_293_918_720

    presets = load_presets()
    fp16 = run(
        {"preset": "sd-1-5", "precision": "fp16", "vram_gib": 8, "ram_gib": 16},
        presets,
    )
    fp8 = run(
        {
            "preset": "sd-1-5",
            "precision": "fp8",
            "text_precision": "fp16",
            "vae_precision": "fp16",
            "vram_gib": 8,
            "ram_gib": 16,
        },
        presets,
    )
    assert fp16["items"][1]["bytes"] == fp8["items"][1]["bytes"] == 2 * GIB
    assert fp8["items"][0]["bytes"] < fp16["items"][0]["bytes"]
    unet = next(part for part in fp8["items"][0]["parts"] if part["id"] == "unet")
    clip = next(part for part in fp8["items"][0]["parts"] if part["id"] == "clip_l")
    assert unet["precision"] == "fp8"
    assert clip["precision"] == "fp16"
    assert fp16["shape"]["width"] == 512


def test_mixtral_weights_count_every_expert():
    result = run(
        {
            "preset": "mixtral-8x7b",
            "precision": "bf16",
            "vram_gib": 80,
            "ram_gib": 128,
            "context": "4k",
        },
        load_presets(),
    )
    assert result["items"][0]["bytes"] == 46_702_792_704 * 2
    assert result["items"][0]["bytes"] != 12_879_925_248 * 2
    assert any("mixture-of-experts" in item for item in result["assumptions"])


def test_gemma_and_phi_presets_honor_attention_windows():
    presets = load_presets()
    gemma = run(
        {
            "preset": "gemma-2-9b",
            "precision": "bf16",
            "vram_gib": 24,
            "ram_gib": 64,
            "context": "8192",
        },
        presets,
    )
    assert gemma["items"][1]["bytes"] == 2_113_929_216
    phi = run(
        {
            "preset": "phi-3-mini-4k",
            "precision": "bf16",
            "vram_gib": 8,
            "ram_gib": 16,
            "context": "4k",
        },
        presets,
    )
    assert phi["items"][1]["bytes"] == 2 * 32 * 32 * 96 * 2047 * 2


def test_llama_70b_bf16_does_not_fit_in_24_plus_64():
    result = run(
        {
            "preset": "llama-3.1-70b",
            "precision": "bf16",
            "vram_gib": 24,
            "ram_gib": 64,
            "context": "8k",
        },
        load_presets(),
    )
    assert result["verdict"] == "wont_fit"
    assert result["shortfall_bytes"] > 0
    assert math.isclose(
        result["total_bytes"],
        result["vram_bytes"] + result["ram_bytes"] + result["shortfall_bytes"],
    )
