"""Memory-fit arithmetic shared by the CLI and mirrored in web/engine.js.

Keep web/engine.js in step with this module. The numbers are rough on purpose:
every result says so, and the assumptions list is part of the result.
"""

from __future__ import annotations

import math
from typing import Any

__version__ = "0.1.0"

GIB = 1024**3
RUNTIME_FIXED_BYTES = 512 * 1024 * 1024
RUNTIME_WEIGHT_FRACTION = 0.05
HEURISTIC_ID = "gqa8-h128"
HEURISTIC_LAYER_COEF = 20.0
HEURISTIC_LAYER_EXP = 0.32
HEURISTIC_KV_HEADS = 8
HEURISTIC_HEAD_DIM = 128
DEFAULT_CONTEXT = 4096
DEFAULT_BYTES_PER_TOKEN_FP16 = 262144
DEFAULT_SPATIAL_SCALE = 8
DEFAULT_TEMPORAL_SCALE = 1

# Whole-model bits/weight for K-quants and importance-matrix quants are the
# figures llama.cpp publishes for meta-llama/Llama-3.1-8B in
# tools/quantize/README.md. Block quants use the exact block size.
_GGUF_TABLE = (
    "Whole-model bits/weight published by llama.cpp for Llama-3.1-8B. "
    "Other models differ by a few percent because some tensors stay in a wider type."
)
_BLOCK = "Exact block size. A real GGUF is slightly larger when some tensors are left wider."

PRECISIONS: dict[str, dict[str, Any]] = {
    "fp32": {
        "id": "fp32",
        "label": "FP32",
        "bits_per_weight": 32.0,
        "family": "float",
        "note": "32-bit float. 4 bytes per parameter.",
    },
    "fp16": {
        "id": "fp16",
        "label": "FP16",
        "bits_per_weight": 16.0,
        "family": "float",
        "note": "16-bit float. 2 bytes per parameter.",
    },
    "bf16": {
        "id": "bf16",
        "label": "BF16",
        "bits_per_weight": 16.0,
        "family": "float",
        "note": "bfloat16. 2 bytes per parameter, same storage as FP16.",
    },
    "fp8": {
        "id": "fp8",
        "label": "FP8",
        "bits_per_weight": 8.0,
        "family": "float",
        "note": "8-bit float. 1 byte per parameter. Scale metadata is not added.",
    },
    "int8": {
        "id": "int8",
        "label": "INT8",
        "bits_per_weight": 8.0,
        "family": "integer",
        "note": "8-bit integer. 1 byte per parameter. Scale metadata is not added.",
    },
    "q8_0": {
        "id": "q8_0",
        "label": "GGUF Q8_0",
        "bits_per_weight": 8.5,
        "family": "gguf",
        "note": "Block quant: 32 weights and one 16-bit scale take 34 bytes (8.5 bits/weight). " + _BLOCK,
    },
    "q6_k": {
        "id": "q6_k",
        "label": "GGUF Q6_K",
        "bits_per_weight": 6.5625,
        "family": "gguf",
        "note": "K-quant block: 256 weights take 210 bytes (6.5625 bits/weight). " + _BLOCK,
    },
    "q5_k_m": {
        "id": "q5_k_m",
        "label": "GGUF Q5_K_M",
        "bits_per_weight": 5.7036,
        "family": "gguf",
        "note": _GGUF_TABLE,
    },
    "q5_0": {
        "id": "q5_0",
        "label": "GGUF Q5_0",
        "bits_per_weight": 5.5,
        "family": "gguf",
        "note": "Block quant: 32 weights and one 16-bit scale take 22 bytes (5.5 bits/weight). " + _BLOCK,
    },
    "q4_k_m": {
        "id": "q4_k_m",
        "label": "GGUF Q4_K_M",
        "bits_per_weight": 4.8944,
        "family": "gguf",
        "note": _GGUF_TABLE,
    },
    "q4_k_s": {
        "id": "q4_k_s",
        "label": "GGUF Q4_K_S",
        "bits_per_weight": 4.6672,
        "family": "gguf",
        "note": _GGUF_TABLE,
    },
    "q4_0": {
        "id": "q4_0",
        "label": "GGUF Q4_0",
        "bits_per_weight": 4.5,
        "family": "gguf",
        "note": "Block quant: 32 weights and one 16-bit scale take 18 bytes (4.5 bits/weight). " + _BLOCK,
    },
    "q3_k_m": {
        "id": "q3_k_m",
        "label": "GGUF Q3_K_M",
        "bits_per_weight": 3.9960,
        "family": "gguf",
        "note": _GGUF_TABLE,
    },
    "q2_k": {
        "id": "q2_k",
        "label": "GGUF Q2_K",
        "bits_per_weight": 3.1593,
        "family": "gguf",
        "note": _GGUF_TABLE,
    },
    "iq4_xs": {
        "id": "iq4_xs",
        "label": "GGUF IQ4_XS",
        "bits_per_weight": 4.4597,
        "family": "gguf",
        "note": _GGUF_TABLE,
    },
    "iq3_xxs": {
        "id": "iq3_xxs",
        "label": "GGUF IQ3_XXS",
        "bits_per_weight": 3.2548,
        "family": "gguf",
        "note": _GGUF_TABLE,
    },
    "iq2_xs": {
        "id": "iq2_xs",
        "label": "GGUF IQ2_XS",
        "bits_per_weight": 2.5882,
        "family": "gguf",
        "note": _GGUF_TABLE,
    },
}

_ALIASES = {
    "bfloat16": "bf16",
    "float16": "fp16",
    "f16": "fp16",
    "half": "fp16",
    "float32": "fp32",
    "f32": "fp32",
    "float8": "fp8",
    "e4m3": "fp8",
    "e5m2": "fp8",
    "q4km": "q4_k_m",
    "q4ks": "q4_k_s",
    "q5km": "q5_k_m",
    "q6": "q6_k",
    "q8": "q8_0",
    "q4": "q4_k_m",
    "q5": "q5_k_m",
    "q3": "q3_k_m",
    "q2": "q2_k",
}

_ROLES = ("denoiser", "text", "vae", "other")


class FitError(ValueError):
    """The request is missing something or asks for an unknown option."""


def round_half_up(value: float) -> int:
    """Round half away from zero for positive values, matching Math.round."""
    if value >= 0:
        return int(math.floor(value + 0.5))
    return int(math.ceil(value - 0.5))


def fmt_number(value: float) -> str:
    number = float(value)
    if math.isfinite(number) and abs(number - round(number)) < 1e-9:
        return str(int(round(number)))
    text = f"{number:.6f}".rstrip("0").rstrip(".")
    return text


def format_gib(n_bytes: float) -> str:
    from decimal import Decimal, ROUND_HALF_UP

    gib = Decimal(str(float(n_bytes))) / Decimal(GIB)
    decimals = 1 if abs(gib) >= 100 else 2
    quantum = Decimal("1").scaleb(-decimals)
    rounded = gib.quantize(quantum, rounding=ROUND_HALF_UP)
    if decimals == 1:
        return f"{rounded:,.1f} GiB"
    return f"{rounded:,.2f} GiB"


def format_count(params: float) -> str:
    number = float(params)
    if number >= 1_000_000_000:
        return f"{number / 1_000_000_000:.2f}B".replace(".00B", "B")
    if number >= 1_000_000:
        return f"{number / 1_000_000:.2f}M".replace(".00M", "M")
    if number >= 1_000:
        return f"{number / 1_000:.2f}K".replace(".00K", "K")
    return fmt_number(number)


def parse_count(text: str) -> int:
    """Parse a parameter count. 7b is 7e9, 123m is 123e6, and 512k is 512e3."""
    raw = str(text).strip().lower().replace("_", "").replace(",", "").replace(" ", "")
    if not raw:
        raise FitError("Parameter count is empty.")
    mult = 1.0
    if raw[-1] in "bmk":
        mult = {"b": 1_000_000_000, "m": 1_000_000, "k": 1_000}[raw[-1]]
        raw = raw[:-1]
    try:
        value = float(raw) * mult
    except ValueError as exc:
        raise FitError(f"Could not read parameter count {text!r}.") from exc
    if not math.isfinite(value) or value <= 0:
        raise FitError("Parameter count has to be a positive number.")
    return int(round_half_up(value))


def parse_context(text: str | int) -> int:
    """Parse a context length. 32k is 32768 and 1m is 1048576."""
    if isinstance(text, int) and not isinstance(text, bool):
        if text < 1:
            raise FitError("Context length has to be at least 1.")
        return text
    raw = str(text).strip().lower().replace("_", "").replace(",", "").replace(" ", "")
    if not raw:
        raise FitError("Context length is empty.")
    mult = 1.0
    if raw[-1] == "m":
        mult = float(1024**2)
        raw = raw[:-1]
    elif raw[-1] == "k":
        mult = 1024.0
        raw = raw[:-1]
    elif raw[-1] == "b":
        raise FitError("Context length uses k or m (32k, 1m), not b.")
    try:
        value = float(raw) * mult
    except ValueError as exc:
        raise FitError(f"Could not read context length {text!r}.") from exc
    if not math.isfinite(value) or value < 1:
        raise FitError("Context length has to be at least 1.")
    return int(round_half_up(value))


def parse_gib(text: str | float | int) -> float:
    """Parse a memory amount in GiB. The returned number is GiB, not bytes."""
    if isinstance(text, bool) or text is None:
        raise FitError("Memory amount is missing.")
    try:
        value = float(text)
    except (TypeError, ValueError) as exc:
        raise FitError(f"Could not read memory amount {text!r}.") from exc
    if not math.isfinite(value) or value < 0:
        raise FitError("Memory amount cannot be negative.")
    return value


def gib_to_bytes(gib: float) -> float:
    return float(gib) * GIB


def normalize_precision(name: str) -> str:
    key = str(name).strip().lower().replace("-", "_").replace(" ", "")
    key = _ALIASES.get(key, key)
    if key not in PRECISIONS:
        known = ", ".join(PRECISIONS)
        raise FitError(f"Unknown precision {name!r}. Known values: {known}.")
    return key


def precision_by_id(name: str) -> dict[str, Any]:
    return PRECISIONS[normalize_precision(name)]


def bytes_per_param(precision: dict[str, Any]) -> float:
    return float(precision["bits_per_weight"]) / 8.0


def heuristic_layers(params: int) -> int:
    billions = params / 1_000_000_000
    raw = HEURISTIC_LAYER_COEF * (billions ** HEURISTIC_LAYER_EXP)
    return min(256, max(4, round_half_up(raw)))


def heuristic_architecture(params: int) -> dict[str, Any]:
    return {
        "layers": heuristic_layers(params),
        "kv_heads": HEURISTIC_KV_HEADS,
        "head_dim": HEURISTIC_HEAD_DIM,
        "source": "heuristic",
        "heuristic_id": HEURISTIC_ID,
    }


def _positive_int(value: Any, label: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise FitError(f"{label} has to be a whole number.") from exc
    if number < 1:
        raise FitError(f"{label} has to be at least 1.")
    return number


def kv_token_layers(layers: int, context: int, kv_groups: list[dict[str, Any]] | None) -> tuple[float, str]:
    """Return (sum over layers of cache length, a formula fragment)."""
    if not kv_groups:
        return float(layers * context), f"{fmt_number(layers)} * {fmt_number(context)}"
    total_layers = 0
    weighted = 0
    parts: list[str] = []
    for group in kv_groups:
        count = _positive_int(group.get("layers"), "KV group layer count")
        window = group.get("window")
        if window is None:
            length = context
            parts.append(f"{fmt_number(count)} * {fmt_number(context)}")
        else:
            window_n = _positive_int(window, "Attention window")
            length = min(context, window_n)
            parts.append(
                f"{fmt_number(count)} * min({fmt_number(context)}, {fmt_number(window_n)})"
            )
        weighted += count * length
        total_layers += count
    if total_layers != layers:
        raise FitError(
            f"Attention windows cover {total_layers} layers, but the model has {layers}."
        )
    return float(weighted), " + ".join(parts)


def kv_cache_bytes(
    layers: int,
    kv_heads: int,
    head_dim: int,
    context: int,
    bytes_per_element: float,
    kv_groups: list[dict[str, Any]] | None = None,
) -> tuple[float, str]:
    weighted, fragment = kv_token_layers(layers, context, kv_groups)
    # K and V, each kv_heads * head_dim per layer per token.
    total = 2.0 * kv_heads * head_dim * bytes_per_element * weighted
    formula = (
        f"2 * {fmt_number(kv_heads)} * {fmt_number(head_dim)} * {fmt_number(bytes_per_element)}"
        f" * ({fragment})"
    )
    return total, formula


def runtime_overhead(weight_bytes: float) -> tuple[float, str]:
    total = RUNTIME_FIXED_BYTES + RUNTIME_WEIGHT_FRACTION * weight_bytes
    formula = f"{fmt_number(RUNTIME_FIXED_BYTES)} + {fmt_number(RUNTIME_WEIGHT_FRACTION)} * {fmt_number(weight_bytes)}"
    return total, formula


def diffusion_tokens(
    width: int,
    height: int,
    frames: int,
    spatial_scale: int,
    temporal_scale: int,
    causal_time: bool,
) -> tuple[int, str]:
    grid_w = int(math.ceil(width / spatial_scale))
    grid_h = int(math.ceil(height / spatial_scale))
    if causal_time:
        grid_t = 1 + (frames - 1) // temporal_scale
        time_formula = f"1 + floor(({fmt_number(frames)} - 1) / {fmt_number(temporal_scale)})"
    else:
        grid_t = int(math.ceil(frames / temporal_scale))
        time_formula = f"ceil({fmt_number(frames)} / {fmt_number(temporal_scale)})"
    tokens = grid_w * grid_h * grid_t
    formula = (
        f"ceil({fmt_number(width)} / {fmt_number(spatial_scale)})"
        f" * ceil({fmt_number(height)} / {fmt_number(spatial_scale)})"
        f" * {time_formula}"
    )
    return tokens, formula


def activation_bytes(tokens: int, bytes_per_token_fp16: float, activation_bits: float) -> tuple[float, str]:
    total = tokens * bytes_per_token_fp16 * (activation_bits / 16.0)
    formula = (
        f"{fmt_number(tokens)} * {fmt_number(bytes_per_token_fp16)}"
        f" * ({fmt_number(activation_bits)} / 16)"
    )
    return total, formula


def place(total: float, vram: float, ram: float, unified: bool) -> dict[str, Any]:
    if unified:
        pool = vram + ram
        if total <= pool:
            return {
                "verdict": "full_gpu",
                "gpu_bytes": total,
                "spill_bytes": 0.0,
                "shortfall_bytes": 0.0,
                "headroom_bytes": pool - total,
            }
        return {
            "verdict": "wont_fit",
            "gpu_bytes": pool,
            "spill_bytes": 0.0,
            "shortfall_bytes": total - pool,
            "headroom_bytes": 0.0,
        }
    if total <= vram:
        return {
            "verdict": "full_gpu",
            "gpu_bytes": total,
            "spill_bytes": 0.0,
            "shortfall_bytes": 0.0,
            "headroom_bytes": vram - total,
        }
    if total <= vram + ram:
        spill = total - vram
        return {
            "verdict": "offload",
            "gpu_bytes": vram,
            "spill_bytes": spill,
            "shortfall_bytes": 0.0,
            "headroom_bytes": ram - spill,
        }
    return {
        "verdict": "wont_fit",
        "gpu_bytes": vram,
        "spill_bytes": ram,
        "shortfall_bytes": total - vram - ram,
        "headroom_bytes": 0.0,
    }


def _verdict_label(verdict: str, unified: bool) -> str:
    if verdict == "full_gpu" and unified:
        return "Fits in unified memory"
    if verdict == "full_gpu":
        return "Fits fully on GPU"
    if verdict == "offload":
        return "Fits with CPU offload"
    return "Will not fit"


def _base_assumptions() -> list[str]:
    return [
        "Figures are GiB: 1 GiB = 1024^3 bytes. A tool that reports 24576 MiB is showing 24 GiB.",
        "The VRAM and RAM you entered are treated as fully usable. Nothing is set aside for the operating system or other programs.",
        "Batch size is 1. Speculative decoding, LoRA adapters, and vision towers are not included.",
        "Runtime overhead is a fixed 512 MiB plus 5% of the weight bytes, for allocator waste and scratch space. It is not a measurement of any framework.",
    ]


def _resolve_llm_architecture(
    params: int,
    preset_arch: dict[str, Any] | None,
    overrides: dict[str, Any],
) -> tuple[dict[str, Any], list[str], list[str]]:
    assumptions: list[str] = []
    warnings: list[str] = []
    arch = dict(preset_arch or {})
    user_keys = ("layers", "hidden", "heads", "kv_heads", "head_dim", "kv_groups")
    user_touched = False
    for key in user_keys:
        if overrides.get(key) not in (None, "", []):
            arch[key] = overrides[key]
            user_touched = True
    if arch.get("head_dim") in (None, "") and arch.get("hidden") and arch.get("heads"):
        hidden = _positive_int(arch["hidden"], "Hidden size")
        heads = _positive_int(arch["heads"], "Head count")
        if hidden % heads != 0:
            raise FitError(
                "Hidden size is not divisible by the head count. Pass head dim explicitly."
            )
        arch["head_dim"] = hidden // heads
    complete = all(arch.get(key) not in (None, "") for key in ("layers", "kv_heads", "head_dim"))
    provided = any(arch.get(key) not in (None, "", []) for key in user_keys)
    if complete:
        arch["layers"] = _positive_int(arch["layers"], "Layer count")
        arch["kv_heads"] = _positive_int(arch["kv_heads"], "KV head count")
        arch["head_dim"] = _positive_int(arch["head_dim"], "Head dim")
        if user_touched or not preset_arch:
            arch["source"] = "user" if user_touched else "request"
        else:
            arch["source"] = "preset"
        arch["heuristic_id"] = None
        return arch, assumptions, warnings
    if provided:
        raise FitError(
            "KV cache needs layer count, KV heads, and head dim (or hidden size and head count). "
            "Pass the full set, or pass none of them to use the rough heuristic."
        )
    guessed = heuristic_architecture(params)
    warnings.append(
        "KV cache uses a guessed architecture because layers and KV heads were not provided."
    )
    assumptions.append(
        "Architecture was not provided. KV cache uses the gqa8-h128 heuristic: "
        f"{guessed['kv_heads']} KV heads, head dim {guessed['head_dim']}, and "
        f"layers = round({fmt_number(HEURISTIC_LAYER_COEF)} x (params/1e9)^{fmt_number(HEURISTIC_LAYER_EXP)}), "
        "clamped to 4..256. The guess is aimed at Llama-like grouped-query models and is a poor fit "
        "for multi-head models and for multi-latent attention."
    )
    return guessed, assumptions, warnings


def _component_precision(
    role: str,
    main: dict[str, Any],
    text: dict[str, Any],
    vae: dict[str, Any],
) -> dict[str, Any]:
    if role == "text":
        return text
    if role == "vae":
        return vae
    return main


def estimate(request: dict[str, Any]) -> dict[str, Any]:
    """Estimate one fully specified request. `request` uses bytes and ids, not CLI text."""
    kind = request.get("kind")
    if kind not in ("llm", "diffusion"):
        raise FitError("Kind has to be llm or diffusion.")
    precision = precision_by_id(request["precision"])
    vram = float(request["vram_bytes"])
    ram = float(request["ram_bytes"])
    if vram < 0 or ram < 0:
        raise FitError("Memory amounts cannot be negative.")
    unified = bool(request.get("unified", False))
    assumptions = _base_assumptions()
    warnings: list[str] = []
    formula: dict[str, str] = {}
    items: list[dict[str, Any]] = []

    if kind == "llm":
        params = _positive_int(request["params"], "Parameter count")
        context = _positive_int(request.get("context", DEFAULT_CONTEXT), "Context length")
        kv_precision = precision_by_id(request.get("kv_precision") or "fp16")
        arch, arch_assumptions, arch_warnings = _resolve_llm_architecture(
            params,
            request.get("architecture"),
            request.get("architecture_overrides") or {},
        )
        assumptions.extend(arch_assumptions)
        warnings.extend(arch_warnings)
        weight = params * bytes_per_param(precision)
        formula["weights"] = (
            f"{fmt_number(params)} * {fmt_number(precision['bits_per_weight'])} / 8"
        )
        kv_bytes, kv_formula = kv_cache_bytes(
            arch["layers"],
            arch["kv_heads"],
            arch["head_dim"],
            context,
            bytes_per_param(kv_precision),
            arch.get("kv_groups"),
        )
        formula["kv_cache"] = kv_formula
        overhead, overhead_formula = runtime_overhead(weight)
        formula["overhead"] = overhead_formula
        items = [
            {
                "id": "weights",
                "label": "Weights",
                "bytes": weight,
                "detail": f"{format_count(params)} parameters at {precision['label']}",
            },
            {
                "id": "kv_cache",
                "label": "KV cache",
                "bytes": kv_bytes,
                "detail": (
                    f"{arch['layers']} layers, {arch['kv_heads']} KV heads, "
                    f"head dim {arch['head_dim']}, {context} tokens, {kv_precision['label']}"
                ),
            },
            {
                "id": "overhead",
                "label": "Runtime overhead",
                "bytes": overhead,
                "detail": "512 MiB plus 5% of the weight bytes",
            },
        ]
        assumptions.append(
            f"KV cache elements use {kv_precision['label']} "
            f"({fmt_number(kv_precision['bits_per_weight'])} bits each). "
            "Quantising the weights does not shrink the cache."
        )
        if precision["family"] == "gguf":
            assumptions.append(precision["note"])
        if kv_precision["family"] == "gguf" and kv_precision["id"] != precision["id"]:
            assumptions.append(kv_precision["note"])
        if arch.get("kv_groups"):
            assumptions.append(
                "Some layers use a shorter attention window. The cache length for those layers "
                "is the smaller of the context and that window. A runtime that allocates the full "
                "context anyway will use more."
            )
        if request.get("published_context") and context > int(request["published_context"]):
            warnings.append(
                "The context you entered is longer than the context length published for this preset "
                f"({int(request['published_context'])} tokens)."
            )
        moe = request.get("moe")
        if moe:
            assumptions.append(
                f"This is a mixture-of-experts model ({moe['experts']} experts, "
                f"{moe['active']} active on a token). Weight memory counts every expert, "
                "because the full set is loaded. Active parameters are a compute figure, not a memory figure."
            )
        other_bytes = kv_bytes + overhead
        layer_count = arch["layers"]
        meta_arch = {
            "layers": arch["layers"],
            "kv_heads": arch["kv_heads"],
            "head_dim": arch["head_dim"],
            "hidden": arch.get("hidden"),
            "heads": arch.get("heads"),
            "source": arch.get("source"),
            "heuristic_id": arch.get("heuristic_id"),
            "kv_groups": arch.get("kv_groups"),
        }
        shape_detail = {
            "params": params,
            "context": context,
            "kv_precision": kv_precision["id"],
        }
    else:
        components = request.get("components") or []
        if not components:
            raise FitError("A diffusion estimate needs at least one component.")
        text_precision = precision_by_id(request.get("text_precision") or precision["id"])
        vae_precision = precision_by_id(request.get("vae_precision") or precision["id"])
        activation_precision = precision_by_id(request.get("activation_precision") or "fp16")
        width = _positive_int(request.get("width", 1024), "Width")
        height = _positive_int(request.get("height", 1024), "Height")
        frames = _positive_int(request.get("frames", 1), "Frame count")
        spatial_scale = _positive_int(request.get("spatial_scale", DEFAULT_SPATIAL_SCALE), "Spatial scale")
        temporal_scale = _positive_int(
            request.get("temporal_scale", DEFAULT_TEMPORAL_SCALE), "Temporal scale"
        )
        causal_time = bool(request.get("causal_time", False))
        per_token = request.get("bytes_per_token_fp16")
        if per_token in (None, ""):
            per_token = DEFAULT_BYTES_PER_TOKEN_FP16
            warnings.append(
                "No activation calibration was provided. Using 256 KiB per token at FP16, which is only a placeholder."
            )
        per_token = float(per_token)
        if per_token <= 0:
            raise FitError("Activation bytes per token has to be positive.")
        parts = []
        weight = 0.0
        weight_formula_parts = []
        approximate = False
        for component in components:
            role = component.get("role") or "other"
            if role not in _ROLES:
                raise FitError(f"Unknown component role {role!r}.")
            count = _positive_int(component["params"], f"Parameter count for {component.get('name', 'component')}")
            chosen = _component_precision(role, precision, text_precision, vae_precision)
            part_bytes = count * bytes_per_param(chosen)
            weight += part_bytes
            name = str(component.get("name") or role)
            parts.append(
                {
                    "id": name,
                    "label": str(component.get("label") or name),
                    "role": role,
                    "bytes": part_bytes,
                    "params": count,
                    "precision": chosen["id"],
                    "approximate": bool(component.get("approximate", False)),
                    "note": component.get("note") or "",
                }
            )
            weight_formula_parts.append(
                f"{fmt_number(count)} * {fmt_number(chosen['bits_per_weight'])} / 8"
            )
            if component.get("approximate"):
                approximate = True
        formula["weights"] = " + ".join(weight_formula_parts)
        tokens, token_formula = diffusion_tokens(
            width, height, frames, spatial_scale, temporal_scale, causal_time
        )
        formula["tokens"] = token_formula
        act_bytes, act_formula = activation_bytes(
            tokens, per_token, float(activation_precision["bits_per_weight"])
        )
        formula["activations"] = act_formula
        overhead, overhead_formula = runtime_overhead(weight)
        formula["overhead"] = overhead_formula
        items = [
            {
                "id": "weights",
                "label": "Weights",
                "bytes": weight,
                "detail": f"{len(parts)} components",
                "parts": parts,
            },
            {
                "id": "activations",
                "label": "Activations",
                "bytes": act_bytes,
                "detail": (
                    f"{width}x{height}, {frames} frame{'s' if frames != 1 else ''}, {tokens} tokens"
                ),
            },
            {
                "id": "overhead",
                "label": "Runtime overhead",
                "bytes": overhead,
                "detail": "512 MiB plus 5% of the weight bytes",
            },
        ]
        assumptions.append(
            "Activation memory is the least certain line. It scales from a per-token constant and "
            "does not model a particular runtime's workspace."
        )
        assumptions.append(
            f"Activations are counted at {activation_precision['label']}. "
            "Quantising the weights does not change that term unless you pick another activation dtype."
        )
        assumptions.append(
            "Token count is ceil(width / spatial scale) x ceil(height / spatial scale) x time. "
            "Time is ceil(frames / temporal scale), or 1 + floor((frames - 1) / temporal scale) "
            "when causal time is set (the first frame is not packed with the ones after it)."
        )
        assumptions.append(
            "Runtimes that store the full attention matrix can use much more than this activation "
            "term, especially on long video. The estimate assumes a flash-attention style workspace."
        )
        if text_precision["id"] == precision["id"] and vae_precision["id"] == precision["id"]:
            assumptions.append(
                "Every component is counted at the selected precision. Text encoders and VAEs are "
                "often left at FP16 or BF16 while the denoiser is quantised."
            )
        if request.get("activation_calibration"):
            assumptions.append(str(request["activation_calibration"]))
        if approximate:
            warnings.append("At least one component size is marked approximate in the preset.")
        if request.get("activation_defaults_used"):
            warnings.append("Spatial scale, temporal scale, or the per-token constant came from the built-in defaults.")
        other_bytes = act_bytes + overhead
        layer_count = None
        meta_arch = None
        shape_detail = {
            "width": width,
            "height": height,
            "frames": frames,
            "tokens": tokens,
            "spatial_scale": spatial_scale,
            "temporal_scale": temporal_scale,
            "causal_time": causal_time,
            "bytes_per_token_fp16": per_token,
            "activation_precision": activation_precision["id"],
            "text_precision": text_precision["id"],
            "vae_precision": vae_precision["id"],
        }
        params = sum(part["params"] for part in parts)

    total = sum(item["bytes"] for item in items)
    placed = place(total, vram, ram, unified)
    layers_on_gpu = None
    if kind == "llm" and placed["verdict"] == "offload" and layer_count and items[0]["bytes"] > 0:
        room = max(0.0, vram - other_bytes)
        on_gpu = min(items[0]["bytes"], room)
        layers_on_gpu = min(layer_count, round_half_up(on_gpu / items[0]["bytes"] * layer_count))
        assumptions.append(
            "The layer split assumes weights spill before the KV cache when the cache and the "
            "overhead fit in VRAM, and that every layer is the same size. Embeddings make that inexact."
        )
    if placed["verdict"] == "full_gpu" and placed["headroom_bytes"] < RUNTIME_FIXED_BYTES and not unified:
        warnings.append("Headroom on the GPU is under 512 MiB. Fragmentation can push this over the edge.")
    if unified:
        assumptions.append(
            "Unified memory is one pool: the GPU and system figures are added together, and a fit "
            "is reported as fitting in that pool rather than as CPU offload."
        )
    label = _verdict_label(placed["verdict"], unified)
    summary = _summary(placed, total, vram, unified, layers_on_gpu, layer_count if kind == "llm" else None)

    return {
        "tool": "will-it-fit",
        "version": __version__,
        "rough_estimate": True,
        "kind": kind,
        "verdict": placed["verdict"],
        "verdict_label": label,
        "summary": summary,
        "items": items,
        "total_bytes": total,
        "vram_bytes": vram,
        "ram_bytes": ram,
        "unified": unified,
        "gpu_bytes": placed["gpu_bytes"],
        "spill_bytes": placed["spill_bytes"],
        "shortfall_bytes": placed["shortfall_bytes"],
        "headroom_bytes": placed["headroom_bytes"],
        "layers_on_gpu": layers_on_gpu,
        "layer_count": layer_count if kind == "llm" else None,
        "assumptions": assumptions,
        "warnings": warnings,
        "formula": formula,
        "architecture": meta_arch,
        "precision": {
            "id": precision["id"],
            "label": precision["label"],
            "bits_per_weight": precision["bits_per_weight"],
        },
        "shape": shape_detail,
        "params": params,
    }


def _summary(
    placed: dict[str, Any],
    total: float,
    vram: float,
    unified: bool,
    layers_on_gpu: int | None,
    layer_count: int | None,
) -> str:
    total_text = format_gib(total)
    if placed["verdict"] == "full_gpu" and unified:
        return f"The estimate is {total_text}, inside the unified pool."
    if placed["verdict"] == "full_gpu":
        return f"The estimate is {total_text}, inside the {format_gib(vram)} GPU."
    if placed["verdict"] == "offload":
        text = (
            f"The estimate is {total_text}. About {format_gib(placed['spill_bytes'])} "
            "spills into system RAM."
        )
        if layers_on_gpu is not None and layer_count:
            text += (
                f" About {layers_on_gpu} of {layer_count} layers of weights stay on the GPU."
            )
        return text
    return (
        f"The estimate is {total_text}. That is {format_gib(placed['shortfall_bytes'])} "
        "over the memory you entered."
    )


def _index_presets(presets: dict[str, Any]) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for preset in presets.get("presets", []):
        found[preset["id"]] = preset
    return found


def _parse_component_spec(text: str) -> dict[str, Any]:
    raw = text.strip()
    if "=" not in raw:
        raise FitError(f"Component {text!r} should look like name=2.6b or name=2.6b:denoiser.")
    name, rest = raw.split("=", 1)
    name = name.strip()
    if not name:
        raise FitError(f"Component {text!r} is missing a name.")
    role = "other"
    count_text = rest.strip()
    if ":" in count_text:
        count_text, role = count_text.split(":", 1)
        role = role.strip().lower()
    if role not in _ROLES:
        raise FitError(f"Unknown component role {role!r}. Use denoiser, text, vae, or other.")
    return {
        "name": name,
        "label": name,
        "role": role,
        "params": parse_count(count_text),
        "approximate": False,
        "note": "",
    }


def resolve(spec: dict[str, Any], presets: dict[str, Any]) -> dict[str, Any]:
    """Turn CLI or form input plus the preset file into an estimate() request and labels."""
    index = _index_presets(presets)
    preset_id = spec.get("preset") or None
    preset = None
    if preset_id:
        preset = index.get(str(preset_id))
        if preset is None:
            raise FitError(f"Unknown preset {preset_id!r}. Use --list-presets to see the ids.")
    kind = spec.get("kind") or (preset["kind"] if preset else None)
    component_specs = spec.get("components") or []
    if isinstance(component_specs, str):
        component_specs = [component_specs]
    parsed_components = [_parse_component_spec(item) for item in component_specs if str(item).strip()]
    params_text = spec.get("params")
    if preset and params_text not in (None, "") and parsed_components:
        raise FitError("Pass a preset, a parameter count, or components, not all of them.")
    if preset and params_text not in (None, "") and preset["kind"] == "llm":
        raise FitError("Pass a preset or a parameter count, not both.")
    if preset and parsed_components:
        raise FitError("Pass a preset or your own components, not both.")
    if kind is None:
        kind = "diffusion" if parsed_components else "llm"
    if kind == "llm" and parsed_components:
        raise FitError("Components are for diffusion models. Drop them, or set kind to diffusion.")
    if preset and spec.get("kind") and spec["kind"] != preset["kind"]:
        raise FitError(f"Preset {preset_id} is a {preset['kind']} model, not {spec['kind']}.")

    if spec.get("precision") in (None, ""):
        raise FitError("Precision is required.")
    precision = normalize_precision(spec["precision"])
    if spec.get("vram_gib") in (None, "") or spec.get("ram_gib") in (None, ""):
        raise FitError("VRAM and system RAM are both required.")
    vram_gib = parse_gib(spec["vram_gib"])
    ram_gib = parse_gib(spec["ram_gib"])

    request: dict[str, Any] = {
        "kind": kind,
        "precision": precision,
        "vram_bytes": gib_to_bytes(vram_gib),
        "ram_bytes": gib_to_bytes(ram_gib),
        "unified": bool(spec.get("unified", False)),
    }
    meta = {
        "name": "Custom LLM" if kind == "llm" else "Custom diffusion model",
        "preset_id": preset["id"] if preset else None,
        "source": preset.get("source") if preset else None,
        "params_note": preset.get("params_note") if preset else None,
    }

    if kind == "llm":
        if preset:
            params = int(preset["params"])
            meta["name"] = preset["name"]
            meta["params_note"] = preset.get("params_note")
            request["architecture"] = preset.get("architecture")
            request["published_context"] = preset.get("context_length")
            request["moe"] = preset.get("moe")
        elif params_text not in (None, ""):
            params = parse_count(params_text) if isinstance(params_text, str) else _positive_int(params_text, "Parameter count")
            request["architecture"] = None
        else:
            raise FitError("An LLM estimate needs a preset or a parameter count.")
        context_value = spec.get("context")
        if context_value in (None, ""):
            context = DEFAULT_CONTEXT
            meta["context_defaulted"] = True
        else:
            context = parse_context(context_value)
            meta["context_defaulted"] = False
        request["params"] = params
        request["context"] = context
        request["kv_precision"] = normalize_precision(spec.get("kv_precision") or "fp16")
        request["architecture_overrides"] = {
            "layers": spec.get("layers") or None,
            "hidden": spec.get("hidden") or None,
            "heads": spec.get("heads") or None,
            "kv_heads": spec.get("kv_heads") or None,
            "head_dim": spec.get("head_dim") or None,
        }
        for key, value in list(request["architecture_overrides"].items()):
            if value not in (None, ""):
                request["architecture_overrides"][key] = _positive_int(value, key)
    else:
        if preset:
            meta["name"] = preset["name"]
            components = preset["components"]
            activation = preset.get("activation") or {}
            defaults = preset.get("defaults") or {}
        elif parsed_components:
            components = parsed_components
            activation = {}
            defaults = {}
        else:
            raise FitError("A diffusion estimate needs a preset or at least one --component.")
        request["components"] = components
        request["text_precision"] = (
            normalize_precision(spec["text_precision"]) if spec.get("text_precision") else None
        )
        request["vae_precision"] = (
            normalize_precision(spec["vae_precision"]) if spec.get("vae_precision") else None
        )
        request["activation_precision"] = normalize_precision(spec.get("activation_precision") or "fp16")

        def pick_dim(key: str, fallback: int) -> int:
            value = spec.get(key)
            if value not in (None, ""):
                return _positive_int(value, key)
            if defaults.get(key) not in (None, ""):
                return _positive_int(defaults[key], key)
            return fallback

        request["width"] = pick_dim("width", 1024)
        request["height"] = pick_dim("height", 1024)
        request["frames"] = pick_dim("frames", 1)
        defaults_used = False
        if spec.get("spatial_scale") not in (None, ""):
            request["spatial_scale"] = _positive_int(spec["spatial_scale"], "Spatial scale")
        elif activation.get("spatial_scale"):
            request["spatial_scale"] = int(activation["spatial_scale"])
        else:
            request["spatial_scale"] = DEFAULT_SPATIAL_SCALE
            defaults_used = True
        if spec.get("temporal_scale") not in (None, ""):
            request["temporal_scale"] = _positive_int(spec["temporal_scale"], "Temporal scale")
        elif activation.get("temporal_scale"):
            request["temporal_scale"] = int(activation["temporal_scale"])
        else:
            request["temporal_scale"] = DEFAULT_TEMPORAL_SCALE
            defaults_used = True
        if spec.get("causal_time") not in (None, ""):
            request["causal_time"] = bool(spec.get("causal_time"))
        else:
            request["causal_time"] = bool(activation.get("causal_time", False))
        if spec.get("bytes_per_token_fp16") not in (None, ""):
            request["bytes_per_token_fp16"] = float(spec["bytes_per_token_fp16"])
        elif activation.get("bytes_per_token_fp16"):
            request["bytes_per_token_fp16"] = float(activation["bytes_per_token_fp16"])
        else:
            request["bytes_per_token_fp16"] = None
            defaults_used = True
        request["activation_calibration"] = activation.get("calibration")
        request["activation_defaults_used"] = defaults_used and not activation

    meta["vram_gib"] = vram_gib
    meta["ram_gib"] = ram_gib
    return {"request": request, "meta": meta}


def run(spec: dict[str, Any], presets: dict[str, Any]) -> dict[str, Any]:
    resolved = resolve(spec, presets)
    result = estimate(resolved["request"])
    result["name"] = resolved["meta"]["name"]
    result["preset_id"] = resolved["meta"]["preset_id"]
    result["source"] = resolved["meta"]["source"]
    result["params_note"] = resolved["meta"].get("params_note")
    if resolved["meta"].get("context_defaulted"):
        result["assumptions"].append(
            f"Context defaulted to {DEFAULT_CONTEXT} tokens because none was entered."
        )
        result["warnings"].append(f"Context defaulted to {DEFAULT_CONTEXT} tokens.")
    result["inputs"] = {
        "preset": result["preset_id"],
        "kind": result["kind"],
        "precision": result["precision"]["id"],
        "vram_gib": resolved["meta"]["vram_gib"],
        "ram_gib": resolved["meta"]["ram_gib"],
        "unified": result["unified"],
        "shape": result["shape"],
    }
    return result
