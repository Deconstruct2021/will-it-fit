"""The bundled preset file stays internally consistent and sourced."""

import json
from pathlib import Path

from will_it_fit.presets import load_presets

ROOT = Path(__file__).resolve().parents[1]
WEB_PRESETS = ROOT / "web" / "presets.json"


def test_presets_have_sources_architectures_and_unique_ids():
    data = load_presets()
    ids = [preset["id"] for preset in data["presets"]]
    assert len(ids) == len(set(ids))
    assert len(ids) >= 8
    for preset in data["presets"]:
        assert preset["source"].startswith("https://")
        assert preset["name"]
        assert preset["kind"] in ("llm", "diffusion")
        if preset["kind"] == "llm":
            arch = preset["architecture"]
            assert arch["layers"] >= 1
            assert arch["kv_heads"] >= 1
            assert arch["head_dim"] >= 1
            assert preset["params"] > 1_000_000
            groups = arch.get("kv_groups")
            if groups:
                assert sum(group["layers"] for group in groups) == arch["layers"]
                assert all(group["window"] >= 1 for group in groups)
        else:
            roles = {component["role"] for component in preset["components"]}
            assert "denoiser" in roles
            assert sum(component["params"] for component in preset["components"]) > 0
            activation = preset["activation"]
            assert activation["spatial_scale"] >= 1
            assert activation["bytes_per_token_fp16"] > 0


def test_published_llama_and_gemma_totals_match_the_notes():
    data = {preset["id"]: preset for preset in load_presets()["presets"]}
    assert data["llama-3.1-8b"]["params"] == 8_030_261_248
    assert data["llama-3.1-70b"]["params"] == 70_553_706_496
    assert data["llama-3.2-1b"]["params"] == 1_235_814_400
    assert data["gemma-2-2b"]["params"] == 590_118_912 + 2_024_517_888
    assert data["gemma-2-9b"]["params"] == 917_962_752 + 8_324_201_984
    assert data["gemma-2-27b"]["params"] == 1_180_237_824 + 26_047_480_320


def test_web_preset_copy_matches_the_package_file():
    packaged = json.loads((ROOT / "src" / "will_it_fit" / "data" / "presets.json").read_text(encoding="utf-8"))
    web = json.loads(WEB_PRESETS.read_text(encoding="utf-8"))
    assert web == packaged
