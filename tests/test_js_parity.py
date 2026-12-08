"""The browser port has to agree with the Python engine."""

import json
import subprocess
from pathlib import Path

import pytest

from will_it_fit.engine import PRECISIONS, run
from will_it_fit.presets import load_presets

ROOT = Path(__file__).resolve().parents[1]

CASES = [
    {"params": "27b", "precision": "bf16", "vram_gib": 24, "ram_gib": 64, "context": "32k"},
    {"params": "7.61b", "precision": "fp16", "vram_gib": 16, "ram_gib": 32, "context": "8k"},
    {
        "preset": "llama-3.1-8b",
        "precision": "q4_k_m",
        "vram_gib": 8,
        "ram_gib": 16,
        "context": "8k",
    },
    {
        "preset": "gemma-2-9b",
        "precision": "bf16",
        "vram_gib": 24,
        "ram_gib": 64,
        "context": 8192,
    },
    {
        "preset": "phi-3-mini-4k",
        "precision": "q8_0",
        "vram_gib": 4,
        "ram_gib": 16,
        "context": "4k",
    },
    {
        "preset": "mixtral-8x7b",
        "precision": "q4_k_m",
        "vram_gib": 24,
        "ram_gib": 64,
        "context": "32k",
    },
    {
        "preset": "llama-3.1-70b",
        "precision": "bf16",
        "vram_gib": 24,
        "ram_gib": 64,
        "context": "8k",
    },
    {"preset": "sd-1-5", "precision": "fp16", "vram_gib": 8, "ram_gib": 16},
    {
        "preset": "sdxl-base",
        "precision": "fp16",
        "vram_gib": 12,
        "ram_gib": 32,
    },
    {
        "preset": "flux-1-dev",
        "precision": "fp8",
        "text_precision": "bf16",
        "vae_precision": "bf16",
        "vram_gib": 24,
        "ram_gib": 64,
        "width": 1024,
        "height": 1024,
    },
    {"preset": "wan2.1-t2v-1.3b", "precision": "bf16", "vram_gib": 24, "ram_gib": 64},
    {
        "kind": "diffusion",
        "precision": "fp16",
        "vram_gib": 12,
        "ram_gib": 32,
        "components": ["unet=2.6b:denoiser", "clip=123m:text", "vae=84m:vae"],
        "width": 768,
        "height": 768,
        "frames": 1,
    },
    {
        "params": "8b",
        "precision": "bf16",
        "vram_gib": 24,
        "ram_gib": 0,
        "context": 4096,
        "unified": True,
    },
    {"params": "1b", "precision": "fp16", "vram_gib": 24, "ram_gib": 64},
]


def _node_results(cases, presets):
    script = """
const fs = require("fs");
const engine = require("./web/engine.js");
const input = JSON.parse(fs.readFileSync(0, "utf8"));
const out = input.cases.map((spec) => engine.run(spec, input.presets));
process.stdout.write(JSON.stringify(out));
"""
    completed = subprocess.run(
        ["node", "-e", script],
        input=json.dumps({"cases": cases, "presets": presets}),
        text=True,
        capture_output=True,
        cwd=ROOT,
        check=False,
    )
    if completed.returncode != 0:
        raise AssertionError(completed.stderr)
    return json.loads(completed.stdout)


def test_precision_table_matches():
    script = """
const engine = require("./web/engine.js");
const rows = Object.values(engine.PRECISIONS).map((item) => [item.id, item.bits_per_weight, item.label]);
process.stdout.write(JSON.stringify(rows));
"""
    completed = subprocess.run(["node", "-e", script], text=True, capture_output=True, cwd=ROOT, check=True)
    rows = {item[0]: item for item in json.loads(completed.stdout)}
    assert set(rows) == set(PRECISIONS)
    for key, precision in PRECISIONS.items():
        assert rows[key][1] == pytest.approx(precision["bits_per_weight"])
        assert rows[key][2] == precision["label"]


def test_browser_engine_matches_python_on_shared_cases():
    presets = load_presets()
    js_results = _node_results(CASES, presets)
    assert len(js_results) == len(CASES)
    for spec, js in zip(CASES, js_results):
        py = run(spec, presets)
        assert js["verdict"] == py["verdict"], spec
        assert js["verdict_label"] == py["verdict_label"]
        assert js["total_bytes"] == pytest.approx(py["total_bytes"], rel=1e-9, abs=1e-4)
        assert js["spill_bytes"] == pytest.approx(py["spill_bytes"], rel=1e-9, abs=1e-4)
        assert js["shortfall_bytes"] == pytest.approx(py["shortfall_bytes"], rel=1e-9, abs=1e-4)
        assert js["layers_on_gpu"] == py["layers_on_gpu"]
        assert js["params"] == py["params"]
        assert [item["bytes"] for item in js["items"]] == pytest.approx(
            [item["bytes"] for item in py["items"]], rel=1e-9, abs=1e-4
        )
        assert [item["detail"] for item in js["items"]] == [item["detail"] for item in py["items"]]
        assert js["assumptions"] == py["assumptions"]
        assert js["warnings"] == py["warnings"]
        if py["architecture"] is None:
            assert js["architecture"] is None
        else:
            for key in ("layers", "kv_heads", "head_dim", "source", "heuristic_id"):
                assert js["architecture"][key] == py["architecture"][key]
