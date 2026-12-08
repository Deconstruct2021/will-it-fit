"""CLI exit codes and a couple of readable reports."""

import json

from will_it_fit.cli import main


def test_list_presets_and_version(capsys):
    assert main(["--list-presets"]) == 0
    listed = capsys.readouterr().out
    assert "llama-3.1-8b" in listed
    assert "flux-1-dev" in listed
    assert main(["--version"]) == 0
    assert "0.1.0" in capsys.readouterr().out


def test_sample_report_is_labelled_rough(capsys):
    code = main(
        ["--params", "27b", "--precision", "bf16", "--vram", "24", "--ram", "64", "--context", "32k"]
    )
    assert code == 0
    text = capsys.readouterr().out
    assert "Rough estimate. Not a measurement." in text
    assert "Fits with CPU offload" in text
    assert "Spills to RAM" in text
    assert "gqa8-h128" in text
    assert "not an exact prediction" in text


def test_json_report_and_usage_errors(capsys):
    assert main(["--preset", "sdxl-base", "--precision", "fp16", "--vram", "12", "--ram", "32", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] in ("full_gpu", "offload", "wont_fit")
    assert payload["rough_estimate"] is True
    assert payload["kind"] == "diffusion"

    assert main(["--params", "8b", "--precision", "nope", "--vram", "8", "--ram", "16"]) == 2
    assert "Unknown precision" in capsys.readouterr().err
    assert main(["--params", "8b", "--precision", "bf16"]) == 2
