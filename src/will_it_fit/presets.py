"""Load the bundled preset file."""

from __future__ import annotations

import json
from importlib.resources import files
from typing import Any


def load_presets() -> dict[str, Any]:
    raw = files("will_it_fit").joinpath("data/presets.json").read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict) or "presets" not in data:
        raise ValueError("Preset file is missing a presets list.")
    return data
