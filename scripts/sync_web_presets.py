#!/usr/bin/env python3
"""Copy the packaged preset file into the static site."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "will_it_fit" / "data" / "presets.json"
TARGET = ROOT / "web" / "presets.json"


def main() -> None:
    TARGET.write_text(SOURCE.read_text(encoding="utf-8"), encoding="utf-8")


if __name__ == "__main__":
    main()
