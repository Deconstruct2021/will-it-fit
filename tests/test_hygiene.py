"""Keep the tree free of private details and tracking."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".venv", "__pycache__", ".pytest_cache", "will_it_fit.egg-info"}
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
BANNED = ("noreply", "/home/", "/Users/", "cursoragent")


def _files():
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP for part in path.parts):
            continue
        if path.name == "test_hygiene.py":
            continue
        yield path


def test_no_private_details_or_emails():
    for path in _files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert EMAIL.search(text) is None, path
        lowered = text.lower()
        for banned in BANNED:
            assert banned.lower() not in lowered, (path, banned)


def test_license_is_mit_and_names_only_the_author():
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in text
    assert "Copyright (c) 2026 Deconstruct" in text
    assert "@" not in text


def test_pages_do_not_load_third_party_scripts():
    for name in ("index.html", "formulas.html"):
        text = (ROOT / "web" / name).read_text(encoding="utf-8")
        assert "src=\"http" not in text
        assert "fonts.googleapis" not in text
        assert "googletag" not in text.lower()
        assert "analytics" not in text.lower()


def test_formula_docs_keep_the_worked_example():
    for relative in ("docs/formulas.md", "web/formulas.html"):
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert "gqa8-h128" in text
        assert "1,073,741,824" in text
        assert "4.8944" in text
        assert "512 MiB" in text
