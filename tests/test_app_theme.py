"""Demo theme (app/theme.py): offline, fonts embedded, helpers escape their text. Owner: Nourhane."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("demo_theme", ROOT / "app" / "theme.py")
theme = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(theme)

SVG_NS = "http://www.w3.org/2000/svg"


def _helpers() -> list[str]:
    return [
        theme.nav([("Side by side", "side-by-side")]),
        theme.hero("Title", "Sentence.", "Unlearn live", "unlearn"),
        theme.stat_cards([("500", "examples to forget")]),
        theme.steps([("Load", "Original and retrained models.")]),
        theme.section_title("Step 4", "Side By Side", "side-by-side"),
    ]


def test_css_is_offline():
    theme.css.cache_clear()
    assert "http" not in theme.css().replace(SVG_NS, "")


def test_fonts_are_embedded():
    theme.css.cache_clear()
    css = theme.css()
    assert css.count("@font-face") >= 3
    assert "base64," in css


def test_helpers_are_offline():
    for out in _helpers():
        assert "http" not in out.replace(SVG_NS, "")


def test_helpers_escape_text():
    assert "&lt;b&gt;" in theme.stat_cards([("<b>", "x")])
    assert "&lt;b&gt;" in theme.steps([("<b>", "x")])
    assert "&amp;" in theme.section_title("a & b", "t", "x")


def test_steps_are_numbered_from_one():
    out = theme.steps([("a", "x"), ("b", "y")])
    assert ">1<" in out and ">2<" in out


def test_missing_font_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(theme, "FONTS", tmp_path)
    theme.css.cache_clear()
    with pytest.raises(FileNotFoundError):
        theme.css()
    theme.css.cache_clear()


def test_config_forces_dark_theme():
    text = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'base = "dark"' in text
