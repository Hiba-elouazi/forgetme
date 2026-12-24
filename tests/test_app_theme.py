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


def test_case_stats_count_cached_models_only():
    names = ["Original", "Retrain (oracle)", "NegGrad+", "NegGrad+ (live)", "NegGrad+ (MRS live)"]
    stats = theme.case_stats(500, names, "random", 0.01, 0)
    assert stats[1][0] == "3"


def test_case_stats_percentage_only_where_fraction_applies():
    assert theme.case_stats(500, [], "random", 0.01, 0)[2][0] == "random 1%"
    assert theme.case_stats(500, [], "dev", 0.01, 0)[2][0] == "dev"
    assert theme.case_stats(500, [], "whole_class", 0.01, 0)[2][0] == "whole_class"


def test_app_requires_streamlit_with_container_keys():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"streamlit>=1.39"' in text


def test_hero_shows_the_robot_embedded():
    out = theme.hero("t", "s", "c", "a")
    assert "data:image/png;base64," in out
    assert "http" not in out.replace(SVG_NS, "")


def test_hero_falls_back_to_drawing_without_robot(tmp_path, monkeypatch):
    monkeypatch.setattr(theme, "ROBOT", tmp_path / "missing.png")
    assert "<svg" in theme.hero("t", "s", "c", "a")


def test_robot_moves_in_3d_unless_reduced_motion():
    theme.css.cache_clear()
    css = theme.css()
    assert "@keyframes fm-turn" in css and "perspective" in css
    assert "prefers-reduced-motion" in css


def test_config_choices_use_forward_slashes_on_windows():
    from pathlib import PureWindowsPath

    paths = [PureWindowsPath(r"configs\e2\atypical_01.yaml"), PureWindowsPath(r"configs\e1_mvp.yaml")]
    assert theme.config_choices(paths) == ["configs/e1_mvp.yaml", "configs/e2/atypical_01.yaml"]


def test_every_nav_link_has_a_streamlit_anchor():
    # Streamlit strips id attributes from st.markdown HTML; only st.header(anchor=) makes one.
    app = (ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    for anchor in ("side-by-side", "losses", "unlearn", "provenance"):
        assert f'anchor="{anchor}"' in app


def test_running_indicator_stays_visible():
    # Hiding Streamlit's header also hid "Running...": a page still loading looked broken.
    theme.css.cache_clear()
    css = theme.css()
    assert 'header[data-testid="stHeader"]' not in css.split("display:none")[0].rsplit("}", 1)[-1]
    assert "stStatusWidget" in css


def test_loss_hist_shows_the_tail_on_a_log_axis():
    """Most losses are near 0, so on a linear axis every panel is one spike and the
    forget set hides the never-seen bars (Nourhane's rehearsal). The panel uses a log
    count axis and draws the forget set as an outline over the filled never-seen bars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rng = np.random.default_rng(0)
    forget, never_seen = rng.exponential(0.05, 500), rng.exponential(0.2, 500)
    fig, ax = plt.subplots()
    theme.loss_hist(ax, forget, never_seen)
    assert ax.get_yscale() == "log"
    kinds = {type(p).__name__ for p in ax.patches}
    assert "Polygon" in kinds  # the forget set as a step outline
    assert "Rectangle" in kinds  # the never-seen examples as filled bars
    plt.close(fig)
