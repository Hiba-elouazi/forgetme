"""The demo page's look (app/fm_ui.py): it shows the numbers it is given and runs offline."""

import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

from forgetme.calibrate.controller import Check

_spec = importlib.util.spec_from_file_location(
    "fm_ui", Path(__file__).resolve().parents[1] / "app" / "fm_ui.py")
ui = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ui)

ROWS = [{"model": "Original", "forget_acc": 0.998, "test_acc": 0.9231, "membership_auc": 0.5124,
         "cost_vs_retrain": None, "seconds": 221.0},
        {"model": "Retrain (oracle)", "forget_acc": 0.93, "test_acc": 0.9225, "membership_auc": 0.5,
         "cost_vs_retrain": 1.0, "seconds": 205.1},
        {"model": "NegGrad+ (MRS live)", "forget_acc": 0.958, "test_acc": 0.9182,
         "membership_auc": 0.5062, "cost_vs_retrain": 0.1058, "seconds": 34.8}]


def test_cards_show_every_number_they_are_given():
    page = ui.model_cards(ROWS)
    for value in ("0.998", "0.9231", "0.5124", "0.930", "0.9182", "0.5062", "10.6%", "100.0%",
                  "221.0 s", "34.8 s"):
        assert value in page
    assert page.count('class="fm-card ') == 3 and page.count("fm-card live") == 1


def test_histograms_are_the_densities_the_page_always_drew():
    rng = np.random.default_rng(0)
    forget, never_seen = rng.exponential(.3, 500), rng.exponential(.5, 5000)
    edges, d_f, d_n = ui.hist_bins(forget, never_seen)
    assert len(edges) == 30 and edges[-1] == pytest.approx(np.log1p(never_seen.max()))
    expected, _ = np.histogram(np.log1p(forget), edges, density=True)
    assert np.allclose(d_f, expected) and (d_n * np.diff(edges)).sum() == pytest.approx(1.0)


def test_gap_chart_marks_the_band_and_the_stop():
    checks = [Check(50 * (k + 1), g, 0.02, 0.0, 0.99) for k, g in
              enumerate([0.049, 0.044, 0.041, 0.035, 0.033, 0.022, 0.025])]
    svg = ui.gap_svg(checks, 0.027, cap=600, stopped_at=350)
    assert "±0.027" in svg and "MRS stops · step 350" in svg
    assert svg.count("<circle") == 7 and svg.count('fill="#14b8a6"') == 2  # two checks in band
    live = ui.gap_svg(checks[:3], 0.027, cap=600, live=True)
    assert live.count('class="pt"') == 1  # while running, only the newest point animates


def test_page_needs_no_network():
    hero = ui.hero_html("e1_mvp", 0, 500, [("images to forget", "500")])
    for page in (ui.page_css(), hero):
        assert not re.search(r"(?:https?:)?//[a-z0-9.-]+\.[a-z]{2,}/", page)  # nothing fetched
    assert ui.font_faces().count("@font-face") == 3
    assert "fm-running" in ui.waiting_status("x")  # decorative motion pauses during a run
    assert "Forgetting,<br><em>audited.</em>" in hero and "500 images" in hero
