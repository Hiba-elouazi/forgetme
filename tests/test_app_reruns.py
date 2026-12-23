"""Demo page reruns (app/streamlit_app.py): clicking a widget must not rescore every model.

Found in Nourhane's rehearsal on 23 Dec: each click reran the whole page and recomputed the
side-by-side table and histograms (tens of seconds on a laptop). Owner: Nourhane.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml
from streamlit.testing.v1 import AppTest

import forgetme.demo as demo
from forgetme.config import from_dict
from forgetme.runner import run

ROOT = Path(__file__).resolve().parents[1]


def _site(tmp_path: Path) -> Path:
    """A copy of the app next to a configs/ folder whose e1_mvp.yaml is a tiny synthetic run."""
    shutil.copytree(ROOT / "app", tmp_path / "app")
    cfg = {"experiment": "rerun_test", "dataset": "synthetic",
           "synthetic": {"n_train": 600, "n_test": 200, "seed": 3}, "splits": None,
           "model": {"epochs": 1, "batch_size": 64}, "forget": {"type": "random", "fraction": 0.05},
           "methods": [{"name": "original"}, {"name": "retrain"},
                       {"name": "finetune", "lr": 0.01, "steps": 4, "batch_size": 64}],
           "seeds": [0], "threads": 1, "timing_repeats": 1,
           "results_dir": str(tmp_path / "results"), "artifacts_dir": str(tmp_path / "artifacts")}
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "e1_mvp.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run(from_dict(cfg))
    return tmp_path / "app" / "streamlit_app.py"


def test_widget_clicks_do_not_rescore_the_models(tmp_path, monkeypatch):
    calls = {"panel": 0, "hists": 0}
    real_panel, real_hists = demo.panel, demo.loss_histograms

    def panel(case):
        calls["panel"] += 1
        return real_panel(case)

    def hists(case):
        calls["hists"] += 1
        return real_hists(case)

    monkeypatch.setattr(demo, "panel", panel)
    monkeypatch.setattr(demo, "loss_histograms", hists)
    at = AppTest.from_file(str(_site(tmp_path)), default_timeout=120)
    at.run()
    assert not at.exception
    first = dict(calls)
    assert first["panel"] >= 1
    at.radio[0].set_value("Fixed transferred budget").run()
    assert not at.exception
    assert calls == first
