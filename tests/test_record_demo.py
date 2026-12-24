"""Demo recording edit (app/record_demo.py): which parts of the video stay. Owner: Nourhane."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("record_demo", ROOT / "app" / "record_demo.py")
record_demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(record_demo)


def test_waits_are_cut_but_their_start_and_end_stay():
    keep = record_demo.keep_segments([(10.0, 100.0), (150.0, 160.0)])
    assert keep == [(0.0, 12.0), (99.6, 152.0), (159.6, None)]


def test_short_waits_stay_and_overlapping_waits_merge():
    assert record_demo.keep_segments([(5.0, 8.0)]) == [(0.0, None)]
    keep = record_demo.keep_segments([(10.0, 50.0), (49.0, 90.0)])
    assert keep == [(0.0, 12.0), (89.6, None)]
