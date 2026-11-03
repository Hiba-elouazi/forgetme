"""Where each stored result ran (proposal 12.2: "the environment is recorded")."""

from __future__ import annotations

import json

LAPTOP = {"machine": "AMD64", "processor": "Intel64 Family 6 Model 142", "python": "3.12.10",
          "system": "Windows 11", "threads": "4", "torch": "2.14.1+cpu"}
CLOUD = {"machine": "x86_64", "processor": "x86_64", "python": "3.13.17",
         "system": "Linux 6.18", "threads": "4", "torch": "2.14.1+cu130"}


def _rows():
    return {
        "e1_mvp": [{"method": "original", "env": LAPTOP}, {"method": "retrain", "env": LAPTOP},
                   {"method": "original", "env": CLOUD}],
        "e2_random_05": [{"method": "original", "env": LAPTOP}],
        "e0_timing": [{"env": {**CLOUD, "threads": "2"}}],
        "e5_random_arms": [{"arm": "fixed"}, {"arm": "oracle"}],
    }


def test_rows_are_grouped_by_machine_with_their_sources():
    from forgetme.reporting.environments import report

    md = report(_rows())
    assert ("| Windows 11 | Intel64 Family 6 Model 142 | 3.12.10 | 2.14.1+cpu | 4 | "
            "e1_mvp (2), e2_random_05 (1) |") in md
    assert "| Linux 6.18 | x86_64 | 3.13.17 | 2.14.1+cu130 | 4 | e1_mvp (1) |" in md
    assert "| Linux 6.18 | x86_64 | 3.13.17 | 2.14.1+cu130 | 2 | e0_timing (1) |" in md


def test_sources_without_a_record_are_listed_not_hidden():
    from forgetme.reporting.environments import report

    md = report(_rows())
    assert "No environment record (1 source, 2 rows): e5_random_arms (2)." in md


def test_a_source_split_across_environments_is_named():
    from forgetme.reporting.environments import report

    assert ("Sources whose rows come from more than one environment record: e1_mvp."
            in report(_rows()))


def test_the_share_of_rows_with_a_record_is_stated():
    from forgetme.reporting.environments import report

    assert "5 of 7 rows carry an environment record" in report(_rows())


def test_build_writes_the_environment_summary(tmp_path):
    import pandas as pd

    from forgetme.reporting import build, store

    lines = [json.dumps(r) for r in _rows()["e0_timing"]]  # read by no other summary
    pd.DataFrame({"source": "e0_timing", "line": range(len(lines)), "row": lines}).to_parquet(
        tmp_path / store.STORE, index=False)
    out = tmp_path / "summary" / "environments.md"
    assert build.build(tmp_path) == [out]
    assert "e0_timing (1)" in out.read_text(encoding="utf-8")
