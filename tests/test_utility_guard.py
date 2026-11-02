"""Decision 0020: the utility guard fires on a drop of MORE than its limit, float rounding
aside (proposal 7.3, rule 6), and the arms can be re-decided from their stored curves."""

import pytest

from forgetme.calibrate.controller import Action, Check, Rules, decide, drop_exceeds
from forgetme.tune import select


def test_a_drop_of_exactly_the_limit_does_not_fire():
    # 0.995 - 0.985 == 0.010000000000000009 in floats: exactly 10 of 1,000 probe examples
    assert 0.995 - 0.985 > 0.01
    assert not drop_exceeds(0.995, 0.985, 0.01)
    assert drop_exceeds(0.995, 0.984, 0.01)  # 11 of 1,000
    assert not drop_exceeds(0.995, 0.975, 0.02) and drop_exceeds(0.995, 0.974, 0.02)
    assert not drop_exceeds(0.9964, 0.9864, 0.01)  # 5,000-example probe of tuning


@pytest.mark.parametrize("acc, fires", [(0.985, False), (0.984, True)])
def test_decide_applies_the_guard_at_more_than_one_point(acc, fires):
    rules = Rules(epsilon=0.01, original_probe_acc=0.995)
    d = decide([Check(50, g=0.5, probe_acc=0.995), Check(100, g=0.3, probe_acc=acc)], rules)
    assert (d.action is Action.REWIND and d.reason == "guard: utility") == fires
    if not fires:
        assert d.action is Action.CONTINUE


def test_tuning_keeps_a_setting_that_lost_exactly_one_point():
    rows = [{"w1": 0.1, "step": 5, "probe_acc": 0.9864}, {"w1": 0.2, "step": 5, "probe_acc": 0.99}]
    assert select(rows, orig_probe_acc=0.9964)["w1"] == 0.1


def _curves_and_arms(probe):
    """One trajectory as the store keeps it: 4 checks every 50 steps, 100 passes per step,
    monitor passes of 10 per check, retrain 10,000 passes; g never in band."""
    steps = [50, 100, 150, 200]
    variant = {"g": [0.5, 0.4, 0.3, 0.2], "tau": [0.01] * 4, "epsilon": 0.01,
               "delta_m": float("inf")}
    from forgetme.stopping import VARIANTS

    curve = {"experiment": "x", "seed": 0, "method": "finetune", "n_forget": 10,
             "steps": steps, "w1": [0.4, 0.3, 0.2, 0.1], "w1_log1p": [0.4, 0.3, 0.2, 0.1],
             "primary_metric": "w1_log1p", "ref_drift": [0.0] * 4, "probe_acc": probe,
             "orig_probe_acc": 0.995, **{name: dict(variant) for name, _, _ in VARIANTS}}
    rate, per_check, retrain = 100.0, 10.0, 10_000.0

    def row(arm, index, decided, reason, monitor):
        passes = rate * steps[decided] + (decided + 1) * per_check * monitor
        return {"experiment": "x", "seed": 0, "method": "finetune", "arm": arm,
                "index": index, "decided_at": decided, "reason": reason, "step": steps[index],
                "passes": passes, "cost_fraction": passes / retrain,
                "primary": curve["w1_log1p"][index], "w1": curve["w1"][index],
                "w1_log1p": curve["w1_log1p"][index], "primary_metric": "w1_log1p"}

    arms = [row("fixed", 1, 1, "budget", 0), row("oracle", 3, 3, "oracle", 0)]
    return curve, arms, row


def test_replay_from_curves_reproduces_stored_arms_and_finds_a_moved_guard():
    from forgetme.reporting.arms_replay import replay_trajectory
    from forgetme.stopping import GUARDS, VARIANTS

    # never a drop above 1 point: every MRS arm runs to the cap (budget)
    curve, arms, row = _curves_and_arms([0.995, 0.99, 0.99, 0.99])
    stored = arms + [row(n + s, 3, 3, "budget", 1) for n, _, _ in VARIANTS for s, _ in GUARDS]
    replayed = replay_trajectory(curve, stored)
    for r in stored:
        if r["arm"].startswith("mrs"):
            new = replayed[r["arm"]]
            assert (new["index"], new["decided_at"], new["reason"]) == (3, 3, "budget")
            assert new["passes"] == pytest.approx(r["passes"])
            assert new["cost_fraction"] == pytest.approx(r["cost_fraction"])
            assert new["primary"] == r["primary"]

    # exactly 1 point lost at check 1: the stored (pre-0020) arms fired there, the replay
    # does not; 2 points lost at check 3 fire the 1-point guard there instead
    curve, arms, row = _curves_and_arms([0.995, 0.985, 0.985, 0.975])
    stored = arms + [row(n, 0, 1, "guard: utility", 1) for n, _, _ in VARIANTS]
    replayed = replay_trajectory(curve, stored)
    new = replayed["mrs_classdiff_auc"]
    assert (new["decided_at"], new["reason"]) == (3, "guard: utility")
    assert new["passes"] == pytest.approx(100.0 * 200 + 4 * 10.0)
    assert replayed["mrs_classdiff_auc_guard2"]["reason"] == "budget"


def test_report_lists_the_arms_that_decide_differently():
    from forgetme.reporting.arms_replay import report
    from forgetme.stopping import VARIANTS

    curve, arms, row = _curves_and_arms([0.995, 0.985, 0.985, 0.975])
    stored = arms + [row(n, 0, 1, "guard: utility", 1) for n, _, _ in VARIANTS] + \
        [row(n + "_guard2", 3, 3, "budget", 1) for n, _, _ in VARIANTS]
    md = report({"x_arms": stored, "x_curves": [curve]})
    assert "8 MRS arms in the store; 4 decide differently" in md
    assert "| x | finetune | 0 | mrs_classdiff_auc | 100 / 50 (guard: utility) | " \
           "200 / 200 (guard: utility) | 0.4000 -> 0.1000 | 100.2% -> 200.4% |" in md
