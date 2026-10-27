"""H6: the MRS controller's rules, the offline replay and the E5 arms."""

import numpy as np
import pytest
import torch

from forgetme.calibrate.arms import (
    class_matched_error,
    fixed_budget,
    oracle_select,
    scrub_r_select,
)
from forgetme.calibrate.controller import (
    Action,
    Check,
    MRSController,
    Rules,
    decide,
    replay,
    replay_detail,
)
from forgetme.calibrate.indicator import GapResult
from forgetme.config import ModelConfig
from forgetme.data.datasets import to_dataset
from forgetme.models.train import init_and_train
from forgetme.unlearning.base import Budget, UnlearnRequest
from forgetme.unlearning.finetune import FineTune
from forgetme.unlearning.iterative import load_checkpoint


def _h(*gs, **kw):
    return [Check(step=10 * (i + 1), g=g, **kw) for i, g in enumerate(gs)]


RULES = Rules(epsilon=0.05, patience=2)


def test_continue_until_two_consecutive_checks_in_band():
    assert decide(_h(0.3), RULES).action is Action.CONTINUE
    assert decide(_h(0.3, 0.04), RULES).action is Action.CONTINUE
    assert decide(_h(0.3, 0.04, 0.2), RULES).action is Action.CONTINUE
    d = decide(_h(0.3, 0.04, -0.03), RULES)
    assert d.action is Action.STOP and d.reason == "in band"


def test_overshoot_rewinds_to_smallest_abs_gap():
    d = decide(_h(0.3, 0.02, 0.1, -0.2), RULES)
    assert d.action is Action.REWIND and d.rewind_to == 1 and d.reason == "overshoot"


def test_guards_rewind_and_are_labelled():
    drift = decide(_h(0.3, 0.1, ref_drift=0.5), Rules(epsilon=0.05, delta_m=0.2))
    assert drift.action is Action.REWIND and drift.reason == "guard: reference drift"
    rules = Rules(epsilon=0.05, original_probe_acc=0.95)
    hist = [Check(10, 0.3, probe_acc=0.95), Check(20, 0.1, probe_acc=0.93)]
    d = decide(hist, rules)
    assert d.action is Action.REWIND and d.rewind_to == 1 and d.reason == "guard: utility"


def test_replay_matches_online_and_reports_the_cap():
    hist = _h(0.3, 0.2, 0.02, 0.1, -0.2, 0.0)
    assert replay(hist, RULES)[0] == 2  # overshoot at check 4 rewinds to check 2
    assert replay(_h(0.3, 0.2, 0.15), RULES) == (2, replay(_h(0.3, 0.2, 0.15), RULES)[1])
    assert replay(_h(0.3, 0.2, 0.15), RULES)[1].reason == "budget"


class ScriptedIndicator:
    """Stands in for N8: returns scripted gaps, one per check."""

    def __init__(self, gs):
        self.gs, self.i = list(gs), 0

    def gap(self, model):
        g, self.i = self.gs[self.i], self.i + 1
        return GapResult(g=g, tau=0.01, ref_drift=0.0, n_forget=25, n_ref=100)


def test_controller_drives_the_loop_and_restores_checkpoints_bit_identically(tiny, tmp_path):
    raw, s = tiny["raw"], tiny["splits"]
    ds = lambda ids: to_dataset(raw.x_train, raw.y_train, ids, tiny["mean"], tiny["std"])  # noqa: E731
    original = init_and_train("cnn_small", tiny["train"], ModelConfig(epochs=2, batch_size=64),
                              seed=0, threads=1).model
    req = UnlearnRequest(original, ds(s.train[:25]), ds(s.train[25:]), Budget(40, 5), 0)
    probe = ds(s.train[25:125])
    # gaps per check: 0.3, 0.02 (best), 0.1, -0.2 (overshoot) -> rewind to check 1
    mrs = MRSController(ScriptedIndicator([0.3, 0.02, 0.1, -0.2]), RULES, probe)
    res = FineTune(batch_size=64, threads=1, checkpoint_dir=tmp_path).unlearn(req, monitor=mrs)
    assert [c.step for c in mrs.history] == [5, 10, 15, 20]
    assert res.stopped_by == "monitor" and len(res.checkpoints) == 4
    restored = type(original)()
    blob = load_checkpoint(res.checkpoints[1], restored)
    assert blob["step"] == 10
    for a, b in zip(restored.state_dict().values(), res.model.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    assert res.cost.breakdown["monitor"] == pytest.approx(4 * (25 + 100 + 100) / 3)
    assert replay(mrs.history, RULES)[0] == 1  # offline replay agrees with the online run


def test_arms():
    assert fixed_budget([50, 100, 150, 200], 160) == 2
    with pytest.raises(ValueError):
        fixed_budget([50], 10)
    assert oracle_select([0.3, 0.1, 0.2]) == 1
    errors = np.array([1, 0, 0, 0, 1, 1])  # class 0: 0.25 error, class 1: 1.0
    labels = np.array([0, 0, 0, 0, 1, 1])
    assert class_matched_error(errors, labels, np.array([0, 0, 0, 1])) == pytest.approx(0.4375)
    assert scrub_r_select([0.0, 0.05, 0.12, 0.3], 0.1) == 2


def test_replay_detail_charges_up_to_the_decision():
    end, decided, d = replay_detail(_h(0.3, 0.02, 0.1, -0.2), RULES)
    assert (end, decided, d.reason) == (1, 3, "overshoot")  # ends at check 1, paid to 3
    assert replay_detail(_h(0.3, 0.04, -0.03), RULES)[:2] == (2, 2)
    assert replay_detail(_h(0.3, 0.2), RULES)[:2] == (1, 1)  # never stops: the cap


def test_drift_guard_patience_ignores_a_one_check_transient():
    rules = Rules(epsilon=0.05, delta_m=0.2, guard_patience=2)
    spike = [Check(10, 0.3, ref_drift=0.5), Check(20, 0.2, ref_drift=0.0)]
    assert decide(spike[:1], rules).action is Action.CONTINUE  # one check is not enough
    assert decide(spike, rules).action is Action.CONTINUE
    lasting = [Check(10, 0.3, ref_drift=0.5), Check(20, 0.2, ref_drift=0.4)]
    assert decide(lasting, rules).reason == "guard: reference drift"
