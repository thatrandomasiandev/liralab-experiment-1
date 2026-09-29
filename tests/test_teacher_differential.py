"""Differential: nsd teachers match BPref.reward_model helpers on random batches."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "BPref"))

from nsd.bt import bisect_beta_for_target_acc, expected_bt_accuracy, sigmoid  # noqa: E402


def test_bisect_bit_identical_to_reward_model():
    from reward_model import RewardModel

    rng = np.random.default_rng(0)
    for _ in range(50):
        m = np.abs(rng.normal(size=rng.integers(5, 200))) + 1e-3
        target = float(rng.uniform(0.55, 0.95))
        b_nsd = bisect_beta_for_target_acc(m, target)
        b_rm = RewardModel.bisect_beta_for_target_acc(m, target)
        assert abs(b_nsd - b_rm) < 1e-12
        a1 = expected_bt_accuracy(m, b_nsd)
        a2 = RewardModel.expected_bt_accuracy(m, b_rm)
        assert abs(a1 - a2) < 1e-12


def test_sigmoid_matches():
    from reward_model import RewardModel

    x = np.linspace(-20, 20, 1000)
    assert np.max(np.abs(sigmoid(x) - RewardModel._sigmoid(x))) < 1e-12
