"""Oracle sanity suite — environment whose metric must reward knowing the answer.

C8: corrected scale-invariant HD policy/regret must PASS; legacy scale-dependent
metric must FAIL the same oracle claims (guard against regressing to C7 confound).
"""
from __future__ import annotations

import numpy as np
import pytest

from nsd.toy.env import (
    ALPHA,
    hd_actions,
    hd_regret,
    hd_regret_legacy_vs_best_action,
    hd_softmax_probs,
    hd_softmax_probs_legacy_scale_dependent,
)


def _theta_star(d: int) -> np.ndarray:
    t = np.zeros(d)
    t[0] = 1.0
    return t


@pytest.mark.parametrize("d", [8, 32])
def test_s1_true_reward_regret_near_zero_corrected(d):
    means = hd_actions(d)
    th = _theta_star(d)
    pi = hd_softmax_probs(th, means)
    r = hd_regret(pi, means, th)
    assert abs(r) <= 1e-10, f"corrected regret(π★)={r}"


@pytest.mark.parametrize("d", [8, 32])
def test_s1_legacy_true_reward_regret_NOT_near_zero(d):
    """Can-it-fail on legacy: knowing θ★ must NOT look solved under old metric."""
    means = hd_actions(d)
    th = _theta_star(d)
    pi = hd_softmax_probs_legacy_scale_dependent(th, means)
    r = hd_regret_legacy_vs_best_action(pi, means, th)
    assert r > 0.05, f"legacy should stay random under θ★; got {r}"


@pytest.mark.parametrize("d", [8, 32])
def test_s2_uniform_near_max_corrected(d):
    means = hd_actions(d)
    th = _theta_star(d)
    n_a = means.shape[0]
    uni = np.ones(n_a) / n_a
    r_uni = hd_regret(uni, means, th)
    v = means @ th
    pi_star = hd_softmax_probs(th, means)
    r_max = float(pi_star @ v - v.min())  # pure worst action
    # With 4 equal quirks, uniform is ~0.62 of R_max; require ≥ half of max.
    assert r_uni >= 0.5 * r_max - 1e-12
    assert r_uni > 1e-3  # clearly worse than π★


def test_s3_scale_invariance_corrected():
    means = hd_actions(8)
    th = np.array([1.0, 0.8, 0.1, -0.2, 0.05, 0.0, 0.0, 0.0])
    th_star = _theta_star(8)
    r0 = hd_regret(hd_softmax_probs(th, means), means, th_star)
    for c in (0.1, 10.0):
        r = hd_regret(hd_softmax_probs(c * th, means), means, th_star)
        assert abs(r - r0) <= 1e-10, f"c={c}: {r} vs {r0}"


def test_s3_legacy_NOT_scale_invariant():
    means = hd_actions(8)
    th = np.array([1.0, 0.8, 0.1, -0.2, 0.05, 0.0, 0.0, 0.0])
    th_star = _theta_star(8)
    r_small = hd_regret_legacy_vs_best_action(
        hd_softmax_probs_legacy_scale_dependent(0.1 * th, means), means, th_star
    )
    r_big = hd_regret_legacy_vs_best_action(
        hd_softmax_probs_legacy_scale_dependent(10.0 * th, means), means, th_star
    )
    assert abs(r_small - r_big) > 0.01


def test_s4_zero_nuisance_beats_windowed_when_quirky_init():
    """Zeroing a junk quirk coordinate improves direction vs leaving it."""
    means = hd_actions(8)
    th_star = _theta_star(8)
    # Large weight on dim 2 (quirk action 2); mild clean + dim1.
    th_win = np.array([0.5, 0.2, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    th_zero = th_win.copy()
    th_zero[2:] = 0.0
    r_win = hd_regret(hd_softmax_probs(th_win, means), means, th_star)
    r_zero = hd_regret(hd_softmax_probs(th_zero, means), means, th_star)
    r_star = hd_regret(hd_softmax_probs(th_star, means), means, th_star)
    assert abs(r_star) <= 1e-10
    assert r_zero < r_win - 1e-6


def test_can_fail_uniform_oracle_fails_s1():
    means = hd_actions(8)
    th = _theta_star(8)
    uni = np.ones(5) / 5.0
    r = hd_regret(uni, means, th)
    assert r > 1e-3


def test_legacy_aliases_exist():
    assert hd_softmax_probs_legacy_scale_dependent is not None
    assert hd_regret_legacy_vs_best_action is not None
    assert ALPHA == 0.3
