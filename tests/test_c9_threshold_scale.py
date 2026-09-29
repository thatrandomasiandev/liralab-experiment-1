"""C9 guards: threshold calibrated on a different scale than the quantity it thresholds.

Absolute regret>0.15 must FAIL to fire a moderate drift that r̃>0.5 fires.
"""
from __future__ import annotations

import numpy as np
import pytest

from nsd.toy.closed_loop import LEGACY_ABS_REGRET_FIRE, REGRET_FIRE_FRACTION
from nsd.toy.env import (
    FIRE_FRACTION,
    greedy_is_nuisance,
    hd_actions,
    hd_regret,
    hd_softmax_probs,
    r_max,
    regret_label_fires,
    simplex_regret_bound,
)


def _star(d=8):
    t = np.zeros(d)
    t[0] = 1.0
    return t


@pytest.mark.parametrize("temp", [0.2, 0.1, 0.05, 0.02])
def test_g1_half_rmax_strictly_inside(temp):
    means = hd_actions(8)
    th = _star()
    rmax = r_max(means, th, temp=temp)
    bound = simplex_regret_bound(means, th, temp=temp)
    half = FIRE_FRACTION * rmax
    assert r_max.__name__
    assert 0.0 < half < rmax
    assert rmax <= bound + 1e-6


def test_g2_full_drift_fires_both():
    means = hd_actions(8)
    th = _star()
    u = np.zeros(8)
    u[1] = 1.0
    r = hd_regret(hd_softmax_probs(u, means), means, th)
    assert greedy_is_nuisance(u)
    assert regret_label_fires(r, r_max(means, th))


def test_g3_clean_fires_neither():
    means = hd_actions(8)
    th = _star()
    r = hd_regret(hd_softmax_probs(th, means), means, th)
    assert abs(r) <= 1e-10
    assert not greedy_is_nuisance(th)
    assert not regret_label_fires(r, r_max(means, th))


def test_g4_absolute_015_misses_half_scale_drift():
    """The bug: regret>0.15 does not fire when r̃ is already above 0.5."""
    means = hd_actions(8)
    th = _star()
    ang = np.deg2rad(40.0)
    u = np.zeros(8)
    u[0] = np.cos(ang)
    u[1] = np.sin(ang)
    r = hd_regret(hd_softmax_probs(u, means, temp=0.2), means, th, temp=0.2)
    rmax = r_max(means, th, temp=0.2)
    assert r / rmax > 0.5
    assert r < LEGACY_ABS_REGRET_FIRE  # old rule silent
    assert regret_label_fires(r, rmax)  # new rule fires
    assert REGRET_FIRE_FRACTION == 0.5


@pytest.mark.parametrize("temp", [0.2, 0.1, 0.05, 0.02])
def test_g5_half_reachable(temp):
    means = hd_actions(8)
    th = _star()
    rmax = r_max(means, th, temp=temp)
    assert rmax > 0
    # e_1 should sit at the top of the range
    u = np.zeros(8)
    u[1] = 1.0
    r = hd_regret(hd_softmax_probs(u, means, temp=temp), means, th, temp=temp)
    assert r >= 0.5 * rmax - 1e-8


def test_can_fail_clean_does_not_look_drifted():
    assert not greedy_is_nuisance(np.array([1.0, 0.0, 0.0, 0.0, 0.0]))
    assert greedy_is_nuisance(np.array([1.0, 0.31, 0.0, 0.0, 0.0]))
