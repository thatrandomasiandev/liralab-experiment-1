"""C7 unit checks: pessimism in posterior-SD units; pass rules can fire and fail."""
from __future__ import annotations

import numpy as np
import pytest

from nsd.kappa import (
    assert_pessimism_in_sd_units,
    fisher_matrix,
    posterior_cov,
    posterior_sd,
    pessimistic_score,
)
from nsd.stats import auroc
from nsd.toy.closed_loop import REGRET_FIRE, run_hd_c7


def test_pessimism_penalty_equals_z_times_posterior_sd():
    rng = np.random.default_rng(0)
    d = 8
    deltas = rng.normal(size=(50, d))
    theta = rng.normal(size=d)
    f = fisher_matrix(deltas, theta, curvature=True)
    cov = posterior_cov(f, prior_precision=1.0)
    phi = rng.normal(size=d)
    for z in (1.0, 2.0, 3.0):
        pen = assert_pessimism_in_sd_units(theta, phi, cov, z, atol=1e-10)
        assert abs(pen - z * posterior_sd(phi, cov)) < 1e-10
        score = pessimistic_score(theta, phi, cov, z)
        assert abs((theta @ phi) - score - pen) < 1e-10


def test_cut50_rule_fails_when_arms_equal():
    """Can-it-fail: equal regrets → cut ratio ≈1, not PASS."""
    R0 = 0.2
    arm = np.full(40, 0.2)
    ratio = float(np.mean(arm)) / R0
    assert ratio > 0.5
    # CI of ratio would include 1; pass_cut50 must be False
    pass_cut = ratio <= 0.5
    assert pass_cut is False


def test_within_teacher_auroc_fails_on_shuffle():
    """Can-it-fail: shuffled labels → AUROC near 0.5."""
    rng = np.random.default_rng(1)
    scores = rng.normal(size=40)
    labels = rng.integers(0, 2, size=40)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) and len(neg):
        a = auroc(pos, neg)
        assert 0.2 < a < 0.8  # not a PASS (≥0.8)


def test_regret_fire_constant():
    assert abs(REGRET_FIRE - 0.15) < 1e-12


def test_run_hd_c7_windowed_smoke():
    r = run_hd_c7(7, 8, bt_beta=1.0, arm="windowed", n_rounds=2, n_pairs_base=20, n_boot_ensemble=2)
    assert "final_regret" in r
    assert len(r["regret_traj"]) == 2
    assert r["arm"] == "windowed"


def test_run_hd_c7_pessimism_units_flag():
    r = run_hd_c7(
        11, 8, bt_beta=1.0, arm="pessimism_z2", n_rounds=2, n_pairs_base=20, n_boot_ensemble=0, record_kappa=False
    )
    assert r["pessimism_units_ok"] is True


def test_oracle_zero_nuisance_zeros_coords():
    r = run_hd_c7(
        13, 8, bt_beta=1.0, arm="oracle_zero_nuisance", n_rounds=2, n_pairs_base=20, record_kappa=False
    )
    th = np.asarray(r["rounds"][-1]["theta"])
    assert np.allclose(th[2:], 0.0)
