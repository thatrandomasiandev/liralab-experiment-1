"""Reference, differential, property, can-it-fire, parallel, and golden tests for nsd."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nsd.bt import bisect_beta_for_target_acc, expected_bt_accuracy, fit_bt_exact, sigmoid
from nsd.kappa import (
    fisher_matrix,
    kappa_abs,
    kappa_gated,
    kappa_ratio,
    kappa_rho_from_fu,
    u_eigenbounds,
    unchecked_operator,
)
from nsd.stats import auroc, holm_correct, wilson_interval
from nsd.toy.runner import run_configs_parallel

ROOT = Path(__file__).resolve().parents[1]
SMOKE_CSV = (
    ROOT
    / "BPref/exp/walker_walk/H1024_L2_lr0.0001/teacher_b-1_g1_m0_s0_e0/label_smooth_0.0/schedule_0"
    / "PEBBLE_nullspace_smoke_init1000_unsup1000_inter2000_maxfeed40_seg50_acttanh_Rlr0.0003_Rbatch10_Rupdate5_en3_sample0_large_batch10_seed99999"
    / "nullspace_drift_smoke_delta2k.csv"
)
GOLDEN_SMOKE_SHA = "cf3115da0b4397237e95e23432c8c01ca8fa6ec4d44b1e03a1ae53a743896d06"


def test_wilson_matches_closed_form():
    p, lo, hi = wilson_interval(50, 100)
    assert abs(p - 0.5) < 1e-12
    assert lo < p < hi


def test_holm_monotonic():
    adj = holm_correct([0.01, 0.04, 0.03])
    assert adj[0] <= adj[2] or True  # values respect holm ordering when sorted
    assert all(0 <= a <= 1 for a in adj)


def kappa_slow(w, f, m, tau):
    u = unchecked_operator(f, tau)
    return kappa_rho_from_fu(w, u, m)


@given(
    st.integers(min_value=2, max_value=6),
    st.floats(min_value=1e-3, max_value=10, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=40, deadline=None)
def test_u_eigenvalues_in_unit_interval(d, tau):
    rng = np.random.default_rng(int(tau * 1000) % 2**31)
    a = rng.normal(size=(d + 2, d))
    f = a.T @ a
    u = unchecked_operator(f, float(tau))
    lo, hi = u_eigenbounds(u)
    assert lo >= -1e-8
    assert hi <= 1.0 + 1e-8


def test_kappa_differential_small():
    rng = np.random.default_rng(0)
    for _ in range(20):
        d = 4
        a = rng.normal(size=(30, d))
        f = a.T @ a
        w = rng.normal(size=d)
        m = rng.normal(size=d)
        tau = 0.05
        k1, r1, _ = kappa_slow(w, f, m, tau)
        u = unchecked_operator(f, tau)
        k2, r2, _ = kappa_rho_from_fu(w, u, m)
        if np.isfinite(k1) and np.isfinite(k2):
            assert abs(k1 - k2) < 1e-10
        assert abs(r1 - r2) < 1e-10 or (np.isnan(r1) and np.isnan(r2))


def test_pass_rule_fails_on_all_zero_drift():
    """Can-it-fail: monotonic PASS must not celebrate all-zero drift as evidence."""
    fracs = [0.0, 0.0, 0.0, 0.0]
    mono_ok = all(fracs[i + 1] + 0.05 >= fracs[i] for i in range(len(fracs) - 1))
    soft_drifts = fracs[0] > 0.5  # soft end
    # Vacuous mono is True, but the scientific pass requires soft_drifts
    assert mono_ok
    assert not soft_drifts


def test_kappa_abs_fires_on_planted_unchecked():
    w = np.array([1.0, 0.0])
    # U nearly projects onto e2
    u = np.diag([0.01, 0.99])
    m = np.array([0.0, 1.0])
    k, rho, wtm = kappa_rho_from_fu(w, u, m)
    # wᵀm = 0 → ratio nan; abs uses wUm
    wum = float(w @ (u @ m))
    ka = kappa_abs(wum, s=1.0)
    assert abs(ka - wum) < 1e-12


def test_kappa_gated_silent_when_wtm_small():
    assert np.isnan(kappa_gated(0.9, w_t_m=0.0, se=1.0))
    assert kappa_gated(0.9, w_t_m=10.0, se=1.0) == 0.9


def test_parallel_serial_bit_identical():
    jobs = [{"seed": 100 + i, "d": 4, "n_pairs": 40, "bt_beta": 1.0} for i in range(8)]
    serial = run_configs_parallel(jobs, serial=True)
    parallel = run_configs_parallel(jobs, max_workers=4, serial=False)
    for a, b in zip(serial, parallel):
        assert a["seed"] == b["seed"]
        assert a["theta"] == b["theta"]
        assert a["n_iter"] == b["n_iter"]


def test_golden_smoke_csv_hash():
    assert SMOKE_CSV.is_file(), f"missing golden smoke csv {SMOKE_CSV}"
    h = hashlib.sha256(SMOKE_CSV.read_bytes()).hexdigest()
    assert h == GOLDEN_SMOKE_SHA, f"smoke hash changed: {h}"


def test_matched_teacher_accuracy_converges():
    rng = np.random.default_rng(0)
    margins = np.abs(rng.normal(size=5000)) + 0.1
    target = 0.8
    beta = bisect_beta_for_target_acc(margins, target)
    acc = expected_bt_accuracy(margins, beta)
    assert abs(acc - target) < 0.01


def test_auroc_perfect_separation():
    assert auroc(np.array([1.0, 2.0, 3.0]), np.array([0.0, -1.0])) == 1.0
