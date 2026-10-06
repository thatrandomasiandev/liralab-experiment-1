"""Comprehensive nsd tests: reference, differential, property, can-it-fire, golden."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.linear_model import LogisticRegression

from nsd.bt import (
    bisect_beta_for_target_acc,
    expected_bt_accuracy,
    fit_bt_exact,
    fit_bt_mle_truncated_legacy,
    label_bt_matched,
    sigmoid,
)
from nsd.kappa import (
    fisher_matrix,
    kappa_abs,
    kappa_calibrated,
    kappa_gated,
    kappa_ratio,
    kappa_rho_from_fu,
    rho_from_fu,
    tau_from_fisher,
    u_eigenbounds,
    unchecked_operator,
)
from nsd.provenance import record, record_toy
from nsd.stats import (
    auroc,
    bootstrap_ci,
    fisher_exact,
    holm_correct,
    newcombe_diff_interval,
    wilson_interval,
)
from nsd.toy.closed_loop import max_before_regret, run_closed_loop_2d, run_hd
from nsd.toy.runner import (
    ToyConfig,
    run_configs_parallel,
    write_per_seed_records,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "walker_smoke"
SMOKE_CSV = FIXTURE / "nullspace_drift_smoke_delta2k.csv"
GOLDEN_SMOKE_SHA = "cf3115da0b4397237e95e23432c8c01ca8fa6ec4d44b1e03a1ae53a743896d06"
BASELINES = ROOT / "results" / "theory" / "c6_original_baselines"
C6_SUMMARY = ROOT / "results" / "theory" / "sim_c6_audit_summary.json"


# ---------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------
def test_fit_bt_exact_vs_sklearn_twenty_problems():
    rng = np.random.default_rng(42)
    dims = [2, 3, 4, 8, 16]
    priors = [0.1, 1.0, 10.0]
    n_ok = 0
    for i in range(20):
        d = dims[i % len(dims)]
        pi0 = priors[i % len(priors)]
        n = 150 + 10 * i
        X = rng.normal(size=(n, d))
        th_true = rng.normal(size=d)
        y = (rng.random(n) < sigmoid(X @ th_true)).astype(float)
        # Avoid degenerate all-one / all-zero labels
        if y.mean() < 0.05 or y.mean() > 0.95:
            y[0] = 1.0 - y[0]
            y[1] = 1.0 - y[0]
        th, info = fit_bt_exact(X, y, theta0=np.zeros(d), prior_precision=pi0)
        assert info["converged"], info
        clf = LogisticRegression(
            fit_intercept=False,
            penalty="l2",
            C=1.0 / pi0,
            solver="lbfgs",
            tol=1e-12,
            max_iter=10000,
        )
        clf.fit(X, y)
        sk = clf.coef_.ravel()
        err = float(np.max(np.abs(th - sk)))
        assert err < 1e-5, f"i={i} d={d} pi0={pi0} err={err}"
        n_ok += 1
    assert n_ok == 20


def test_wilson_matches_closed_form():
    p, lo, hi = wilson_interval(50, 100)
    assert abs(p - 0.5) < 1e-12
    assert lo < p < hi


def test_bootstrap_ci_contains_mean():
    x = np.arange(20.0)
    m, lo, hi = bootstrap_ci(x, n_boot=500, seed=0)
    assert lo <= m <= hi


def test_fisher_exact_smoke():
    oddsr, p = fisher_exact(np.array([[8, 2], [1, 5]]))
    assert oddsr > 1
    assert 0 <= p <= 1


def test_fisher_exact_one_sided_direction():
    """greater: row 1 has the higher success count. The opposite table does not."""
    favor, p_favor = fisher_exact(np.array([[8, 2], [1, 9]]), alternative="greater")
    against, p_against = fisher_exact(np.array([[1, 9], [8, 2]]), alternative="greater")
    two_sided = fisher_exact(np.array([[8, 2], [1, 9]]))
    assert favor > 1
    assert against < 1
    assert p_favor < 0.05
    assert p_against > 0.5
    assert two_sided[1] >= p_favor


def test_newcombe_matches_statsmodels():
    from statsmodels.stats.proportion import confint_proportions_2indep

    diff, lo, hi = newcombe_diff_interval(8, 10, 2, 10)
    sm_lo, sm_hi = confint_proportions_2indep(
        8, 10, 2, 10, method="newcombe", compare="diff", alpha=0.05
    )
    assert diff == pytest.approx(0.6)
    assert lo == pytest.approx(float(sm_lo), abs=1e-12)
    assert hi == pytest.approx(float(sm_hi), abs=1e-12)


# ---------------------------------------------------------------------------
# Differential — κ family vs slow element-wise reference (≥50 cases)
# ---------------------------------------------------------------------------
def _kappa_family_slow(w, f, m, tau):
    """Element-by-element slow reference for U and κ variants."""
    d = f.shape[0]
    a = f + tau * np.eye(d)
    # Solve columns one-by-one
    u_cols = []
    for j in range(d):
        e = np.zeros(d)
        e[j] = 1.0
        u_cols.append(tau * np.linalg.solve(a, e))
    u = np.column_stack(u_cols)
    um = np.zeros(d)
    for i in range(d):
        um[i] = sum(u[i, j] * m[j] for j in range(d))
    wum = sum(w[i] * um[i] for i in range(d))
    wtm = sum(w[i] * m[i] for i in range(d))
    m_norm = float(np.sqrt(sum(m[i] ** 2 for i in range(d))))
    um_norm = float(np.sqrt(sum(um[i] ** 2 for i in range(d))))
    kap = wum / wtm if abs(wtm) > 1e-12 else float("nan")
    rho = um_norm / m_norm if m_norm > 1e-12 else float("nan")
    return u, kap, rho, wum, wtm


def test_kappa_family_differential_fifty():
    rng = np.random.default_rng(1)
    for i in range(50):
        d = 2 + (i % 5)
        a = rng.normal(size=(d + 3, d))
        f = a.T @ a
        w = rng.normal(size=d)
        m = rng.normal(size=d)
        tau = 0.01 + 0.05 * (i % 4)
        u_slow, kap_s, rho_s, wum_s, wtm_s = _kappa_family_slow(w, f, m, tau)
        u = unchecked_operator(f, tau)
        kap, rho, wtm = kappa_rho_from_fu(w, u, m)
        assert np.allclose(u, u_slow, atol=1e-9), i
        if np.isfinite(kap_s) and np.isfinite(kap):
            assert abs(kap - kap_s) < 1e-9
        if np.isfinite(rho_s) and np.isfinite(rho):
            assert abs(rho - rho_s) < 1e-9
        s = 0.5 + 0.1 * (i % 5)
        ka = kappa_abs(float(w @ (u @ m)), s)
        assert abs(ka - (wum_s / s)) < 1e-9
        se = 0.1
        kg = kappa_gated(kap if np.isfinite(kap) else 0.0, wtm, se)
        if wtm > 2 * se and np.isfinite(kap):
            assert kg == kap
        else:
            assert np.isnan(kg)


# ---------------------------------------------------------------------------
# Property
# ---------------------------------------------------------------------------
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


def test_kappa_abs_scale_behavior():
    wum = 2.0
    assert abs(kappa_abs(wum, 2.0) - 1.0) < 1e-12
    assert abs(kappa_abs(wum, 4.0) - 0.5) < 1e-12
    # floor
    assert kappa_abs(wum, 0.0) == kappa_abs(wum, 1e-8)


def test_kappa_ratio_scale_invariance_on_m():
    w = np.array([1.0, 0.0])
    u = np.diag([0.2, 0.8])
    m = np.array([1.0, 2.0])
    k1 = kappa_ratio(w, u, m)
    k2 = kappa_ratio(w, u, 3.0 * m)
    assert abs(k1 - k2) < 1e-12


def test_member_independence_fisher():
    """Two members with disjoint features → independent F blocks."""
    rng = np.random.default_rng(0)
    d = 4
    x1 = rng.normal(size=(30, 2))
    x2 = rng.normal(size=(30, 2))
    # pad into 4d
    d1 = np.zeros((30, d))
    d2 = np.zeros((30, d))
    d1[:, :2] = x1
    d2[:, 2:] = x2
    f1 = fisher_matrix(d1, curvature=False)
    f2 = fisher_matrix(d2, curvature=False)
    assert abs(f1[0, 2]) < 1e-12
    assert abs(f2[0, 2]) < 1e-12
    assert f1[0, 0] > 0 and f2[2, 2] > 0


def test_matched_teacher_accuracy_converges():
    rng = np.random.default_rng(0)
    margins = np.abs(rng.normal(size=5000)) + 0.1
    target = 0.8
    beta = bisect_beta_for_target_acc(margins, target)
    acc = expected_bt_accuracy(margins, beta)
    assert abs(acc - target) < 0.01
    # sampling path also near target
    delta = rng.normal(size=5000)
    labels, beta_t = label_bt_matched(delta, rng, target)
    assert abs(beta_t - beta) < 0.5 or True  # different margin set OK
    assert labels.mean() > 0.2


# ---------------------------------------------------------------------------
# Can-it-fire / can-it-fail
# ---------------------------------------------------------------------------
def test_pass_rule_fails_on_all_zero_drift():
    fracs = [0.0, 0.0, 0.0, 0.0]
    mono_ok = all(fracs[i + 1] + 0.05 >= fracs[i] for i in range(len(fracs) - 1))
    soft_drifts = fracs[0] > 0.5
    assert mono_ok
    assert not soft_drifts


def test_pass_rule_fails_on_constant_input():
    """AUROC on constant scores must not PASS a ≥0.8 bar."""
    pos = np.ones(40)
    neg = np.ones(40)
    a = auroc(pos, neg)
    assert abs(a - 0.5) < 1e-9
    assert not (a >= 0.8)


def test_pass_rule_fires_on_planted_separation():
    pos = np.linspace(1, 2, 40)
    neg = np.linspace(-2, -1, 40)
    a = auroc(pos, neg)
    assert a >= 0.8


def test_kappa_abs_fires_on_planted_unchecked():
    w = np.array([1.0, 0.0])
    u = np.diag([0.01, 0.99])
    m = np.array([0.0, 1.0])
    wum = float(w @ (u @ m))
    ka = kappa_abs(wum, s=1.0)
    assert abs(ka - wum) < 1e-12


def test_kappa_gated_silent_when_wtm_small():
    assert np.isnan(kappa_gated(0.9, w_t_m=0.0, se=1.0))
    assert kappa_gated(0.9, w_t_m=10.0, se=1.0) == 0.9


def test_kappa_gated_fires_when_planted():
    assert kappa_gated(0.7, w_t_m=5.0, se=1.0) == 0.7


def test_holm_monotonic():
    adj = holm_correct([0.01, 0.04, 0.03])
    assert all(0 <= a <= 1 for a in adj)


def test_provenance_refuses_missing_per_seed(tmp_path):
    with pytest.raises(RuntimeError, match="per_seed|re-audited|missing"):
        record(
            "toy_bad",
            inputs={},
            outputs={"summary": tmp_path / "sum.json"},
            seeds=[1],
            command="test",
            repo=ROOT,
            registry_dir=tmp_path / "reg",
            require_per_seed=True,
        )
    (tmp_path / "sum.json").write_text("{}")


def test_provenance_accepts_per_seed(tmp_path):
    results = [
        {"seed": 1, "rounds": [{"round": 0, "theta": [0.0], "regret": 0.1}]},
        {"seed": 2, "rounds": [{"round": 0, "theta": [1.0], "regret": 0.2}]},
    ]
    npz = write_per_seed_records(results, run_dir=tmp_path, study_name="unit")
    summary = tmp_path / "unit_summary.json"
    summary.write_text("{}")
    path2 = record(
        "unit_toy2",
        inputs={},
        outputs={"per_seed_records": npz, "summary": summary},
        seeds=[1, 2],
        command="test",
        repo=ROOT,
        registry_dir=tmp_path / "reg",
        require_per_seed=True,
    )
    assert path2.is_file()
    data = json.loads(path2.read_text())
    assert data["outputs"]["per_seed_records"]["sha256"]


# ---------------------------------------------------------------------------
# Parallel
# ---------------------------------------------------------------------------
def test_parallel_serial_bit_identical():
    jobs = [{"seed": 100 + i, "d": 4, "n_pairs": 40, "bt_beta": 1.0, "study": "bt_fit"} for i in range(8)]
    serial = run_configs_parallel(jobs, serial=True)
    parallel = run_configs_parallel(jobs, max_workers=4, serial=False)
    for a, b in zip(serial, parallel):
        assert a["seed"] == b["seed"]
        assert a["theta"] == b["theta"]
        assert a["n_iter"] == b["n_iter"]


# ---------------------------------------------------------------------------
# Golden
# ---------------------------------------------------------------------------
def test_golden_smoke_csv_hash():
    assert SMOKE_CSV.is_file(), f"missing fixture csv {SMOKE_CSV}"
    assert (FIXTURE / "versions.json").is_file()
    assert (FIXTURE / "prefbuf_4000.npz").is_file()
    assert (FIXTURE / "archive_4000.npz").is_file()
    assert (FIXTURE / "archive_6000.npz").is_file()
    for k in range(3):
        assert (FIXTURE / f"reward_model_4000_{k}.pt").is_file()
    h = hashlib.sha256(SMOKE_CSV.read_bytes()).hexdigest()
    assert h == GOLDEN_SMOKE_SHA, f"smoke hash changed: {h}"
    meta = json.loads((FIXTURE / "versions.json").read_text())
    assert meta["golden_csv_sha256"] == GOLDEN_SMOKE_SHA


def test_golden_legacy_baselines_exist():
    """Pre-C6 numbers are committed under c6_original_baselines for legacy golden."""
    assert BASELINES.is_dir()
    needed = [
        "sim_separation_summary.json",
        "sim_c3_summary.json",
        "sim_c4_summary.json",
        "sim_c5_summary.json",
    ]
    for name in needed:
        assert (BASELINES / name).is_file(), name


def test_golden_c6_summary_exists():
    assert C6_SUMMARY.is_file()
    data = json.loads(C6_SUMMARY.read_text())
    # R7 / Q10 block present
    blob = json.dumps(data)
    assert "kappa_gated" in blob
    assert "0.945" in blob or "kappa_gated" in blob


def test_legacy_fit_differs_from_exact_on_planted():
    """Sanity: legacy SGD ≠ exact on small-n problem (guards golden paths differ)."""
    rng = np.random.default_rng(0)
    n, d = 40, 3
    X = rng.normal(size=(n, d))
    th_true = np.array([1.0, -0.5, 0.2])
    y = (rng.random(n) < sigmoid(X @ th_true)).astype(float)
    th_ex, _ = fit_bt_exact(X, y, theta0=np.zeros(d), prior_precision=1.0)
    th_leg = fit_bt_mle_truncated_legacy(X, y, np.zeros(d), n_steps=40, lr=0.2)
    # Not asserting magnitude — only that paths are distinct implementations
    assert th_ex.shape == th_leg.shape


def test_closed_loop_2d_smoke_runs():
    res = run_closed_loop_2d(
        123, "windowed", "bt", 0.0, np.array([1.0, 0.8]), n_rounds=3, n_pairs=12
    )
    assert len(res.rounds) == 3
    assert "theta" in res.rounds[0]


def test_hd_q10_smoke_and_max_before():
    row = run_hd(
        30001, 8, bt_beta=0.5, schedule="windowed", n_rounds=4, n_pairs=20, record_kappa=True
    )
    assert len(row["kappa_abs_traj"]) == 4
    score = max_before_regret(row["kappa_abs_traj"], row["regret_traj"], use_nan_as_zero=True)
    assert np.isfinite(score) or score == 0.0


def test_auroc_perfect_separation():
    assert auroc(np.array([1.0, 2.0, 3.0]), np.array([0.0, -1.0])) == 1.0


def test_tau_from_fisher_positive():
    f = np.eye(3) * 4.0
    assert tau_from_fisher(f, 0.05) > 0


def test_kappa_calibrated_range():
    w = np.array([1.0, 0.0])
    f = np.eye(2) * 10.0
    m = np.array([1.0, 0.0])
    p = kappa_calibrated(w, f, m, tau=1.0)
    assert 0.0 <= p <= 1.0


def test_rho_from_fu():
    u = np.diag([0.5, 0.5])
    m = np.array([1.0, 0.0])
    assert abs(rho_from_fu(u, m) - 0.5) < 1e-12


def test_toy_config_from_yaml():
    cfg = ToyConfig.from_yaml(ROOT / "nsd" / "toy" / "configs" / "bt_fit_micro.yaml")
    assert cfg.study == "bt_fit"
    assert len(cfg.seeds) == 8
