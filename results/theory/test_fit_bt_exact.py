#!/usr/bin/env python3
"""Unit tests for fit_bt_exact (C6)."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from sim_separation import fit_bt_exact, fit_bt_mle_truncated_legacy, sigmoid


def test_matches_sklearn():
    rng = np.random.default_rng(0)
    n, d = 200, 3
    X = rng.normal(size=(n, d))
    th_true = rng.normal(size=d)
    p = sigmoid(X @ th_true)
    y = (rng.random(n) < p).astype(float)
    pi0 = 1.0
    th, info = fit_bt_exact(X, y, theta0=np.zeros(d), prior_precision=pi0)
    assert info["converged"], info
    clf = LogisticRegression(
        fit_intercept=False, penalty="l2", C=1.0 / pi0, solver="lbfgs", tol=1e-12, max_iter=5000
    )
    clf.fit(X, y)
    sk = clf.coef_.ravel()
    err = float(np.max(np.abs(th - sk)))
    assert err < 1e-5, f"sklearn mismatch err={err}, th={th}, sk={sk}"


def test_recovers_planted():
    rng = np.random.default_rng(1)
    th_star = np.array([1.0, -0.5, 0.3])
    n, d = 20000, 3
    X = rng.normal(size=(n, d))
    p = sigmoid(X @ th_star)
    y = (rng.random(n) < p).astype(float)
    th, info = fit_bt_exact(X, y, theta0=np.zeros(d), prior_precision=1e-4)
    assert info["converged"]
    err = float(np.linalg.norm(th - th_star))
    assert err < 0.05, f"planted recovery err={err}, th={th}"


def test_null_reverts_to_prior_not_warmstart():
    """Windowed-null: Δφ_2 ≡ 0 → θ̂_2 → 0 (prior), NOT warm start 0.8."""
    rng = np.random.default_rng(2)
    n = 500
    d1 = rng.normal(size=n)
    deltas = np.stack([d1, np.zeros(n)], axis=1)
    # labels from θ*=(1,0): depend only on Δφ_1
    p = sigmoid(d1)
    y = (rng.random(n) < p).astype(float)
    warm = np.array([1.0, 0.8])
    th, info = fit_bt_exact(deltas, y, theta0=warm, prior_precision=1.0)
    assert info["converged"], info
    assert abs(th[1]) < 0.05, f"θ2 should → prior 0, got {th[1]} (warm was 0.8)"
    th_leg = fit_bt_mle_truncated_legacy(deltas, y, warm, n_steps=60, lr=0.2)
    print(f"null test: exact θ2={th[1]:.4f}, legacy θ2={th_leg[1]:.4f}, ||g||={info['grad_norm']:.2e}")


if __name__ == "__main__":
    test_matches_sklearn()
    print("PASS (a) sklearn")
    test_recovers_planted()
    print("PASS (b) planted")
    test_null_reverts_to_prior_not_warmstart()
    print("PASS (c) null → prior")
    print("ALL UNIT TESTS PASSED")
