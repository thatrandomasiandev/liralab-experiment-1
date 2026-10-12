"""Numerical checks for the FLAP toy. Fixed seeds. No figure I/O."""

from __future__ import annotations

import numpy as np

from nsd.toy.flap_toy import (
    Z_NORMAL,
    assumption_failure,
    b_max_scalar,
    bernstein_radius,
    bernstein_root,
    coverage_of_fixed_influences,
    embed_influence_list,
    ensemble_herd,
    fit_bt,
    flap_b_scores,
    flap_b_terms,
    flap_scores,
    hand_comparator,
    label_sign,
    linearization_bound,
    newton_delta_theta,
    ols_leverage_identity,
    precompute,
    quad_penalty,
    r1_refit_check,
    r6_algebra,
    segment_versus_step,
    sigmoid,
)


def test_newton_sign_matches_one_label_gradient():
    # y = 1. Reversal must move theta against Delta, and the refit error
    # stays inside the third-derivative bound.
    deltas = np.array([[1.0], [0.5], [-0.4]])
    y = np.array([1.0, 1.0, 0.0])
    lam = 0.7
    fit = fit_bt(deltas, y, lam)
    assert fit.converged
    dtheta = newton_delta_theta(fit.H, deltas, y)
    assert label_sign(y)[0] == -1.0
    assert dtheta[0, 0] < 0.0
    y_flip = y.copy()
    y_flip[0] = 0.0
    refit = fit_bt(deltas, y_flip, lam, theta0=fit.theta)
    assert refit.converged
    err = float(np.linalg.norm(refit.theta - (fit.theta + dtheta[0])))
    assert err <= linearization_bound(deltas, lam, dtheta[0]) + 1e-9


def test_r1_formula_within_bound():
    stats = r1_refit_check()
    assert stats["max_err_over_bound"] <= 1.0 + 1e-9
    assert stats["median_param_err"] < 0.02
    assert stats["max_param_err"] < 0.05


def test_linearization_bound_scales_with_step_squared():
    deltas = np.ones((4, 2))
    small = np.array([0.1, 0.0])
    large = np.array([0.2, 0.0])
    b_small = linearization_bound(deltas, lam=1.0, delta_theta=small)
    b_large = linearization_bound(deltas, lam=1.0, delta_theta=large)
    assert abs(b_large / b_small - 4.0) < 1e-12


def test_diffuse_normal_covers_and_concentrated_normal_need_not():
    rng = np.random.default_rng(20261012)
    d_values = np.full(200, 0.15)
    d_values[::2] *= -1.0
    p = np.full(200, 0.2)
    diffuse = coverage_of_fixed_influences(d_values, p, rng, n_draws=3000)
    assert diffuse["max_abs_over_sigma"] < 0.25
    assert diffuse["coverage_normal"] >= 0.93
    assert diffuse["coverage_bernstein"] >= 0.95
    concentrated = coverage_of_fixed_influences(
        np.array([6.0, 0.01, -0.01]),
        np.array([0.5, 0.2, 0.2]),
        np.random.default_rng(1),
        n_draws=3000,
    )
    assert concentrated["max_abs_over_sigma"] > 1.0
    assert concentrated["coverage_bernstein"] >= 0.95
    # The normal multiplier is not the finite-sample guarantee in this regime.
    assert concentrated["z_bernstein"] > Z_NORMAL


def test_berstein_zero_variance_is_zero():
    assert bernstein_radius(0.0, 1.0) == 0.0
    # Sub-Gaussian limit: M = 0 gives t = sigma * sqrt(2 log(1/alpha)).
    sigma = 2.0
    t = bernstein_radius(sigma, 0.0, alpha=0.05)
    expected = sigma * np.sqrt(2.0 * np.log(20.0))
    assert abs(t - expected) < 1e-9


def test_precompute_matches_explicit_sum():
    rng = np.random.default_rng(4)
    deltas = rng.normal(size=(10, 3))
    y = (rng.random(10) < 0.5).astype(float)
    lam = 0.5
    fit = fit_bt(deltas, y, lam)
    p = rng.uniform(0.05, 0.4, size=10)
    v, M, _ = precompute(deltas, y, fit.H, p)
    s = label_sign(y)
    Hinv = np.linalg.inv(fit.H)
    v_explicit = Hinv @ (deltas.T @ (p * s))
    assert np.allclose(v, v_explicit)
    g = rng.normal(size=3)
    d_i = s * (deltas @ (Hinv @ g))
    # d_i(x) = s_i g^T H^{-1} Delta_i, so g^T v = sum p_i d_i.
    assert abs(float(g @ v) - float(p @ d_i)) < 1e-9
    quad = float(g @ M @ g)
    quad_explicit = float(np.sum(p * (1.0 - p) * d_i**2))
    assert abs(quad - quad_explicit) < 1e-8
    # p = 0 removes both the mean correction and the penalty.
    v0, M0, _ = precompute(deltas, y, fit.H, np.zeros(10))
    scores = flap_scores(g[None, :], fit.theta, v0, M0, z=1.64)
    assert abs(float(scores[0]) - float(g @ fit.theta)) < 1e-10


def test_ols_residual_is_one_minus_leverage():
    stats = ols_leverage_identity(np.random.default_rng(5))
    assert stats["abs_error"] < 1e-8
    assert 0.0 < stats["shrink"] < 1.0


def test_r6_match_and_quiet_direction():
    stats = r6_algebra(np.random.default_rng(6))
    assert stats["algebra_abs"] < 1e-8
    assert stats["penalty_gap_match"] < 1e-8
    # Heterogeneous flip variance: a quiet eigenvector of the flip Gram is
    # penalized by the Zhu matrix and barely by FLAP.
    assert stats["quiet_flap"] < 1e-8
    assert stats["quiet_zhu"] > 0.1


def test_ensemble_std_does_not_track_flip_influence():
    rng = np.random.default_rng(7)
    deltas = rng.normal(size=(15, 3))
    y = (rng.random(15) < sigmoid(deltas @ np.array([0.4, 0.0, -0.2]))).astype(float)
    queries = rng.normal(size=(12, 3))
    stats = ensemble_herd(deltas, y, lam=0.8, queries=queries, rng=rng)
    assert stats["max_pairwise_theta"] < 1e-6
    assert stats["max_pred_std"] < 1e-6
    assert stats["max_flip_influence"] > 0.05


def test_segment_penalty_dominates_and_split_is_not_unique():
    stats = segment_versus_step(np.random.default_rng(8))
    assert stats["gap"] >= -1e-9
    assert stats["split_gap"] > 1e-3


def test_hand_selector_separates_the_flip_axis():
    # Designed trajectories, not a searched seed. The trap feature is large
    # enough that the unpenalized score prefers it. FLAP should refuse it
    # and take the rare rewarded trajectory; sandwich should follow r-hat.
    hand = hand_comparator()
    assert hand["chosen_rhat"] == "trap"
    assert hand["chosen_SANDWICH"] == "trap"
    assert hand["chosen_ENSLCB"] == "trap"
    assert hand["chosen_ZHU"] == "safe"
    assert hand["chosen_FLAP"] == "rare"
    assert float(hand["true_FLAP"]) > float(hand["true_ZHU"])
    assert float(hand["true_ZHU"]) > float(hand["true_rhat"])
    assert float(hand["flap_pen_trap"]) > 5.0 * float(hand["sand_pen_trap"])


def test_bernstein_root_solves_the_quadratic():
    sigma = 1.7
    bound = 0.4
    alpha = 0.05
    t = bernstein_root(sigma, bound, alpha)
    log_term = float(np.log(1.0 / alpha))
    assert t > 0.0
    assert abs(t * t - 2.0 * (sigma * sigma + bound * t / 3.0) * log_term) < 1e-9
    # sigma = 0: the positive root is (2/3) B log(1/alpha), not the sharp zero.
    t0 = bernstein_root(0.0, 3.0, 0.05)
    assert abs(t0 - (2.0 / 3.0) * 3.0 * np.log(20.0)) < 1e-12
    assert bernstein_radius(0.0, 3.0) == 0.0


def test_cauchy_schwarz_and_b_max_scalar():
    rng = np.random.default_rng(11)
    deltas = rng.normal(size=(12, 4))
    y = (rng.random(12) < 0.5).astype(float)
    fit = fit_bt(deltas, y, lam=0.4)
    Hinv = np.linalg.inv(fit.H)
    g = rng.normal(size=4)
    d_i = label_sign(y) * (deltas @ (Hinv @ g))
    u = float(np.sqrt(g @ Hinv @ g))
    norms = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", deltas, Hinv, deltas), 0.0))
    assert np.all(np.abs(d_i) <= u * norms + 1e-8)
    p = np.full(12, 0.2)
    p[0] = 1e-4
    value = b_max_scalar(deltas, Hinv, p)
    assert isinstance(value, float)
    assert np.ndim(value) == 0
    assert abs(value - float(np.max(norms[p >= 1e-3]))) < 1e-12
    # One-dimensional embedding saturates Cauchy--Schwarz at the largest kept |d_i|.
    emb = embed_influence_list(np.array([0.2, -0.5, 0.1]), np.array([0.2, 0.2, 0.2]))
    assert isinstance(emb["b_max"], float)
    assert abs(emb["B"] - 0.5) < 1e-12


def test_flap_b_subtracts_the_algebraic_root():
    rng = np.random.default_rng(12)
    deltas = rng.normal(size=(8, 3))
    y = (rng.random(8) < 0.5).astype(float)
    fit = fit_bt(deltas, y, lam=0.5)
    p = np.full(8, 0.2)
    v, M, Hinv = precompute(deltas, y, fit.H, p)
    b_max = b_max_scalar(deltas, Hinv, p)
    assert isinstance(b_max, float)
    phi = rng.normal(size=3)
    terms = flap_b_terms(phi, M, Hinv, b_max)
    score = flap_b_scores(phi, fit.theta, v, M, Hinv, b_max)
    expected = float(phi @ fit.theta + phi @ v - terms["t"][0])
    assert abs(float(score[0]) - expected) < 1e-9
    # B(x) is the scalar times the H^{-1} norm, not a vector of per-label ranges.
    u = float(np.sqrt(phi @ Hinv @ phi))
    assert abs(float(terms["B"][0]) - u * b_max) < 1e-9
    assert terms["B"].shape == (1,)


def test_excluded_labels_break_cheap_coverage():
    stats = assumption_failure(n_draws=4000, seed=20261017)
    assert stats["max_abs_over_B"] > 1.0
    assert stats["jump_over_B"] > 1.0
    assert stats["coverage_flap_b"] < 0.95
    assert stats["coverage_bernstein"] >= 0.95
    assert isinstance(stats["b_max"], float)


def test_flap_penalty_nonnegative():
    rng = np.random.default_rng(9)
    deltas = rng.normal(size=(8, 3))
    y = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0])
    fit = fit_bt(deltas, y, lam=0.4)
    p = np.full(8, 0.2)
    _, M, _ = precompute(deltas, y, fit.H, p)
    phi = rng.normal(size=(20, 3))
    assert np.all(quad_penalty(phi, M) >= -1e-12)
    assert np.all(np.linalg.eigvalsh(M) >= -1e-8)
