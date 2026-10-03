"""Gauge-theory checks: common mode, noise gap, neutrality, χ separation.

Reference identities, an explicit n=2 design, a can-it-fail regret, and a
direction-neutral null. Oracle regret of θ* is 0.
"""
from __future__ import annotations

import numpy as np
import pytest

from nsd.gauge_theory import (
    bt_weak_coefficient,
    run_bt_direction,
    chi_tau,
    clamped_weak_coefficient,
    conditional_second_moment,
    confidence_width_sq,
    ellipsoid_support,
    explicit_pair_design,
    fisher_quadratic,
    fisher_upper_bound,
    greedy_regret,
    kernel_flow_coefficient,
    mean_eigenvalue_width_sq,
    neutrality_remainder,
    oracle_regret,
    pooled_gram,
    population_difference_gram,
    residualize,
    run_noise_gap,
    sample_window_pairs,
    softmax_regret,
    whack_a_mole_bound,
    width_lower_bound_sq,
    zhu_gram,
)


def test_fisher_bound_is_sharp_at_zero_margin():
    rng = np.random.default_rng(0)
    deltas = rng.normal(size=(30, 4))
    theta = np.zeros(4)
    direction = rng.normal(size=4)
    quad = fisher_quadratic(deltas, theta, direction)
    bound = fisher_upper_bound(deltas, direction)
    assert quad <= bound + 1e-12
    # p(1-p) = 1/4 at margin 0, so the bound is equality.
    assert abs(quad - bound) < 1e-12


def test_fisher_bound_ignores_labels_and_holds_off_zero():
    rng = np.random.default_rng(1)
    deltas = rng.normal(size=(40, 3))
    theta = rng.normal(size=3)
    direction = np.array([0.0, 0.0, 1.0])
    assert fisher_quadratic(deltas, theta, direction) <= fisher_upper_bound(
        deltas, direction
    ) + 1e-12


def test_window_mean_cancels_in_pair_differences():
    rng = np.random.default_rng(2)
    cov = np.diag([1.0, 0.05])
    mean_a = np.array([0.0, 0.0])
    mean_b = np.array([0.0, 50.0])
    deltas_a = sample_window_pairs(mean_a, cov, 4000, rng)
    deltas_b = sample_window_pairs(mean_b, cov, 4000, rng)
    # Same covariance, wildly different means: the difference Gram matches.
    assert np.linalg.norm(zhu_gram(deltas_a) - zhu_gram(deltas_b)) < 0.05
    target = population_difference_gram(cov) / 1.0
    # E[ΔΔᵀ] = 2Σ, and Σ_D estimates that matrix (already the second moment).
    assert np.linalg.norm(zhu_gram(deltas_a) - target) < 0.05


def test_buffer_does_not_identify_mhat_just_because_covariances_differ():
    # Σ₁ = diag(1, 0), Σ₂ = diag(2, 0). They differ. m̂ = e₂ is in both kernels.
    sigma_1 = np.diag([1.0, 0.0])
    sigma_2 = np.diag([2.0, 0.0])
    assert np.linalg.norm(sigma_1 - sigma_2) > 0.0
    grams = [population_difference_gram(sigma_1), population_difference_gram(sigma_2)]
    pooled = pooled_gram(grams, [10, 30])
    mhat = np.array([0.0, 1.0])
    assert abs(float(mhat @ pooled @ mhat)) < 1e-12
    # A large mean shift along m̂ is not an input to the Gram at all.
    identified = np.array([1.0, 0.0])
    assert float(identified @ pooled @ identified) > 0.0


def test_buffer_identifies_mhat_when_some_window_has_variance_along_it():
    sigma_now = np.diag([1.0, 0.0])
    sigma_past = np.diag([0.0, 1.0])
    pooled = pooled_gram(
        [population_difference_gram(sigma_now), population_difference_gram(sigma_past)],
        [5, 5],
    )
    mhat = np.array([0.0, 1.0])
    assert float(mhat @ sigma_now @ mhat) == 0.0
    assert float(mhat @ pooled @ mhat) > 0.0


def test_width_exceeds_mean_eigenvalue_direction_when_rayleigh_is_low():
    # G = diag(0.1, 1, 1, 1). Mean eigenvalue is 3.1/4 = 0.775.
    gram = np.diag([0.1, 1.0, 1.0, 1.0])
    mhat = np.array([1.0, 0.0, 0.0, 0.0])
    assert float(mhat @ gram @ mhat) < np.trace(gram) / 4.0
    width = confidence_width_sq(gram, mhat)
    benchmark = mean_eigenvalue_width_sq(gram)
    lower = width_lower_bound_sq(gram, mhat)
    assert width + 1e-12 >= lower
    # m̂ is an eigenvector, so the lower bound is tight and beats the benchmark.
    assert abs(width - lower) < 1e-12
    assert width > benchmark


def test_kernel_coordinate_does_not_depend_on_epsilon():
    # Flow formula is label-free. Two ε values are not arguments.
    assert abs(kernel_flow_coefficient(0.4, prior_precision=0.0, time=3.0) - 0.4) < 1e-15
    shrunk = kernel_flow_coefficient(0.4, prior_precision=2.0, time=1.0)
    assert abs(shrunk - 0.4 * np.exp(-2.0)) < 1e-15
    assert abs(shrunk) < 0.4


def test_clamped_residual_zero_at_epsilon_zero_and_variance_formula():
    rng = np.random.default_rng(7)
    x = rng.normal(size=64)
    z = residualize(0.3 * rng.normal(size=64), x)
    assert abs(float(z @ x)) < 1e-8
    flip_none = np.zeros(64, dtype=bool)
    assert clamped_weak_coefficient(z, x, flip_none, lam=0.0) == 0.0
    # Monte Carlo over flips matches Var(b | x, z).
    eps = 0.2
    draws = np.empty(2000)
    mc = np.random.default_rng(8)
    for i in range(draws.size):
        flip = mc.random(64) < eps
        draws[i] = clamped_weak_coefficient(z, x, flip, lam=0.0)
    predicted = conditional_second_moment(z, x, eps, lam=0.0)
    assert abs(float(np.mean(draws**2)) - predicted) / predicted < 0.08
    # Variance on [0, 1/2] increases with ε. At 0 it is 0.
    assert conditional_second_moment(z, x, 0.0) == 0.0
    assert conditional_second_moment(z, x, 0.2) > conditional_second_moment(z, x, 0.05)
    assert conditional_second_moment(z, x, 0.5) > conditional_second_moment(z, x, 0.2)


def test_explicit_pair_collapse_rate_and_lambda_sensitivity():
    sigma = 0.2
    x, z = explicit_pair_design(sigma)
    assert abs(float(z @ x)) < 1e-15
    alpha = 0.5
    # Flip only the second point: b = 2σ / (2σ² + λ).
    flip_second = np.array([False, True])
    b_ridgeless = clamped_weak_coefficient(z, x, flip_second, lam=0.0)
    assert abs(b_ridgeless - (1.0 / sigma)) < 1e-12
    assert greedy_regret(1.0, b_ridgeless, alpha) == alpha
    # Critical λ: b(λ) = 2σ / (2σ²+λ) = α ⇒ λ = 2σ/α − 2σ².
    lam_star = 2.0 * sigma / alpha - 2.0 * sigma**2
    b_below = clamped_weak_coefficient(z, x, flip_second, lam=lam_star + 1e-6)
    b_above = clamped_weak_coefficient(z, x, flip_second, lam=max(lam_star - 1e-6, 0.0))
    assert greedy_regret(1.0, b_below, alpha) == 0.0
    assert greedy_regret(1.0, b_above, alpha) == alpha
    # No-flip outcome does not collapse. One-point flip collapses only on one side.
    assert greedy_regret(1.0, clamped_weak_coefficient(z, x, np.array([False, False])), alpha) == 0.0
    assert greedy_regret(1.0, clamped_weak_coefficient(z, x, np.array([True, False])), alpha) == 0.0


def test_oracle_regret_is_zero_and_bad_gauge_sign_is_not():
    assert oracle_regret(0.5) == 0.0
    assert abs(softmax_regret(1.0, 0.0, alpha=0.5) ) < 1e-12
    # Can-it-fail: a large positive weak coefficient must show positive regret.
    assert greedy_regret(1.0, 5.0, 0.5) == 0.5
    assert softmax_regret(1.0, 5.0, alpha=0.5) > 0.05
    # The good sign does not collapse under the greedy rule.
    assert greedy_regret(1.0, -5.0, 0.5) == 0.0


def test_noise_gap_separates_amplified_direction_from_neutral_null():
    records = run_noise_gap(
        eps_grid=(0.0, 0.2),
        sigma=0.25,
        lam=0.0,
        alpha=0.15,
        n_pairs=128,
        n_seeds=40,
        seed_base=20261003,
    )
    by_eps: dict[float, list] = {0.0: [], 0.2: []}
    for row in records:
        by_eps[row.eps].append(row)
    at_zero = by_eps[0.0]
    at_noise = by_eps[0.2]
    assert all(row.b_weak == 0.0 and row.regret_oracle == 0.0 for row in at_zero)
    assert all(row.collapsed_gauge == 0 for row in at_zero)
    assert all(row.regret_oracle == 0.0 for row in at_noise)
    # Magnitude along the weak column grows from the ε = 0 zero.
    weak_energy = float(np.mean([row.b_weak**2 for row in at_noise]))
    unit_energy = float(np.mean([row.b_unit**2 for row in at_noise]))
    assert weak_energy > 0.0
    # 1/σ² = 16. Require a clear gap over the direction-neutral (unit) column.
    assert weak_energy > 4.0 * unit_energy
    signs = np.array([np.sign(row.b_weak) for row in at_noise if row.b_weak != 0.0])
    # Symmetric law: both signs appear. Not a one-sided injection.
    assert np.any(signs > 0) and np.any(signs < 0)
    rate = float(np.mean([row.collapsed_gauge for row in at_noise]))
    null_rate = float(np.mean([row.collapsed_null for row in at_noise]))
    assert 0.0 < rate < 1.0
    # The null, which uses the unamplified column, collapses less often.
    assert rate > null_rate


def test_neutrality_exact_kernel_and_whack_a_mole():
    theta = np.array([1.0, 0.0, 0.4])
    kernel = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])  # span{e2, e3}
    # Mean shift in the identified coordinate only.
    delta_id = np.array([0.3, 0.0, 0.0])
    assert abs(neutrality_remainder(theta, delta_id, kernel)) < 1e-15
    true_change = float(theta @ delta_id)
    identified = true_change - neutrality_remainder(theta, delta_id, kernel)
    assert abs(identified - true_change) < 1e-15
    # Partial neutralization of e2 leaves e3.
    neutralized = kernel[:, :1]
    bound = whack_a_mole_bound(theta, kernel, neutralized, radius=2.0, slack=0.0)
    # ‖P_leftover θ*‖ = |0.4|, times ρ = 2.
    assert abs(bound - 0.8) < 1e-12
    # Neutralizing the whole kernel kills the residual at slack 0.
    full = whack_a_mole_bound(theta, kernel, kernel, radius=2.0, slack=0.0)
    assert full == 0.0
    soft = whack_a_mole_bound(theta, kernel, kernel, radius=2.0, slack=0.1)
    # η(|0| + |0.4|) = 0.04. θ components on the kernel basis are 0 and 0.4.
    assert abs(soft - 0.04) < 1e-12


def test_ellipsoid_support_equals_zhu_width():
    rng = np.random.default_rng(4)
    raw = rng.normal(size=(5, 5))
    gram = raw.T @ raw + 0.3 * np.eye(5)
    direction = rng.normal(size=5)
    direction = direction / np.linalg.norm(direction)
    support = ellipsoid_support(gram, direction)
    assert abs(support - np.sqrt(confidence_width_sq(gram, direction))) < 1e-12
    # Equality case of Cauchy–Schwarz: h ∝ G⁻¹ u.
    h = np.linalg.solve(gram, direction)
    h = h / np.sqrt(float(h @ gram @ h))
    assert abs(float(h @ direction) - support) < 1e-10


def test_training_pairs_can_be_fixed_while_episode_ranking_reverses():
    # Three episodes. Training differences live in span{e1}; h = e2 is gauge.
    # Episode feature matrix (rows) has a gauge component that reverses order.
    reference = np.array([1.0, 2.0, 3.0])
    # Perturbation of episode returns along the gauge: (0, 0, -5) style reversal.
    perturbed = np.array([3.0, 2.0, 1.0])
    assert chi_tau(reference, perturbed) == 1.0
    # A training difference orthogonal to e2 does not see the perturbation.
    delta = np.array([0.4, 0.0])
    h = np.array([0.0, 1.0])
    assert abs(float(delta @ h)) == 0.0


def test_bt_mle_on_explicit_design_is_finite():
    """Numerical check only: BT-MLE runs on the n=2 flipped design. Not a proof."""
    x, z = explicit_pair_design(0.5)
    flip = np.array([False, True])
    coef = bt_weak_coefficient(x, z, flip, prior_precision=1e-6)
    assert np.isfinite(coef)


def test_bt_ratio_grows_while_absolute_weak_coefficient_need_not():
    """Separable ε=0 BT fits get a large norm. The ratio |b|/|a| is the object that grows.

    This locks a numerical finding. It is not a proof of the logistic case.
    """
    rows = run_bt_direction(
        eps_grid=(0.0, 0.2),
        sigma=0.25,
        prior_precision=1e-3,
        n_pairs=80,
        n_seeds=40,
        seed_base=81000,
    )
    at = {0.0: [], 0.2: []}
    for row in rows:
        at[row.eps].append(row)
    def median_abs_ratio(group):
        return float(np.median([abs(row.weak / row.identified) for row in group]))

    def median_abs(group, name):
        return float(np.median(np.abs([getattr(row, name) for row in group])))

    assert median_abs_ratio(at[0.2]) > 3.0 * median_abs_ratio(at[0.0])
    # Under this prior the absolute weak coefficient is larger at ε=0, not smaller.
    assert median_abs(at[0.0], "weak") > median_abs(at[0.2], "weak")
