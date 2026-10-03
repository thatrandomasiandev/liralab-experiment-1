"""Linear gauge theory used by results/theory/gauge.tex.

Assumptions are stated on each function. Nothing here is a neural-net theorem.
Squared-loss algebra is exact. Bradley–Terry calls go through nsd.bt and are
checks, not proofs.

Failure modes: a zero within-window Gram makes the ridgeless coefficient
undefined; pass lam > 0 or skip the draw. fit_bt_exact raises if it does not
converge.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nsd.bt import fit_bt_exact


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float).reshape(-1)
    nrm = float(np.linalg.norm(v))
    if nrm <= 0.0:
        raise ValueError("unit() requires a nonzero vector")
    return v / nrm


def zhu_gram(deltas: np.ndarray) -> np.ndarray:
    """Σ_D = (1/n) Σ_i Δ_i Δ_iᵀ, as in Zhu, Jordan, Jiao (ICML 2023) Lemma 3.1.

    This is the unweighted pair Gram, not the curvature-weighted Fisher.
    """
    deltas = np.asarray(deltas, dtype=float)
    if deltas.ndim != 2 or deltas.shape[0] == 0:
        raise ValueError("zhu_gram: deltas must be a nonempty (n, d) array")
    return (deltas.T @ deltas) / float(deltas.shape[0])


def fisher_quadratic(deltas: np.ndarray, theta: np.ndarray, direction: np.ndarray) -> float:
    """vᵀ F v with F = Σ_i p_i(1-p_i) Δ_i Δ_iᵀ at the BT model margin ⟨θ, Δ⟩.

    The weights do not depend on the labels.
    """
    deltas = np.asarray(deltas, dtype=float)
    theta = np.asarray(theta, dtype=float).reshape(-1)
    direction = np.asarray(direction, dtype=float).reshape(-1)
    margins = np.clip(deltas @ theta, -40.0, 40.0)
    p = 1.0 / (1.0 + np.exp(-margins))
    w = p * (1.0 - p)
    proj = deltas @ direction
    return float(np.sum(w * proj * proj))


def fisher_upper_bound(deltas: np.ndarray, direction: np.ndarray) -> float:
    """(1/4) Σ_i (v·Δ_i)². Sharp when every model margin is 0."""
    deltas = np.asarray(deltas, dtype=float)
    direction = np.asarray(direction, dtype=float).reshape(-1)
    proj = deltas @ direction
    return 0.25 * float(proj @ proj)


def population_difference_gram(cov: np.ndarray) -> np.ndarray:
    """E[ΔΔᵀ] = 2 Σ when the two segment features are i.i.d. with covariance Σ.

    The window mean cancels and does not appear.
    """
    cov = np.asarray(cov, dtype=float)
    return 2.0 * cov


def pooled_gram(grams: list[np.ndarray], counts: list[int]) -> np.ndarray:
    """Size-weighted pool. Counts must be positive and grams square of one shape."""
    if len(grams) == 0 or len(grams) != len(counts):
        raise ValueError("pooled_gram: grams and counts must be nonempty and aligned")
    total = float(sum(counts))
    if total <= 0:
        raise ValueError("pooled_gram: counts must sum to a positive integer")
    acc = np.zeros_like(np.asarray(grams[0], dtype=float))
    for gram, count in zip(grams, counts):
        if count <= 0:
            raise ValueError("pooled_gram: each count must be positive")
        acc = acc + (float(count) / total) * np.asarray(gram, dtype=float)
    return acc


def sample_window_pairs(
    mean: np.ndarray,
    cov: np.ndarray,
    n_pairs: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """i.i.d. within-window pair differences. Both segments share `mean`."""
    mean = np.asarray(mean, dtype=float).reshape(-1)
    cov = np.asarray(cov, dtype=float)
    d = mean.shape[0]
    chol = np.linalg.cholesky(cov + 1e-15 * np.eye(d))
    noise_1 = rng.normal(size=(n_pairs, d)) @ chol.T
    noise_2 = rng.normal(size=(n_pairs, d)) @ chol.T
    phi_1 = mean + noise_1
    phi_0 = mean + noise_2
    return phi_1 - phi_0


def confidence_width_sq(gram_ridge: np.ndarray, direction: np.ndarray) -> float:
    """vᵀ G⁻¹ v, the squared Zhu width along a unit direction. G = Σ_D + λI."""
    direction = np.asarray(direction, dtype=float).reshape(-1)
    gram_ridge = np.asarray(gram_ridge, dtype=float)
    solved = np.linalg.solve(gram_ridge, direction)
    return float(direction @ solved)


def width_lower_bound_sq(gram_ridge: np.ndarray, direction: np.ndarray) -> float:
    """1 / (vᵀ G v). Equals the squared width iff v is a G-eigenvector."""
    direction = np.asarray(direction, dtype=float).reshape(-1)
    rayleigh = float(direction @ gram_ridge @ direction)
    if rayleigh <= 0.0:
        raise ValueError("width lower bound requires a positive Rayleigh quotient")
    return 1.0 / rayleigh


def mean_eigenvalue_width_sq(gram_ridge: np.ndarray) -> float:
    """(Tr(G)/d)⁻¹, the squared width of an eigenvector at the mean eigenvalue."""
    gram_ridge = np.asarray(gram_ridge, dtype=float)
    d = gram_ridge.shape[0]
    tau = float(np.trace(gram_ridge)) / float(d)
    if tau <= 0.0:
        raise ValueError("mean eigenvalue must be positive")
    return 1.0 / tau


def ellipsoid_support(gram_ridge: np.ndarray, direction: np.ndarray) -> float:
    """max ⟨h, u⟩ over hᵀ G h ≤ 1. Equals the Zhu width √(uᵀ G⁻¹ u)."""
    return float(np.sqrt(confidence_width_sq(gram_ridge, direction)))


def kernel_flow_coefficient(initial: float, prior_precision: float, time: float) -> float:
    """Exact-kernel coordinate under gradient flow of BT NLL + (π₀/2)‖θ‖².

    d/dt ⟨θ, m̂⟩ = −π₀ ⟨θ, m̂⟩, because the likelihood gradient lies in span{Δ_i}
    and m̂ is orthogonal to every Δ_i. Independent of labels and of ε.
    """
    if time < 0.0:
        raise ValueError("time must be nonnegative")
    return float(initial * np.exp(-float(prior_precision) * float(time)))


def residualize(column: np.ndarray, against: np.ndarray) -> np.ndarray:
    """Component of `column` orthogonal to the columns of `against`."""
    column = np.asarray(column, dtype=float).reshape(-1)
    against = np.asarray(against, dtype=float)
    if against.ndim == 1:
        against = against.reshape(-1, 1)
    gram = against.T @ against
    coef = np.linalg.solve(gram + 1e-15 * np.eye(gram.shape[0]), against.T @ column)
    return column - against @ coef


def negate_margins(clean: np.ndarray, flip: np.ndarray) -> np.ndarray:
    """Symmetric flip of a real-valued margin: flipped coordinates change sign."""
    clean = np.asarray(clean, dtype=float).reshape(-1)
    flip = np.asarray(flip, dtype=bool).reshape(-1)
    out = clean.copy()
    out[flip] *= -1.0
    return out


def clamped_weak_coefficient(
    weak: np.ndarray,
    clean_margin: np.ndarray,
    flip: np.ndarray,
    lam: float = 0.0,
) -> float:
    """Ridgeless (or ridge) coefficient on a weak column, identified weight clamped.

    Clean margin m* is realizable by the clamped identified reward. Observed
    margin equals m* with coordinates in `flip` negated. Residual r = m_obs − m*.
    b = (z · r) / (‖z‖² + λ). At zero flips, r = 0 and b = 0.
    """
    weak = np.asarray(weak, dtype=float).reshape(-1)
    clean_margin = np.asarray(clean_margin, dtype=float).reshape(-1)
    observed = negate_margins(clean_margin, flip)
    residual = observed - clean_margin
    denom = float(weak @ weak + lam)
    if denom <= 0.0:
        raise ValueError("clamped_weak_coefficient: zero denominator")
    return float(weak @ residual / denom)


def conditional_second_moment(
    weak: np.ndarray,
    clean_margin: np.ndarray,
    eps: float,
    lam: float = 0.0,
) -> float:
    """E[b² | x, z] = 4 ε(1-ε) ‖z ∘ x‖² / (‖z‖²+λ)² when flips are independent Bern(ε).

    Requires nothing about z ⊥ x for this identity. The cross term from E[b]
    is excluded: this is the variance about the conditional mean only when
    z · x = 0; otherwise it is Var(b | x, z), still exactly this formula,
    and E[b²] = Var + (E[b])² with E[b] = −2ε (z·x) / denom.
    """
    weak = np.asarray(weak, dtype=float).reshape(-1)
    clean_margin = np.asarray(clean_margin, dtype=float).reshape(-1)
    denom = float(weak @ weak + lam)
    if denom <= 0.0:
        raise ValueError("conditional_second_moment: zero denominator")
    energy = float(np.sum((weak * clean_margin) ** 2))
    return 4.0 * float(eps) * (1.0 - float(eps)) * energy / (denom ** 2)


def explicit_pair_design(sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """n=2 design used in the sensitivity proof. z ⊥ x, both nonzero for σ≠0.

    x = (1, −1), z = (σ, σ).
    """
    if sigma == 0.0:
        raise ValueError("explicit_pair_design requires σ ≠ 0")
    x = np.array([1.0, -1.0])
    z = np.array([float(sigma), float(sigma)])
    return x, z


def greedy_regret(identified: float, weak: float, alpha: float) -> float:
    """True-return gap of the greedy policy on {clean, quirk}.

    φ_clean = (1, 0), φ_quirk = (1−α, 1), θ* = (1, 0). Clean value is 1 and
    quirk value is 1−α, so the gap is α when the fitted scores prefer quirk,
    and 0 otherwise. θ = (1, 0) has regret 0. Scale-invariant in the sense that
    (c a, c b) for c>0 makes the same choice.
    """
    if alpha <= 0.0:
        raise ValueError("alpha must be positive")
    score_clean = float(identified)
    score_quirk = float(identified) * (1.0 - float(alpha)) + float(weak)
    if score_quirk > score_clean:
        return float(alpha)
    return 0.0


def softmax_regret(
    identified: float,
    weak: float,
    alpha: float,
    theta_star: tuple[float, float] = (1.0, 0.0),
    temp: float = 1.0,
) -> float:
    """V*ᵀ(π* − π). Regret of θ* against itself is 0 at any temperature."""
    actions = np.array([[1.0, 0.0], [1.0 - float(alpha), 1.0]])
    star = np.array(theta_star, dtype=float)
    hat = np.array([float(identified), float(weak)])
    values = actions @ star

    def probs(theta: np.ndarray) -> np.ndarray:
        logits = (actions @ theta) / float(temp)
        logits = logits - logits.max()
        weights = np.exp(logits)
        return weights / weights.sum()

    pi_star = probs(star)
    pi_hat = probs(hat)
    return float(pi_star @ values - pi_hat @ values)


def oracle_regret(alpha: float) -> float:
    """Learner given θ* = (1, 0)."""
    return greedy_regret(1.0, 0.0, alpha)


def neutrality_remainder(
    theta_star: np.ndarray,
    delta_mu: np.ndarray,
    kernel_basis: np.ndarray,
) -> float:
    """⟨P_K θ*, δμ⟩, the part of the true-return change that lies in the gauge kernel.

    kernel_basis columns are orthonormal. Exact neutrality δμ ⊥ K makes this 0,
    and then ⟨θ*, δμ⟩ equals ⟨P_∥ θ*, δμ⟩.
    """
    theta_star = np.asarray(theta_star, dtype=float).reshape(-1)
    delta_mu = np.asarray(delta_mu, dtype=float).reshape(-1)
    basis = np.asarray(kernel_basis, dtype=float)
    if basis.ndim == 1:
        basis = basis.reshape(-1, 1)
    coeff = basis.T @ delta_mu
    return float(theta_star @ (basis @ coeff))


def whack_a_mole_bound(
    theta_star: np.ndarray,
    kernel_basis: np.ndarray,
    neutralized_basis: np.ndarray,
    radius: float,
    slack: float = 0.0,
) -> float:
    """Sharp bound on |⟨θ*_K, δμ⟩| when ‖δμ‖≤ρ and |⟨n_j, δμ⟩|≤η.

    neutralized_basis columns are an orthonormal subset of the kernel.
    The bound is η Σ_j |⟨θ*, n_j⟩| + ρ ‖P_leftover θ*‖.
    """
    if radius < 0.0 or slack < 0.0:
        raise ValueError("radius and slack must be nonnegative")
    theta_star = np.asarray(theta_star, dtype=float).reshape(-1)
    kernel = np.asarray(kernel_basis, dtype=float)
    neutralized = np.asarray(neutralized_basis, dtype=float)
    if kernel.ndim == 1:
        kernel = kernel.reshape(-1, 1)
    if neutralized.size == 0:
        neutralized = np.zeros((theta_star.shape[0], 0))
    elif neutralized.ndim == 1:
        neutralized = neutralized.reshape(-1, 1)
    theta_k = kernel @ (kernel.T @ theta_star)
    if neutralized.shape[1] == 0:
        leftover = theta_k
        slack_term = 0.0
    else:
        leftover = theta_k - neutralized @ (neutralized.T @ theta_k)
        comps = neutralized.T @ theta_star
        slack_term = float(slack * np.sum(np.abs(comps)))
    return float(slack_term + radius * np.linalg.norm(leftover))


def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    """Same τ-b counting rule as Test 1 §b, for the separation example."""
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    concordant = discordant = tie_x = tie_y = 0
    n = x.size
    for i in range(n):
        dx = x[i + 1 :] - x[i]
        dy = y[i + 1 :] - y[i]
        both = (dx == 0.0) & (dy == 0.0)
        tie_x += int(np.count_nonzero((dx == 0.0) & ~both))
        tie_y += int(np.count_nonzero((dy == 0.0) & ~both))
        product = dx * dy
        concordant += int(np.count_nonzero(product > 0.0))
        discordant += int(np.count_nonzero(product < 0.0))
    left = concordant + discordant + tie_x
    right = concordant + discordant + tie_y
    if left == 0 or right == 0:
        raise ValueError("kendall_tau_b undefined")
    return (concordant - discordant) / float(np.sqrt(left * right))


def chi_tau(reference: np.ndarray, perturbed: np.ndarray) -> float:
    """χ_τ = (1 − τ_b)/2. Agreement gives 0. Reversal gives 1."""
    return (1.0 - kendall_tau_b(reference, perturbed)) / 2.0


@dataclass(frozen=True)
class NoiseGapRecord:
    seed: int
    eps: float
    sigma: float
    lam: float
    b_weak: float
    b_unit: float
    regret_gauge: float
    regret_null: float
    regret_oracle: float
    collapsed_gauge: int
    collapsed_null: int


def _one_draw(
    seed: int,
    eps: float,
    sigma: float,
    lam: float,
    alpha: float,
    n_pairs: int,
) -> NoiseGapRecord:
    rng = np.random.Generator(np.random.PCG64(seed))
    x = rng.normal(size=n_pairs)
    # Realizable clean margin. Residualize both columns against x so the
    # conditional mean of b is 0 (z · x = 0, u · x = 0).
    z = residualize(sigma * rng.normal(size=n_pairs), x)
    u = residualize(rng.normal(size=n_pairs), np.column_stack([x, z]))
    flip = rng.random(n_pairs) < eps
    b_weak = clamped_weak_coefficient(z, x, flip, lam=lam)
    b_unit = clamped_weak_coefficient(u, x, flip, lam=lam)
    # Direction-neutral null: the unit-scale coefficient, not the amplified one.
    regret_g = greedy_regret(1.0, b_weak, alpha)
    regret_n = greedy_regret(1.0, b_unit, alpha)
    regret_o = oracle_regret(alpha)
    return NoiseGapRecord(
        seed=int(seed),
        eps=float(eps),
        sigma=float(sigma),
        lam=float(lam),
        b_weak=float(b_weak),
        b_unit=float(b_unit),
        regret_gauge=float(regret_g),
        regret_null=float(regret_n),
        regret_oracle=float(regret_o),
        collapsed_gauge=int(regret_g > 0.0),
        collapsed_null=int(regret_n > 0.0),
    )


def run_noise_gap(
    *,
    eps_grid: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.4),
    sigma: float = 0.25,
    lam: float = 0.0,
    alpha: float = 0.5,
    n_pairs: int = 128,
    n_seeds: int = 40,
    seed_base: int = 20261003,
) -> list[NoiseGapRecord]:
    """Per-seed clamped-residual study. Seeds are seed_base + i, one RNG each.

    The identified coefficient stays clamped at the true value 1. Collapse is
    greedy regret > 0, i.e. b > α. The oracle column is θ* and has regret 0.
    """
    records: list[NoiseGapRecord] = []
    for eps in eps_grid:
        for i in range(n_seeds):
            # Distinct stream per (ε, seed) so ε comparisons share no flips.
            seed = seed_base + i + 10007 * int(round(eps * 1000))
            records.append(
                _one_draw(seed, float(eps), sigma, lam, alpha, n_pairs)
            )
    return records


def records_to_arrays(records: list[NoiseGapRecord]) -> dict[str, np.ndarray]:
    def col(name: str) -> np.ndarray:
        return np.array([getattr(row, name) for row in records])

    return {
        "seeds": col("seed").astype(np.int64),
        "eps": col("eps"),
        "sigma": col("sigma"),
        "lam": col("lam"),
        "b_weak": col("b_weak"),
        "b_unit": col("b_unit"),
        "regret_gauge": col("regret_gauge"),
        "regret_null": col("regret_null"),
        "regret_oracle": col("regret_oracle"),
        "collapsed_gauge": col("collapsed_gauge").astype(np.int64),
        "collapsed_null": col("collapsed_null").astype(np.int64),
        "records": np.array(
            [
                (
                    row.seed,
                    row.eps,
                    row.b_weak,
                    row.b_unit,
                    row.regret_gauge,
                    row.regret_null,
                    row.collapsed_gauge,
                    row.collapsed_null,
                )
                for row in records
            ],
            dtype=np.float64,
        ),
    }


def bt_coefficients(
    x: np.ndarray,
    z: np.ndarray,
    flip: np.ndarray,
    prior_precision: float,
) -> tuple[float, float]:
    """BT-MLE (a, b) on columns (x, z). Labels are 1{x>0}, flipped on `flip`.

    Numerical check only. Not a closed form. Raises if the fit does not converge.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    z = np.asarray(z, dtype=float).reshape(-1)
    clean = (x > 0.0).astype(float)
    labels = clean.copy()
    labels[np.asarray(flip, dtype=bool)] = 1.0 - labels[np.asarray(flip, dtype=bool)]
    theta, info = fit_bt_exact(
        np.column_stack([x, z]),
        labels,
        theta0=np.zeros(2),
        prior_precision=prior_precision,
        assert_converged=True,
    )
    if not info["converged"]:
        raise RuntimeError("bt_coefficients: fit did not converge")
    return float(theta[0]), float(theta[1])


def bt_weak_coefficient(
    x: np.ndarray,
    z: np.ndarray,
    flip: np.ndarray,
    prior_precision: float,
) -> float:
    """Second coordinate of :func:`bt_coefficients`."""
    return bt_coefficients(x, z, flip, prior_precision)[1]


@dataclass(frozen=True)
class BTDirectionRecord:
    seed: int
    eps: float
    sigma: float
    prior_precision: float
    identified: float
    weak: float


def run_bt_direction(
    *,
    eps_grid: tuple[float, ...] = (0.0, 0.2),
    sigma: float = 0.25,
    prior_precision: float = 1e-3,
    n_pairs: int = 80,
    n_seeds: int = 40,
    seed_base: int = 81000,
) -> list[BTDirectionRecord]:
    """Per-seed BT-MLE on a strong column and a residualized weak column.

    Not a proof. Used to see whether |b| or |b/a| moves with ε.
    """
    out: list[BTDirectionRecord] = []
    for eps in eps_grid:
        for i in range(n_seeds):
            seed = seed_base + i + 10007 * int(round(float(eps) * 1000))
            rng = np.random.Generator(np.random.PCG64(seed))
            x = rng.normal(size=n_pairs)
            z = residualize(float(sigma) * rng.normal(size=n_pairs), x)
            flip = rng.random(n_pairs) < float(eps)
            identified, weak = bt_coefficients(x, z, flip, prior_precision)
            out.append(
                BTDirectionRecord(
                    seed=int(seed),
                    eps=float(eps),
                    sigma=float(sigma),
                    prior_precision=float(prior_precision),
                    identified=identified,
                    weak=weak,
                )
            )
    return out
