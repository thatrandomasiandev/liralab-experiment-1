"""Toy checks for the FLAP theory note.

Linear Bradley--Terry rewards, independent label flips, and a best-of-n
selector on fixed trajectories. Every figure and every number quoted in
``paper/theory/flap_theory.tex`` is written by ``main``.

The sign convention matches the derivation in that note: for a stored
label ``y_i in {0, 1}``, ``s_i = 1 - 2 y_i``, and the one-step Newton
change in ``theta`` on reversing label ``i`` is ``s_i H^{-1} Delta_i``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

Z_NORMAL = 1.64
ALPHA = 0.05
P_KEEP = 1e-3  # labels below this are omitted from B_max
W_THIRD = 1.0 / (6.0 * np.sqrt(3.0))  # max |d/du [q(1-q)]|
SEED_ASSUMPTION = 20261017

REPO = Path(__file__).resolve().parents[2]
THEORY_DIR = REPO / "paper" / "theory"
FIG_DIR = THEORY_DIR / "figs"

SEED_R1 = 20261011
SEED_COVERAGE = 20261012
SEED_COUPLED = 20261013
SEED_SHIFT = 20261014
SEED_KFOLD = 20261015
SEED_ENSEMBLE = 20261016


def sigmoid(u: np.ndarray | float) -> np.ndarray | float:
    u = np.clip(u, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-u))


def label_sign(y: np.ndarray) -> np.ndarray:
    """Newton sign ``s_i = 1 - 2 y_i``."""
    return 1.0 - 2.0 * np.asarray(y, dtype=float)


@dataclass
class BTFit:
    theta: np.ndarray
    H: np.ndarray
    q: np.ndarray
    n_iter: int
    converged: bool


def bt_loss(deltas: np.ndarray, y: np.ndarray, theta: np.ndarray, lam: float) -> float:
    """Ridge Bradley--Terry negative log-likelihood."""
    signed = (2.0 * np.asarray(y, dtype=float) - 1.0) * (deltas @ theta)
    return float(np.sum(np.logaddexp(0.0, -signed)) + 0.5 * lam * float(theta @ theta))


def fit_bt(
    deltas: np.ndarray,
    y: np.ndarray,
    lam: float,
    theta0: np.ndarray | None = None,
    max_iter: int = 60,
    tol: float = 1e-12,
) -> BTFit:
    """Ridge Bradley--Terry MLE by damped Newton.

    Loss is ``sum_i log(1 + exp(-(2 y_i - 1) Delta_i^T theta)) + (lam/2) ||theta||^2``.
    ``q`` is ``P(y = 1) = sigmoid(Delta theta)``, not the probability of the stored label.
    Damping is Armijo backtracking on the Newton direction. The loss is strictly
    convex for ``lam > 0``, so different initializations share one minimizer.
    """
    y = np.asarray(y, dtype=float)
    n, d = deltas.shape
    theta = np.zeros(d) if theta0 is None else np.array(theta0, dtype=float, copy=True)
    converged = False
    n_iter = 0
    H = lam * np.eye(d)
    q = np.full(n, 0.5)
    for n_iter in range(1, max_iter + 1):
        q = np.asarray(sigmoid(deltas @ theta), dtype=float)
        w = q * (1.0 - q)
        grad = deltas.T @ (q - y) + lam * theta
        H = (deltas.T * w) @ deltas + lam * np.eye(d)
        step = np.linalg.solve(H, grad)
        descent = float(grad @ step)
        if float(np.linalg.norm(step)) < tol:
            converged = True
            break
        loss0 = bt_loss(deltas, y, theta, lam)
        t = 1.0
        accepted = theta - step
        # Armijo: the directional derivative along -step is -descent.
        while t > 1e-8:
            trial = theta - t * step
            if bt_loss(deltas, y, trial, lam) <= loss0 - 1e-4 * t * descent:
                accepted = trial
                break
            t *= 0.5
        theta = accepted
    q = np.asarray(sigmoid(deltas @ theta), dtype=float)
    w = q * (1.0 - q)
    H = (deltas.T * w) @ deltas + lam * np.eye(d)
    grad = deltas.T @ (q - y) + lam * theta
    if float(np.linalg.norm(grad)) < 1e-8:
        converged = True
    _ = n
    return BTFit(theta=theta, H=H, q=q, n_iter=n_iter, converged=converged)


def observed_label_prob(q_pos: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Model probability of the stored label."""
    y = np.asarray(y, dtype=float)
    q_pos = np.asarray(q_pos, dtype=float)
    return y * q_pos + (1.0 - y) * (1.0 - q_pos)


def newton_delta_theta(H: np.ndarray, deltas: np.ndarray, y: np.ndarray) -> np.ndarray:
    """One-step Newton change in theta for reversing each label. Shape (n, d)."""
    s = label_sign(y)
    Hinv_D = np.linalg.solve(H, deltas.T).T
    return s[:, None] * Hinv_D


def linearization_bound(
    deltas: np.ndarray,
    lam: float,
    delta_theta: np.ndarray,
) -> float:
    """Euclidean bound on ``||theta_refit - theta_Newton||`` for one reversal.

    See the theory note: the third-derivative constant is ``1/(6 sqrt(3))``,
    and the integrated Hessian is at least ``lam I``.
    """
    step_norm = float(np.linalg.norm(delta_theta))
    sum_cubes = float(np.sum(np.linalg.norm(deltas, axis=1) ** 3))
    return (W_THIRD / lam) * (step_norm**2) * sum_cubes


def precompute(
    deltas: np.ndarray,
    y: np.ndarray,
    H: np.ndarray,
    p: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(v, M, Hinv)``.

    ``v = H^{-1} sum_i p_i s_i Delta_i``
    ``M = H^{-1} (sum_i p_i (1-p_i) Delta_i Delta_i^T) H^{-1}``
    """
    p = np.asarray(p, dtype=float)
    s = label_sign(y)
    d = H.shape[0]
    Hinv = np.linalg.inv(H)
    weighted = deltas.T @ (p * s)
    v = Hinv @ weighted
    scale = p * (1.0 - p)
    A = (deltas.T * scale) @ deltas
    M = Hinv @ A @ Hinv
    # Symmetrize against roundoff so the quadratic form stays nonnegative.
    M = 0.5 * (M + M.T)
    _ = d
    return v, M, Hinv


def quad_penalty(phi: np.ndarray, M: np.ndarray) -> np.ndarray:
    """``sqrt(phi^T M phi)`` for one row or a batch of rows."""
    phi = np.atleast_2d(np.asarray(phi, dtype=float))
    raw = np.einsum("ij,jk,ik->i", phi, M, phi)
    return np.sqrt(np.maximum(raw, 0.0))


def flap_scores(phi: np.ndarray, theta: np.ndarray, v: np.ndarray, M: np.ndarray, z: float) -> np.ndarray:
    phi = np.atleast_2d(np.asarray(phi, dtype=float))
    rhat = phi @ theta
    return rhat + phi @ v - z * quad_penalty(phi, M)


def zhu_scores(phi: np.ndarray, theta: np.ndarray, Hinv: np.ndarray, z: float) -> np.ndarray:
    phi = np.atleast_2d(np.asarray(phi, dtype=float))
    return phi @ theta - z * quad_penalty(phi, Hinv)


def sandwich_matrix(deltas: np.ndarray, y: np.ndarray, q: np.ndarray, Hinv: np.ndarray) -> np.ndarray:
    resid = np.asarray(q, dtype=float) - np.asarray(y, dtype=float)
    A = (deltas.T * (resid**2)) @ deltas
    M = Hinv @ A @ Hinv
    return 0.5 * (M + M.T)


def sandwich_scores(
    phi: np.ndarray,
    theta: np.ndarray,
    M_s: np.ndarray,
    z: float,
) -> np.ndarray:
    phi = np.atleast_2d(np.asarray(phi, dtype=float))
    return phi @ theta - z * quad_penalty(phi, M_s)


def bernstein_radius(sigma: float, bound_M: float, alpha: float = ALPHA) -> float:
    """Smallest ``t`` with Bernstein tail ``exp(-t^2 / 2(sigma^2 + M t/3)) <= alpha``.

    Returns the absolute deviation ``t``, not the multiplier ``t/sigma``.
    A zero variance returns 0, which is sharper than the algebraic root below
    when the range is positive and every centered term is identically zero.
    """
    if sigma <= 0.0:
        return 0.0
    return bernstein_root(sigma, bound_M, alpha)


def bernstein_root(sigma: float, bound: float, alpha: float = ALPHA) -> float:
    """Positive root of ``t^2 = 2 (sigma^2 + bound * t / 3) log(1/alpha)``.

    ``t = (bound/3) L + sqrt((bound L/3)^2 + 2 sigma^2 L)`` with
    ``L = log(1/alpha)``. This is the root used by the query-time radius.
    It is not replaced by the zero-variance shortcut in ``bernstein_radius``.
    """
    log_term = float(np.log(1.0 / alpha))
    a = float(bound) * log_term / 3.0
    sigma = float(sigma)
    return a + float(np.sqrt(max(a * a + 2.0 * sigma * sigma * log_term, 0.0)))


def hinv_norm(phi: np.ndarray, Hinv: np.ndarray) -> np.ndarray:
    """``||phi||_{H^{-1}} = sqrt(phi^T H^{-1} phi)`` for one row or a batch."""
    return quad_penalty(phi, Hinv)


def b_max_scalar(
    deltas: np.ndarray,
    Hinv: np.ndarray,
    p: np.ndarray,
    floor: float = P_KEEP,
) -> float:
    """One scalar: ``max ||Delta_i||_{H^{-1}}`` over labels with ``p_i >= floor``.

    Returns 0.0 when no label meets the floor. That 0 is not a coverage
    certificate: the max is then undefined unless every Delta is zero.
    """
    deltas = np.atleast_2d(np.asarray(deltas, dtype=float))
    p = np.asarray(p, dtype=float)
    norms = hinv_norm(deltas, Hinv)
    mask = p >= floor
    if not np.any(mask):
        return 0.0
    return float(np.max(norms[mask]))


def flip_bound_M(d_values: np.ndarray, p: np.ndarray) -> float:
    """Uniform bound ``max_i |X_i|`` for ``X_i = (F_i - p_i) d_i``."""
    p = np.asarray(p, dtype=float)
    cap = np.maximum(p, 1.0 - p)
    return float(np.max(cap * np.abs(d_values)))


def coverage_of_fixed_influences(
    d_values: np.ndarray,
    p: np.ndarray,
    rng: np.random.Generator,
    n_draws: int,
    z: float = Z_NORMAL,
    bound_B: float | None = None,
) -> dict[str, float]:
    """Conditional coverage: influences fixed, flips redrawn.

    The target is ``sum_i F_i d_i``, whose mean is ``sum p_i d_i``.
    If ``bound_B`` is set, also score the query-time radius that subtracts
    the algebraic Bernstein root at that uniform range.
    """
    d_values = np.asarray(d_values, dtype=float)
    p = np.asarray(p, dtype=float)
    mean = float(p @ d_values)
    var = float(np.sum(p * (1.0 - p) * d_values**2))
    sigma = float(np.sqrt(max(var, 0.0)))
    bound_M = flip_bound_M(d_values, p)
    t_b = bernstein_radius(sigma, bound_M)
    t_cheap = bernstein_root(sigma, bound_B) if bound_B is not None else None
    normal_hits = 0
    bernstein_hits = 0
    cheap_hits = 0
    for _ in range(n_draws):
        F = rng.random(d_values.shape[0]) < p
        total = float(d_values @ F)
        if mean - z * sigma <= total:
            normal_hits += 1
        if mean - t_b <= total:
            bernstein_hits += 1
        if t_cheap is not None and mean - t_cheap <= total:
            cheap_hits += 1
    max_abs = float(np.max(np.abs(d_values))) if d_values.size else 0.0
    out = {
        "coverage_normal": normal_hits / n_draws,
        "coverage_bernstein": bernstein_hits / n_draws,
        "sigma": sigma,
        "bound_M": bound_M,
        "z_bernstein": (t_b / sigma) if sigma > 0 else 0.0,
        "max_abs_over_sigma": (max_abs / sigma) if sigma > 0 else np.inf,
        "lyapunov_proxy": (max_abs / sigma) if sigma > 0 else np.inf,
    }
    if t_cheap is not None:
        B = float(bound_B)
        out["coverage_flap_b"] = cheap_hits / n_draws
        out["bound_B"] = B
        out["t_flap_b"] = float(t_cheap)
        out["t_state"] = float(t_b)
        out["t_ratio"] = float(t_cheap / t_b) if t_b > 0.0 else np.inf
        out["max_abs_over_B"] = (max_abs / B) if B > 0.0 else np.inf
    return out


def embed_influence_list(d_values: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """One-dimensional embedding with Cauchy--Schwarz equality.

    ``H = 1``, ``phi = 1``, ``Delta_i = d_i``, ``s_i = 1``. Then
    ``B = max_{p_i >= 1e-3} |d_i|``, and ``||phi||_{H^{-1}} = 1``.
    """
    d_values = np.asarray(d_values, dtype=float)
    p = np.asarray(p, dtype=float)
    deltas = d_values.reshape(-1, 1)
    Hinv = np.ones((1, 1))
    b_max = b_max_scalar(deltas, Hinv, p)
    u = float(hinv_norm(np.ones(1), Hinv)[0])
    return {"B": u * b_max, "b_max": b_max, "u": u}


def flap_b_terms(
    phi: np.ndarray,
    M: np.ndarray,
    Hinv: np.ndarray,
    b_max: float,
    alpha: float = ALPHA,
) -> dict[str, np.ndarray]:
    """Per-row ``B(x)``, ``sigma(x)``, and the algebraic radius ``t(x)``.

    ``B(x) = ||phi||_{H^{-1}} * b_max`` and ``sigma^2 = phi^T M phi``.
    ``b_max`` is the single precomputed scalar.
    """
    phi = np.atleast_2d(np.asarray(phi, dtype=float))
    sigma = quad_penalty(phi, M)
    u = hinv_norm(phi, Hinv)
    B = u * float(b_max)
    t = np.array(
        [bernstein_root(float(s), float(b), alpha) for s, b in zip(sigma, B)],
        dtype=float,
    )
    return {"t": t, "B": B, "sigma": sigma, "u": u}


def flap_b_scores(
    phi: np.ndarray,
    theta: np.ndarray,
    v: np.ndarray,
    M: np.ndarray,
    Hinv: np.ndarray,
    b_max: float,
) -> np.ndarray:
    """``r_hat + phi^T v - t(x)``. Subtracts the radius, not ``z * sigma``."""
    phi = np.atleast_2d(np.asarray(phi, dtype=float))
    t = flap_b_terms(phi, M, Hinv, b_max)["t"]
    return phi @ theta + phi @ v - t


def zhu_shape_gap(
    phi: np.ndarray,
    v: np.ndarray,
    M: np.ndarray,
    Hinv: np.ndarray,
    b_max: float,
) -> dict[str, float]:
    """How far ``t(x)`` and the mean correction are from Zhu's shape.

    Zhu's shape on a query set is a vanishing ``phi^T v`` together with
    ``t(x)`` proportional to ``||phi||_{H^{-1}}``. The relative range of
    ``t/u`` is zero when that factor is common. ``sigma^2/B^2`` small is
    the range-dominated sufficient condition for the same proportionality.
    """
    terms = flap_b_terms(phi, M, Hinv, b_max)
    t = terms["t"]
    u = terms["u"]
    mean_corr = np.asarray(np.atleast_2d(phi) @ v, dtype=float).reshape(-1)
    rel = np.abs(mean_corr) / np.maximum(t, 1e-15)
    rho = t / np.maximum(u, 1e-15)
    med = float(np.median(rho))
    rel_range = float((np.max(rho) - np.min(rho)) / med) if med > 0.0 else np.inf
    sig2_over_B2 = (terms["sigma"] ** 2) / np.maximum(terms["B"] ** 2, 1e-15)
    return {
        "max_mean_over_t": float(np.max(rel)),
        "median_mean_over_t": float(np.median(rel)),
        "rho_rel_range": rel_range,
        "max_sigma2_over_B2": float(np.max(sig2_over_B2)),
        "min_sigma2_over_B2": float(np.min(sig2_over_B2)),
    }


def fitted_cheap_bound(seed: int) -> dict[str, float | np.ndarray]:
    """Fitted influences plus the Cauchy--Schwarz range at the probe ``g``."""
    rng = np.random.default_rng(seed)
    n, d = 40, 4
    lam = 1.0
    deltas = rng.normal(scale=0.5, size=(n, d))
    y = (rng.random(n) < 0.5).astype(float)
    fit = fit_bt(deltas, y, lam)
    dtheta = newton_delta_theta(fit.H, deltas, y)
    g = rng.normal(size=d)
    d_values = dtheta @ g
    p = np.full(n, 0.2)
    Hinv = np.linalg.inv(fit.H)
    b_max = b_max_scalar(deltas, Hinv, p)
    u = float(hinv_norm(g, Hinv)[0])
    return {
        "d_values": d_values,
        "p": p,
        "B": u * b_max,
        "b_max": b_max,
        "u": u,
        "min_p": float(np.min(p)),
    }


def assumption_failure(n_draws: int = 4000, seed: int = SEED_ASSUMPTION) -> dict[str, float]:
    """Drop the ``p_i < 1e-3`` clause and the cheap coverage falls below ``1-alpha``.

    One included label has ``d = 1``, ``p = 0.5``. Two hundred labels have
    ``d = -20`` and ``p = 5e-4``, so they are omitted from ``B_max``.
    The state-dependent Bernstein radius still uses every ``|d_i|``.
    """
    d_values = np.concatenate([np.array([1.0]), np.full(200, -20.0)])
    p = np.concatenate([np.array([0.5]), np.full(200, 5e-4)])
    emb = embed_influence_list(d_values, p)
    stats = coverage_of_fixed_influences(
        d_values,
        p,
        np.random.default_rng(seed),
        n_draws,
        bound_B=emb["B"],
    )
    jump = abs(1.0 - 5e-4) * 20.0
    return {
        "coverage_flap_b": stats["coverage_flap_b"],
        "coverage_bernstein": stats["coverage_bernstein"],
        "coverage_normal": stats["coverage_normal"],
        "max_abs_over_B": stats["max_abs_over_B"],
        "jump_over_B": jump / stats["bound_B"] if stats["bound_B"] > 0.0 else np.inf,
        "bound_B": stats["bound_B"],
        "b_max": emb["b_max"],
        "n_excluded": 200.0,
        "p_excluded": 5e-4,
    }


def pregibon_leverage(deltas: np.ndarray, q: np.ndarray, H: np.ndarray) -> np.ndarray:
    """``h_i = w_i Delta_i^T H^{-1} Delta_i`` with ``w_i = q_i(1-q_i)``."""
    w = q * (1.0 - q)
    Hinv_D = np.linalg.solve(H, deltas.T).T
    quad = np.einsum("ij,ij->i", deltas, Hinv_D)
    return w * quad


def ols_leverage_identity(rng: np.random.Generator) -> dict[str, float]:
    """Exact linear fact: an interpolated response, shifted at one row, residuals ``(1-h) delta``.

    ``lambda = 0`` and ``y`` in the column span, so the hat matrix is a projection.
    """
    n, d = 12, 3
    X = rng.normal(size=(n, d))
    # Full column rank with room to spare.
    theta = rng.normal(size=d)
    y = X @ theta
    G = X.T @ X
    Hinv = np.linalg.inv(G)
    fitted_H = X @ Hinv @ X.T
    h = np.diag(fitted_H)
    i = int(np.argmax(h))
    delta = 1.7
    y_shift = y.copy()
    y_shift[i] = y_shift[i] + delta
    theta_hat = Hinv @ (X.T @ y_shift)
    resid = y_shift - X @ theta_hat
    predicted = (1.0 - h[i]) * delta
    return {
        "leverage": float(h[i]),
        "residual": float(resid[i]),
        "predicted": float(predicted),
        "abs_error": float(abs(resid[i] - predicted)),
        "shrink": float(1.0 - h[i]),
    }


def kfold_vs_loo(
    deltas: np.ndarray,
    y: np.ndarray,
    lam: float,
    rng: np.random.Generator,
    folds: tuple[int, ...] = (2, 5, 10),
    n_loo: int = 8,
) -> dict[str, float]:
    """Mean ``|q_K - q_LOO|`` on a fixed subset of indices.

    ``q`` is the held-out probability of the stored label.
    """
    n = deltas.shape[0]
    indices = rng.choice(n, size=min(n_loo, n), replace=False)
    loo_q = np.zeros(indices.shape[0])
    for t, i in enumerate(indices):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        fit = fit_bt(deltas[mask], y[mask], lam)
        q_pos = float(sigmoid(deltas[i] @ fit.theta))
        loo_q[t] = observed_label_prob(np.array([q_pos]), np.array([y[i]]))[0]
    out: dict[str, float] = {"w_min_full": 0.0}
    full = fit_bt(deltas, y, lam)
    out["w_min_full"] = float(np.min(full.q * (1.0 - full.q)))
    for K in folds:
        fold_id = np.arange(n) % K
        q_hat = np.zeros(indices.shape[0])
        for t, i in enumerate(indices):
            mask = fold_id != fold_id[i]
            fit = fit_bt(deltas[mask], y[mask], lam)
            q_pos = float(sigmoid(deltas[i] @ fit.theta))
            q_hat[t] = observed_label_prob(np.array([q_pos]), np.array([y[i]]))[0]
        out[f"mae_K{K}"] = float(np.mean(np.abs(q_hat - loo_q)))
    return out


def ensemble_herd(
    deltas: np.ndarray,
    y: np.ndarray,
    lam: float,
    queries: np.ndarray,
    rng: np.random.Generator,
    n_members: int = 5,
) -> dict[str, float]:
    """Converged linear ensemble: same labels, different initializations."""
    thetas = []
    for _ in range(n_members):
        theta0 = rng.normal(size=deltas.shape[1])
        fit = fit_bt(deltas, y, lam, theta0=theta0)
        thetas.append(fit.theta)
    stacked = np.stack(thetas, axis=0)
    preds = queries @ stacked.T
    std = preds.std(axis=1)
    # Flip influence scale at the shared minimizer.
    fit = fit_bt(deltas, y, lam)
    dtheta = newton_delta_theta(fit.H, deltas, y)
    influence = np.linalg.norm(queries @ dtheta.T, axis=1)
    return {
        "max_pairwise_theta": float(np.max(np.linalg.norm(stacked - stacked[0], axis=1))),
        "max_pred_std": float(np.max(std)),
        "max_flip_influence": float(np.max(influence)),
        "mean_pred_std": float(np.mean(std)),
        "converged": float(fit.converged),
    }


def r6_algebra(rng: np.random.Generator) -> dict[str, float]:
    """Algebraic reduction of ``M`` to the Zhu matrix, and the two divergences."""
    n, d = 8, 3
    deltas = rng.normal(size=(n, d))
    # Weights bounded away from 0 so H_0 is the Fisher piece.
    q = rng.uniform(0.2, 0.8, size=n)
    w = q * (1.0 - q)
    H0 = (deltas.T * w) @ deltas
    lam = 0.4
    H = H0 + lam * np.eye(d)
    Hinv = np.linalg.inv(H)
    # Case p = q: A = H0 = H - lam I.
    A_match = (deltas.T * (q * (1.0 - q))) @ deltas
    M_match = Hinv @ A_match @ Hinv
    zhu = Hinv
    M_expected = Hinv - lam * (Hinv @ Hinv)
    g = rng.normal(size=d)
    g = g / np.linalg.norm(g)
    pen_flap = float(np.sqrt(g @ M_match @ g))
    pen_zhu = float(np.sqrt(g @ zhu @ g))
    pen_formula = float(np.sqrt(max(g @ M_expected @ g, 0.0)))
    # Heterogeneous p: only label 0 carries flip variance.
    p = np.zeros(n)
    p[0] = 0.5
    A_het = (deltas.T * (p * (1.0 - p))) @ deltas
    M_het = Hinv @ A_het @ Hinv
    direction = deltas[0] / np.linalg.norm(deltas[0])
    # g = H v with v orthogonal to Delta_0, so g^T H^{-1} Delta_0 = 0
    # and the FLAP penalty on g vanishes while the Zhu penalty does not.
    basis = np.eye(d)
    v = basis[int(np.argmin(np.abs(basis @ deltas[0])))]
    v = v - direction * float(direction @ v)
    v = v / np.linalg.norm(v)
    quiet = H @ v
    return {
        "algebra_abs": float(np.max(np.abs(M_match - M_expected))),
        "penalty_gap_match": abs(pen_flap - pen_formula),
        "zhu_over_flap_match": pen_zhu / pen_flap if pen_flap > 0 else np.nan,
        "concentrated_flap": float(np.sqrt(max(direction @ M_het @ direction, 0.0))),
        "concentrated_zhu": float(np.sqrt(max(direction @ Hinv @ direction, 0.0))),
        "quiet_flap": float(np.sqrt(max(quiet @ M_het @ quiet, 0.0))),
        "quiet_zhu": float(np.sqrt(max(quiet @ Hinv @ quiet, 0.0))),
        "lambda": lam,
    }


def segment_versus_step(rng: np.random.Generator) -> dict[str, float]:
    """Triangle inequality for the Mahalanobis penalty, and a non-identified split."""
    d = 3
    M = rng.normal(size=(d, d))
    M = M @ M.T + 0.1 * np.eye(d)
    steps = rng.normal(size=(4, d))
    per_step = quad_penalty(steps, M)
    total_phi = steps.sum(axis=0, keepdims=True)
    segment = float(quad_penalty(total_phi, M)[0])
    # Same segment sum, different split: move mass onto one step.
    collapsed = np.zeros_like(steps)
    collapsed[0] = steps.sum(axis=0)
    collapsed_sum = float(np.sum(quad_penalty(collapsed, M)))
    spread_sum = float(np.sum(per_step))
    return {
        "segment_penalty": segment,
        "sum_step_penalty": spread_sum,
        "gap": spread_sum - segment,
        "collapsed_sum": collapsed_sum,
        "split_gap": abs(spread_sum - collapsed_sum),
    }


def _hand_pairs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Deterministic buffer: identified axis, one flipped axis, one clean rare axis.

    Returns deltas, stored labels, clean labels, flip probabilities, ridge.
    """
    lam = 0.35
    rows = []
    y_clean = []
    # Well-covered reward axis e0. theta* component 1.
    for _ in range(16):
        rows.append([1.0, 0.0, 0.0])
        y_clean.append(1.0)
    for _ in range(16):
        rows.append([-1.0, 0.0, 0.0])
        y_clean.append(0.0)
    # Rare but truly rewarded axis e2. Fewer, shorter pairs.
    for _ in range(4):
        rows.append([0.0, 0.0, 0.8])
        y_clean.append(1.0)
    # Planted flip on e1. Clean label is 0; stored label is 1.
    rows.append([0.0, 5.0, 0.0])
    y_clean.append(0.0)
    deltas = np.asarray(rows, dtype=float)
    clean = np.asarray(y_clean, dtype=float)
    stored = clean.copy()
    stored[-1] = 1.0
    p = np.full(deltas.shape[0], 0.05)
    p[-1] = 0.45
    return deltas, stored, clean, p, lam


def _trajectories() -> dict[str, np.ndarray]:
    """Three open-loop trajectories of length 4 in feature space."""
    safe = np.tile(np.array([1.0, 0.0, 0.0]), (4, 1))
    # Scale 10 is past the point where the unpenalized score prefers this
    # trajectory to the safe one (that crossover is between 4 and 6).
    trap = np.tile(np.array([0.0, 10.0, 0.0]), (4, 1))
    rare = np.tile(np.array([0.0, 0.0, 1.1]), (4, 1))
    return {"safe": safe, "trap": trap, "rare": rare}


def trajectory_return(phi: np.ndarray, theta: np.ndarray, gamma: float = 0.9) -> float:
    discounts = gamma ** np.arange(phi.shape[0])
    return float(discounts @ (phi @ theta))


def selector_returns(scores_by_name: dict[str, float], true_by_name: dict[str, float]) -> str:
    return max(scores_by_name, key=scores_by_name.get)


def hand_comparator(z: float = Z_NORMAL) -> dict[str, float | str]:
    """One planted flip. Scores are sums of per-step corrected rewards."""
    deltas, stored, clean, p, lam = _hand_pairs()
    theta_star = np.array([1.0, 0.0, 1.0])
    fit = fit_bt(deltas, stored, lam)
    fit_clean = fit_bt(deltas, clean, lam)
    v, M, Hinv = precompute(deltas, stored, fit.H, p)
    M_s = sandwich_matrix(deltas, stored, fit.q, Hinv)
    b_max = b_max_scalar(deltas, Hinv, p)
    # Ensemble at convergence is the same theta. ENSLCB therefore equals r-hat.
    traj = _trajectories()
    gamma = 0.9
    names = list(traj)
    true_returns = {k: trajectory_return(traj[k], theta_star, gamma) for k in names}

    def _score(method_phi: np.ndarray) -> float:
        discounts = gamma ** np.arange(method_phi.shape[0])
        return float(discounts @ method_phi)

    methods = {}
    rhat = {k: _score(traj[k] @ fit.theta) for k in names}
    flap = {k: _score(flap_scores(traj[k], fit.theta, v, M, z)) for k in names}
    flap_b = {
        k: _score(flap_b_scores(traj[k], fit.theta, v, M, Hinv, b_max)) for k in names
    }
    zhu = {k: _score(zhu_scores(traj[k], fit.theta, Hinv, z)) for k in names}
    sand = {k: _score(sandwich_scores(traj[k], fit.theta, M_s, z)) for k in names}
    # Converged ensemble std is numerical noise; treat ENSLCB as r-hat.
    ens = dict(rhat)
    methods = {
        "rhat": rhat,
        "FLAP": flap,
        "FLAP_B": flap_b,
        "ZHU": zhu,
        "SANDWICH": sand,
        "ENSLCB": ens,
    }
    chosen = {m: selector_returns(methods[m], true_returns) for m in methods}
    true_of = {m: true_returns[chosen[m]] for m in methods}
    # Penalty on the trap state versus the rare state (one step, not discounted).
    trap_x = traj["trap"][:1]
    rare_x = traj["rare"][:1]
    states = np.stack([traj[k][0] for k in ("safe", "trap", "rare")])
    gap = zhu_shape_gap(states, v, M, Hinv, b_max)
    out: dict[str, float | str] = {
        "chosen_rhat": chosen["rhat"],
        "chosen_FLAP": chosen["FLAP"],
        "chosen_FLAP_B": chosen["FLAP_B"],
        "chosen_ZHU": chosen["ZHU"],
        "chosen_SANDWICH": chosen["SANDWICH"],
        "chosen_ENSLCB": chosen["ENSLCB"],
        "true_rhat": true_of["rhat"],
        "true_FLAP": true_of["FLAP"],
        "true_FLAP_B": true_of["FLAP_B"],
        "true_ZHU": true_of["ZHU"],
        "true_SANDWICH": true_of["SANDWICH"],
        "true_ENSLCB": true_of["ENSLCB"],
        "true_safe": true_returns["safe"],
        "true_trap": true_returns["trap"],
        "true_rare": true_returns["rare"],
        "clean_theta_err": float(np.linalg.norm(fit_clean.theta - theta_star)),
        "stored_margin_trap": float(deltas[-1] @ fit.theta),
        "residual_trap": float(fit.q[-1] - stored[-1]),
        "leverage_trap": float(pregibon_leverage(deltas, fit.q, fit.H)[-1]),
        "flap_pen_trap": float(z * quad_penalty(trap_x, M)[0]),
        "zhu_pen_trap": float(z * quad_penalty(trap_x, Hinv)[0]),
        "sand_pen_trap": float(z * quad_penalty(trap_x, M_s)[0]),
        "flap_pen_rare": float(z * quad_penalty(rare_x, M)[0]),
        "zhu_pen_rare": float(z * quad_penalty(rare_x, Hinv)[0]),
        "sand_pen_rare": float(z * quad_penalty(rare_x, M_s)[0]),
        "rhat_trap": rhat["trap"],
        "rhat_rare": rhat["rare"],
        "rhat_safe": rhat["safe"],
        "flap_trap": flap["trap"],
        "flap_rare": flap["rare"],
        "flap_safe": flap["safe"],
        "zhu_trap": zhu["trap"],
        "zhu_rare": zhu["rare"],
        "zhu_safe": zhu["safe"],
        "b_max": b_max,
        "collapse_max_mean_over_t": gap["max_mean_over_t"],
        "collapse_rho_rel_range": gap["rho_rel_range"],
        "collapse_max_sigma2_over_B2": gap["max_sigma2_over_B2"],
    }
    return out


def r1_refit_check(seed: int = SEED_R1) -> dict[str, float]:
    """Formula versus brute-force one-label refits."""
    rng = np.random.default_rng(seed)
    n, d = 24, 4
    lam = 2.0
    deltas = rng.normal(scale=0.45, size=(n, d))
    theta_star = np.array([1.0, 0.3, -0.2, 0.0])
    logits = deltas @ theta_star
    y = (rng.random(n) < sigmoid(logits)).astype(float)
    fit = fit_bt(deltas, y, lam)
    assert fit.converged
    dtheta = newton_delta_theta(fit.H, deltas, y)
    param_err = []
    reward_err = []
    bounds = []
    # A fixed probe direction.
    g = np.array([0.4, -0.2, 0.5, 0.1])
    for i in range(n):
        y_flip = y.copy()
        y_flip[i] = 1.0 - y_flip[i]
        refit = fit_bt(deltas, y_flip, lam, theta0=fit.theta)
        assert refit.converged
        newton_theta = fit.theta + dtheta[i]
        param_err.append(float(np.linalg.norm(refit.theta - newton_theta)))
        reward_err.append(float(abs(g @ (refit.theta - newton_theta))))
        bounds.append(linearization_bound(deltas, lam, dtheta[i]))
    param_err_a = np.asarray(param_err)
    bounds_a = np.asarray(bounds)
    return {
        "max_param_err": float(np.max(param_err_a)),
        "median_param_err": float(np.median(param_err_a)),
        "max_reward_err": float(np.max(reward_err)),
        "max_bound": float(np.max(bounds_a)),
        "max_err_over_bound": float(np.max(param_err_a / bounds_a)),
        "median_step": float(np.median(np.linalg.norm(dtheta, axis=1))),
        "n": float(n),
        "d": float(d),
        "lam": lam,
        "converged": 1.0,
    }


def _equal_influences() -> tuple[np.ndarray, np.ndarray]:
    """Many equal influences. The Lyapunov ratio is ``1/sqrt(n p(1-p))``."""
    d_values = np.full(400, 0.2)
    d_values[::2] *= -1.0
    p = np.full(400, 0.2)
    return d_values, p


def _skewed_influences() -> tuple[np.ndarray, np.ndarray]:
    """One rare negative influence. The normal lower tail is too thin."""
    d_values = np.array([-10.0, 0.25, -0.2, 0.15, 0.1, -0.05])
    p = np.array([0.12, 0.2, 0.2, 0.2, 0.2, 0.2])
    return d_values, p


def _fitted_influences(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, d = 40, 4
    lam = 1.0
    deltas = rng.normal(scale=0.5, size=(n, d))
    y = (rng.random(n) < 0.5).astype(float)
    fit = fit_bt(deltas, y, lam)
    dtheta = newton_delta_theta(fit.H, deltas, y)
    g = rng.normal(size=d)
    d_values = dtheta @ g
    p = np.full(n, 0.2)
    return d_values, p


def coupled_refit_coverage(
    seed: int = SEED_COUPLED,
    n_trials: int = 40,
    n_queries: int = 12,
) -> dict[str, float]:
    """Coupled check: flip, refit, compare FLAP to the same-draw first-order target and to the clean refit.

    This is not the conditional Bernstein experiment. Influences depend on the flips.
    """
    rng = np.random.default_rng(seed)
    n, d = 20, 3
    lam = 1.0
    deltas = rng.normal(scale=0.6, size=(n, d))
    theta_star = np.array([0.8, -0.2, 0.1])
    clean = (rng.random(n) < np.asarray(sigmoid(deltas @ theta_star))).astype(float)
    queries = rng.normal(size=(n_queries, d))
    p = np.full(n, 0.2)
    z = Z_NORMAL
    hit_first = 0
    hit_refit = 0
    total = 0
    abs_gap = []
    for _ in range(n_trials):
        flip = rng.random(n) < p
        stored = clean.copy()
        stored[flip] = 1.0 - stored[flip]
        fit = fit_bt(deltas, stored, lam)
        if not fit.converged:
            continue
        dtheta = newton_delta_theta(fit.H, deltas, stored)
        v, M, _ = precompute(deltas, stored, fit.H, p)
        # First-order clean reconstruction uses the realized flips.
        # Reversing a flipped stored label applies that label's Newton step.
        shift = dtheta.T @ flip.astype(float)
        r_first = queries @ (fit.theta + shift)
        r_flap = flap_scores(queries, fit.theta, v, M, z)
        clean_fit = fit_bt(deltas, clean, lam, theta0=fit.theta)
        r_refit = queries @ clean_fit.theta
        hit_first += int(np.sum(r_flap <= r_first + 1e-9))
        hit_refit += int(np.sum(r_flap <= r_refit + 1e-9))
        abs_gap.append(float(np.mean(np.abs(r_first - r_refit))))
        total += n_queries
    return {
        "coverage_first_order": hit_first / total,
        "coverage_refit": hit_refit / total,
        "mean_abs_linearization_gap": float(np.mean(abs_gap)) if abs_gap else np.nan,
        "n_queries_total": float(total),
    }


def shifted_correlation(seed: int = SEED_SHIFT) -> dict[str, float]:
    """Spearman of penalty with over-estimation on a shifted cloud.

    Buffer covariance is small on axis 1. Queries are shifted along that axis.
    Labels are flipped at epsilon = 0.2. True reward is theta-star, which generated
    the clean labels. Over-estimation is r-hat minus theta-star.
    """
    rng = np.random.default_rng(seed)
    n, d = 36, 4
    lam = 0.5
    cov = np.diag([1.0, 0.05, 1.0, 1.0])
    steps_a = rng.multivariate_normal(np.zeros(d), cov, size=(n, 3))
    steps_b = rng.multivariate_normal(np.zeros(d), cov, size=(n, 3))
    deltas = steps_a.sum(axis=1) - steps_b.sum(axis=1)
    theta_star = np.array([1.0, 0.0, 0.4, -0.2])
    clean = (rng.random(n) < np.asarray(sigmoid(deltas @ theta_star))).astype(float)
    eps = 0.2
    flip = rng.random(n) < eps
    stored = clean.copy()
    stored[flip] = 1.0 - stored[flip]
    fit = fit_bt(deltas, stored, lam)
    p = np.full(n, eps)
    v, M, Hinv = precompute(deltas, stored, fit.H, p)
    M_s = sandwich_matrix(deltas, stored, fit.q, Hinv)
    b_max = b_max_scalar(deltas, Hinv, p)
    # Ensemble members, stopped after one Newton step from different inits,
    # plus the converged fit. Early-stopped std is the ENSLCB comparator.
    member_preds = []
    for j in range(4):
        theta0 = rng.normal(scale=0.5, size=d)
        # One Newton step, not convergence: initialization still visible.
        q0 = np.asarray(sigmoid(deltas @ theta0), dtype=float)
        w = q0 * (1.0 - q0)
        H0 = (deltas.T * w) @ deltas + lam * np.eye(d)
        grad = deltas.T @ (q0 - stored) + lam * theta0
        theta1 = theta0 - np.linalg.solve(H0, grad)
        member_preds.append(theta1)
    members = np.stack(member_preds, axis=0)
    mean_shift = np.array([0.0, 2.5, 0.0, 0.0])
    queries = rng.multivariate_normal(mean_shift, np.eye(d), size=200)
    rhat = queries @ fit.theta
    over = rhat - queries @ theta_star
    pen = {
        "FLAP": quad_penalty(queries, M),
        "ZHU": quad_penalty(queries, Hinv),
        "SANDWICH": quad_penalty(queries, M_s),
        "ENSLCB": (queries @ members.T).std(axis=1),
    }
    out: dict[str, float] = {"n_queries": 200.0, "epsilon": eps}
    for name, values in pen.items():
        rho, _ = spearmanr(values, over)
        out[f"spearman_{name}"] = float(rho)
        out[f"mean_pen_{name}"] = float(np.mean(values))
    # Best of eight fixed trajectories drawn from the shifted law, scored by each rule.
    cands = rng.multivariate_normal(mean_shift, np.eye(d), size=(8, 3))
    discounts = 0.9 ** np.arange(3)

    def _traj_score(per_step: np.ndarray) -> np.ndarray:
        # per_step: (8, 3)
        return discounts @ per_step.T

    rhat_s = np.einsum("taj,j->ta", cands, fit.theta)
    flap_s = np.stack([flap_scores(cands[a], fit.theta, v, M, Z_NORMAL) for a in range(8)])
    zhu_s = np.stack([zhu_scores(cands[a], fit.theta, Hinv, Z_NORMAL) for a in range(8)])
    sand_s = np.stack([sandwich_scores(cands[a], fit.theta, M_s, Z_NORMAL) for a in range(8)])
    ens_mean = np.einsum("taj,mj->tam", cands, members).mean(axis=2)
    ens_std = np.einsum("taj,mj->tam", cands, members).std(axis=2)
    ens_s = ens_mean - Z_NORMAL * ens_std
    true_s = np.einsum("taj,j->ta", cands, theta_star)
    scores = {
        "rhat": _traj_score(rhat_s),
        "FLAP": _traj_score(flap_s),
        "ZHU": _traj_score(zhu_s),
        "SANDWICH": _traj_score(sand_s),
        "ENSLCB": _traj_score(ens_s),
    }
    flap_b_s = np.stack(
        [flap_b_scores(cands[a], fit.theta, v, M, Hinv, b_max) for a in range(8)]
    )
    scores["FLAP_B"] = _traj_score(flap_b_s)
    true_traj = _traj_score(true_s)
    oracle = float(np.max(true_traj))
    for name, sc in scores.items():
        pick = int(np.argmax(sc))
        out[f"return_{name}"] = float(true_traj[pick])
    out["return_oracle"] = oracle
    terms = flap_b_terms(queries, M, Hinv, b_max)
    rho_b, _ = spearmanr(terms["t"], over)
    out["spearman_FLAP_B"] = float(rho_b)
    out["mean_pen_FLAP_B"] = float(np.mean(terms["t"]))
    gap = zhu_shape_gap(queries, v, M, Hinv, b_max)
    out["collapse_max_mean_over_t"] = gap["max_mean_over_t"]
    out["collapse_rho_rel_range"] = gap["rho_rel_range"]
    out["collapse_max_sigma2_over_B2"] = gap["max_sigma2_over_B2"]
    out["b_max"] = b_max
    return out


def heterogeneous_shift(seed: int = SEED_SHIFT + 1) -> dict[str, float]:
    """Same geometry as the shifted cloud, with one high-probability flip."""
    rng = np.random.default_rng(seed)
    n, d = 30, 4
    lam = 0.5
    cov = np.diag([1.0, 0.05, 1.0, 1.0])
    xa = rng.multivariate_normal(np.zeros(d), cov, size=(n, 3)).sum(axis=1)
    xb = rng.multivariate_normal(np.zeros(d), cov, size=(n, 3)).sum(axis=1)
    deltas = xa - xb
    # Plant one long difference on the rare axis and flip it for sure.
    deltas = np.vstack([deltas, np.array([0.0, 4.0, 0.0, 0.0])])
    theta_star = np.array([1.0, 0.0, 0.3, 0.0])
    clean = (rng.random(n) < np.asarray(sigmoid(deltas[:n] @ theta_star))).astype(float)
    clean = np.concatenate([clean, np.array([0.0])])
    stored = clean.copy()
    stored[-1] = 1.0
    # Background Mistake noise at 0.1, planted flip already applied.
    bg = rng.random(n) < 0.1
    stored[:n] = np.where(bg, 1.0 - stored[:n], stored[:n])
    p = np.full(deltas.shape[0], 0.1)
    p[-1] = 0.5
    fit = fit_bt(deltas, stored, lam)
    v, M, Hinv = precompute(deltas, stored, fit.H, p)
    M_s = sandwich_matrix(deltas, stored, fit.q, Hinv)
    queries = rng.multivariate_normal(np.array([0.0, 2.5, 0.0, 0.0]), np.eye(d), size=200)
    over = queries @ fit.theta - queries @ theta_star
    out = {}
    for name, pen in {
        "FLAP": quad_penalty(queries, M),
        "ZHU": quad_penalty(queries, Hinv),
        "SANDWICH": quad_penalty(queries, M_s),
    }.items():
        rho, _ = spearmanr(pen, over)
        out[f"spearman_{name}"] = float(rho)
    return out


def cost_flops(n: int = 100, d: int = 16) -> dict[str, float]:
    """Leading-term operation counts. Not a timing benchmark."""
    # Hessian accumulation: n outer products of d-vectors.
    precompute_ops = n * d * d + d**3
    query_ops = d * d
    return {
        "n": float(n),
        "d": float(d),
        "precompute_leading": float(precompute_ops),
        "query_leading": float(query_ops),
        "query_over_precompute": query_ops / precompute_ops,
    }


def logistic_memorization(seed: int = SEED_R1 + 7) -> dict[str, float]:
    """A high-design-leverage flipped pair is fit tightly; its Pearson residual collapses.

    Pregibon leverage at that solution also collapses, because ``w_i`` does.
    """
    rng = np.random.default_rng(seed)
    n, d = 20, 3
    lam = 0.15
    deltas = rng.normal(scale=0.4, size=(n, d))
    plant = np.zeros(d)
    plant[0] = 6.0
    deltas = np.vstack([deltas, plant])
    y = (rng.random(n) < 0.5).astype(float)
    y = np.concatenate([y, np.array([1.0])])
    fit = fit_bt(deltas, y, lam)
    # Design leverage ignoring saturation: Delta^T (sum Delta Delta^T + lam I)^{-1} Delta.
    G = deltas.T @ deltas + lam * np.eye(d)
    design_h = np.einsum("ij,ij->i", deltas, np.linalg.solve(G, deltas.T).T)
    preg = pregibon_leverage(deltas, fit.q, fit.H)
    resid = np.abs(fit.q - y)
    return {
        "plant_residual": float(resid[-1]),
        "median_residual": float(np.median(resid[:-1])),
        "plant_design_leverage": float(design_h[-1]),
        "median_design_leverage": float(np.median(design_h[:-1])),
        "plant_pregibon": float(preg[-1]),
        "median_pregibon": float(np.median(preg[:-1])),
        "plant_weight": float(fit.q[-1] * (1.0 - fit.q[-1])),
    }


def run_all(n_coverage_draws: int = 4000, n_coupled: int = 40) -> dict:
    """Every numerical check the note quotes."""
    r1 = r1_refit_check()
    rng_cov = np.random.default_rng(SEED_COVERAGE)
    equal_d, equal_p = _equal_influences()
    skewed_d, skewed_p = _skewed_influences()
    fitted = fitted_cheap_bound(SEED_COVERAGE + 1)
    equal_B = embed_influence_list(equal_d, equal_p)["B"]
    skewed_B = embed_influence_list(skewed_d, skewed_p)["B"]
    cov_equal = coverage_of_fixed_influences(
        equal_d, equal_p, rng_cov, n_coverage_draws, bound_B=equal_B
    )
    cov_skewed = coverage_of_fixed_influences(
        skewed_d,
        skewed_p,
        np.random.default_rng(SEED_COVERAGE + 2),
        n_coverage_draws,
        bound_B=skewed_B,
    )
    cov_fitted = coverage_of_fixed_influences(
        fitted["d_values"],
        fitted["p"],
        np.random.default_rng(SEED_COVERAGE + 3),
        n_coverage_draws,
        bound_B=float(fitted["B"]),
    )
    failed = assumption_failure(n_draws=n_coverage_draws)
    coupled = coupled_refit_coverage(n_trials=n_coupled)
    hand = hand_comparator()
    shift = shifted_correlation()
    hetero = heterogeneous_shift()
    ols = ols_leverage_identity(np.random.default_rng(SEED_R1 + 3))
    memo = logistic_memorization()
    # K-fold rate on a mild-margin design (weights bounded away from zero).
    rng_k = np.random.default_rng(SEED_KFOLD)
    kd, kq = 30, 3
    deltas_k = rng_k.normal(scale=0.3, size=(kd, kq))
    y_k = (rng_k.random(kd) < np.asarray(sigmoid(deltas_k @ np.array([0.2, -0.1, 0.05])))).astype(float)
    kfold = kfold_vs_loo(deltas_k, y_k, lam=1.0, rng=np.random.default_rng(SEED_KFOLD + 1))
    herd = ensemble_herd(
        deltas_k,
        y_k,
        lam=1.0,
        queries=rng_k.normal(size=(30, kq)),
        rng=np.random.default_rng(SEED_ENSEMBLE),
    )
    algebra = r6_algebra(np.random.default_rng(SEED_R1 + 9))
    segment = segment_versus_step(np.random.default_rng(SEED_R1 + 11))
    flops = cost_flops()
    return {
        "r1": r1,
        "coverage_equal": cov_equal,
        "coverage_skewed": cov_skewed,
        "coverage_fitted": cov_fitted,
        "assumption_failure": failed,
        "coupled": coupled,
        "hand": hand,
        "shift": shift,
        "hetero": hetero,
        "ols": ols,
        "memorization": memo,
        "kfold": kfold,
        "herd": herd,
        "r6": algebra,
        "segment": segment,
        "flops": flops,
        "seeds": {
            "r1": SEED_R1,
            "coverage": SEED_COVERAGE,
            "coupled": SEED_COUPLED,
            "shift": SEED_SHIFT,
            "kfold": SEED_KFOLD,
            "ensemble": SEED_ENSEMBLE,
            "assumption": SEED_ASSUMPTION,
        },
    }


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 140,
            "savefig.dpi": 160,
            "pdf.fonttype": 42,
            "axes.grid": False,
        }
    )


def render_figures(summary: dict, fig_dir: Path = FIG_DIR) -> None:
    """Write the five figures the note includes."""
    _style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        "FLAP": "#1b4f72",
        "ZHU": "#b9770e",
        "SANDWICH": "#6c3483",
        "ENSLCB": "#1e8449",
        "normal": "#1b4f72",
        "bernstein": "#922b21",
    }

    # Figure 1: R1 is summarized as bars of error versus bound, plus the OLS identity.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    r1 = summary["r1"]
    r1_vals = [r1["median_param_err"], r1["max_param_err"], r1["max_bound"]]
    axes[0].bar(
        ["median\nparam. error", "max\nparam. error", "max bound"],
        r1_vals,
        color=["#1b4f72", "#1b4f72", "#aab7b8"],
        width=0.7,
    )
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Euclidean error")
    axes[0].set_title("Newton step versus refit")
    for rect, val in zip(axes[0].patches, r1_vals):
        axes[0].text(
            rect.get_x() + rect.get_width() / 2,
            val * 1.15,
            f"{val:.4f}" if val < 0.05 else f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[0].set_ylim(min(r1_vals) * 0.4, max(r1_vals) * 2.2)
    ols = summary["ols"]
    axes[1].bar(
        ["predicted", "residual"],
        [ols["predicted"], ols["residual"]],
        color=["#aab7b8", "#1b4f72"],
        width=0.55,
    )
    axes[1].set_title("Linear residual identity")
    axes[1].set_ylabel("Value at the shifted row")
    fig.tight_layout(pad=0.6)
    fig.savefig(fig_dir / "flap_r1_r4.pdf")
    plt.close(fig)

    # Figure 2: coverage of z=1.64, the state-dependent radius, and FLAP_B.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15), gridspec_kw={"width_ratios": [1.7, 1.0]})
    labels = [
        "equal\n1.64",
        "equal\nBernstein",
        "equal\nFLAP_B",
        "skewed\n1.64",
        "skewed\nBernstein",
        "skewed\nFLAP_B",
    ]
    vals = [
        summary["coverage_equal"]["coverage_normal"],
        summary["coverage_equal"]["coverage_bernstein"],
        summary["coverage_equal"]["coverage_flap_b"],
        summary["coverage_skewed"]["coverage_normal"],
        summary["coverage_skewed"]["coverage_bernstein"],
        summary["coverage_skewed"]["coverage_flap_b"],
    ]
    cheap = "#0e6655"
    bar_colors = [
        colors["normal"],
        colors["bernstein"],
        cheap,
        colors["normal"],
        colors["bernstein"],
        cheap,
    ]
    axes[0].bar(labels, vals, color=bar_colors, width=0.72)
    axes[0].axhline(1.0 - ALPHA, color="black", lw=0.8, ls="--")
    axes[0].set_ylim(0.0, 1.08)
    axes[0].set_ylabel("Empirical coverage")
    axes[0].set_title("Fixed influences")
    axes[0].tick_params(axis="x", labelsize=7)
    fail = summary["assumption_failure"]
    axes[1].bar(
        ["FLAP_B", "state\nBernstein"],
        [fail["coverage_flap_b"], fail["coverage_bernstein"]],
        color=[cheap, colors["bernstein"]],
        width=0.62,
    )
    axes[1].axhline(1.0 - ALPHA, color="black", lw=0.8, ls="--")
    axes[1].set_ylim(0.0, 1.08)
    axes[1].set_title(r"Labels with $p_i<10^{-3}$")
    axes[1].tick_params(axis="x", labelsize=8)
    fig.tight_layout(pad=0.45)
    fig.savefig(fig_dir / "flap_r2_coverage.pdf")
    plt.close(fig)

    # Figure 3: comparators on the shifted cloud and the hand trajectories.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    names = ["FLAP", "ZHU", "SANDWICH"]
    rhos = [summary["hetero"][f"spearman_{n}"] for n in names]
    ret_names = ["FLAP", "ZHU", "SANDWICH", "ENSLCB"]
    rets = [summary["hand"][f"true_{n}"] for n in ret_names]
    axes[0].bar(names, rhos, color=[colors[n] for n in names], width=0.7)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("Spearman with over-estimate")
    axes[0].set_title("Planted flip, shifted queries")
    axes[0].tick_params(axis="x", labelrotation=15)
    axes[1].bar(ret_names, rets, color=[colors[n] for n in ret_names], width=0.7)
    axes[1].axhline(float(summary["hand"]["true_rare"]), color="black", lw=0.8, ls="--")
    axes[1].set_ylabel("True return of selection")
    axes[1].set_title("Three designed trajectories")
    axes[1].tick_params(axis="x", labelrotation=15)
    fig.tight_layout(pad=0.6)
    fig.savefig(fig_dir / "flap_comparators.pdf")
    plt.close(fig)

    # Figure 4: herd and Zhu divergence.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    herd = summary["herd"]
    herd_vals = [max(herd["max_pred_std"], 0.0), herd["max_flip_influence"]]
    axes[0].bar(
        ["max ensemble\nstd", "max |flip\ninfluence|"],
        herd_vals,
        color=["#1e8449", "#1b4f72"],
        width=0.55,
    )
    axes[0].text(0, herd["max_flip_influence"] * 0.04, "0", ha="center", va="bottom", fontsize=8)
    axes[0].set_title("Converged linear ensemble")
    axes[0].set_ylabel("Reward units")
    r6 = summary["r6"]
    axes[1].bar(
        ["quiet\nFLAP", "quiet\nZHU", "aligned\nFLAP", "aligned\nZHU"],
        [r6["quiet_flap"], r6["quiet_zhu"], r6["concentrated_flap"], r6["concentrated_zhu"]],
        color=["#1b4f72", "#b9770e", "#1b4f72", "#b9770e"],
        width=0.7,
    )
    axes[1].set_title("Heterogeneous flip variance")
    axes[1].set_ylabel("Penalty at z = 1")
    fig.tight_layout(pad=0.6)
    fig.savefig(fig_dir / "flap_r5_r6.pdf")
    plt.close(fig)

    # Figure 5: segment triangle inequality.
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    seg = summary["segment"]
    ax.bar(
        ["segment\nnorm", "sum of\nstep norms", "collapsed\nsplit"],
        [seg["segment_penalty"], seg["sum_step_penalty"], seg["collapsed_sum"]],
        color=["#1b4f72", "#b9770e", "#aab7b8"],
        width=0.65,
    )
    ax.set_ylabel("Mahalanobis penalty")
    ax.set_title("Same segment sum, three readings")
    fig.tight_layout(pad=0.5)
    fig.savefig(fig_dir / "flap_r8_segment.pdf")
    plt.close(fig)


def _tex_float(x: float, digits: int = 3) -> str:
    if isinstance(x, str):
        return x
    if not np.isfinite(x):
        return "\\infty"
    return f"{x:.{digits}f}"


def write_generated_tex(summary: dict, path: Path | None = None) -> None:
    path = path or (THEORY_DIR / "flap_toy_generated.tex")
    path.parent.mkdir(parents=True, exist_ok=True)
    h = summary["hand"]
    lines = [
        "% Auto-generated by nsd/toy/flap_toy.py. Do not edit.",
        f"\\newcommand{{\\FlapROneMaxErr}}{{{_tex_float(summary['r1']['max_param_err'], 4)}}}",
        f"\\newcommand{{\\FlapROneMedErr}}{{{_tex_float(summary['r1']['median_param_err'], 4)}}}",
        f"\\newcommand{{\\FlapROneBound}}{{{_tex_float(summary['r1']['max_bound'], 2)}}}",
        f"\\newcommand{{\\FlapROneRatio}}{{{_tex_float(summary['r1']['max_err_over_bound'], 4)}}}",
        f"\\newcommand{{\\FlapCovEqN}}{{{_tex_float(summary['coverage_equal']['coverage_normal'])}}}",
        f"\\newcommand{{\\FlapCovEqB}}{{{_tex_float(summary['coverage_equal']['coverage_bernstein'])}}}",
        f"\\newcommand{{\\FlapCovSkN}}{{{_tex_float(summary['coverage_skewed']['coverage_normal'])}}}",
        f"\\newcommand{{\\FlapCovSkB}}{{{_tex_float(summary['coverage_skewed']['coverage_bernstein'])}}}",
        f"\\newcommand{{\\FlapCovFitN}}{{{_tex_float(summary['coverage_fitted']['coverage_normal'])}}}",
        f"\\newcommand{{\\FlapCovFitB}}{{{_tex_float(summary['coverage_fitted']['coverage_bernstein'])}}}",
        f"\\newcommand{{\\FlapLyapEq}}{{{_tex_float(summary['coverage_equal']['max_abs_over_sigma'], 3)}}}",
        f"\\newcommand{{\\FlapLyapSk}}{{{_tex_float(summary['coverage_skewed']['max_abs_over_sigma'], 2)}}}",
        f"\\newcommand{{\\FlapLyapFit}}{{{_tex_float(summary['coverage_fitted']['max_abs_over_sigma'], 2)}}}",
        f"\\newcommand{{\\FlapZBernEq}}{{{_tex_float(summary['coverage_equal']['z_bernstein'], 2)}}}",
        f"\\newcommand{{\\FlapZBernSk}}{{{_tex_float(summary['coverage_skewed']['z_bernstein'], 2)}}}",
        f"\\newcommand{{\\FlapCoupledFirst}}{{{_tex_float(summary['coupled']['coverage_first_order'])}}}",
        f"\\newcommand{{\\FlapCoupledRefit}}{{{_tex_float(summary['coupled']['coverage_refit'])}}}",
        f"\\newcommand{{\\FlapLinGap}}{{{_tex_float(summary['coupled']['mean_abs_linearization_gap'], 4)}}}",
        f"\\newcommand{{\\FlapOLSErr}}{{{_tex_float(summary['ols']['abs_error'], 6)}}}",
        f"\\newcommand{{\\FlapOLSShrink}}{{{_tex_float(summary['ols']['shrink'])}}}",
        f"\\newcommand{{\\FlapPlantResid}}{{{_tex_float(summary['memorization']['plant_residual'], 4)}}}",
        f"\\newcommand{{\\FlapMedResid}}{{{_tex_float(summary['memorization']['median_residual'], 3)}}}",
        f"\\newcommand{{\\FlapPlantPreg}}{{{_tex_float(summary['memorization']['plant_pregibon'], 4)}}}",
        f"\\newcommand{{\\FlapPlantDesign}}{{{_tex_float(summary['memorization']['plant_design_leverage'], 2)}}}",
        f"\\newcommand{{\\FlapMedDesign}}{{{_tex_float(summary['memorization']['median_design_leverage'], 2)}}}",
        f"\\newcommand{{\\FlapKTwo}}{{{_tex_float(summary['kfold']['mae_K2'], 4)}}}",
        f"\\newcommand{{\\FlapKFive}}{{{_tex_float(summary['kfold']['mae_K5'], 4)}}}",
        f"\\newcommand{{\\FlapKTen}}{{{_tex_float(summary['kfold']['mae_K10'], 4)}}}",
        f"\\newcommand{{\\FlapHerdStd}}{{{_tex_float(summary['herd']['max_pred_std'], 6)}}}",
        f"\\newcommand{{\\FlapHerdInf}}{{{_tex_float(summary['herd']['max_flip_influence'], 3)}}}",
        f"\\newcommand{{\\FlapRSixAlg}}{{{_tex_float(summary['r6']['algebra_abs'], 8)}}}",
        f"\\newcommand{{\\FlapQuietF}}{{{_tex_float(summary['r6']['quiet_flap'], 4)}}}",
        f"\\newcommand{{\\FlapQuietZ}}{{{_tex_float(summary['r6']['quiet_zhu'], 3)}}}",
        f"\\newcommand{{\\FlapSegGap}}{{{_tex_float(summary['segment']['gap'], 3)}}}",
        f"\\newcommand{{\\FlapSplitGap}}{{{_tex_float(summary['segment']['split_gap'], 3)}}}",
        f"\\newcommand{{\\FlapSpFLAP}}{{{_tex_float(summary['shift']['spearman_FLAP'])}}}",
        f"\\newcommand{{\\FlapSpZHU}}{{{_tex_float(summary['shift']['spearman_ZHU'])}}}",
        f"\\newcommand{{\\FlapSpSAND}}{{{_tex_float(summary['shift']['spearman_SANDWICH'])}}}",
        f"\\newcommand{{\\FlapSpENS}}{{{_tex_float(summary['shift']['spearman_ENSLCB'])}}}",
        f"\\newcommand{{\\FlapRetFLAP}}{{{_tex_float(summary['shift']['return_FLAP'])}}}",
        f"\\newcommand{{\\FlapRetZHU}}{{{_tex_float(summary['shift']['return_ZHU'])}}}",
        f"\\newcommand{{\\FlapRetSAND}}{{{_tex_float(summary['shift']['return_SANDWICH'])}}}",
        f"\\newcommand{{\\FlapRetENS}}{{{_tex_float(summary['shift']['return_ENSLCB'])}}}",
        f"\\newcommand{{\\FlapRetRhat}}{{{_tex_float(summary['shift']['return_rhat'])}}}",
        f"\\newcommand{{\\FlapRetOracle}}{{{_tex_float(summary['shift']['return_oracle'])}}}",
        f"\\newcommand{{\\FlapHetFLAP}}{{{_tex_float(summary['hetero']['spearman_FLAP'])}}}",
        f"\\newcommand{{\\FlapHetZHU}}{{{_tex_float(summary['hetero']['spearman_ZHU'])}}}",
        f"\\newcommand{{\\FlapHetSAND}}{{{_tex_float(summary['hetero']['spearman_SANDWICH'])}}}",
        f"\\newcommand{{\\FlapHandFLAP}}{{{h['chosen_FLAP']}}}",
        f"\\newcommand{{\\FlapHandZHU}}{{{h['chosen_ZHU']}}}",
        f"\\newcommand{{\\FlapHandSAND}}{{{h['chosen_SANDWICH']}}}",
        f"\\newcommand{{\\FlapHandENS}}{{{h['chosen_ENSLCB']}}}",
        f"\\newcommand{{\\FlapHandRhat}}{{{h['chosen_rhat']}}}",
        f"\\newcommand{{\\FlapHandTrueFLAP}}{{{_tex_float(float(h['true_FLAP']))}}}",
        f"\\newcommand{{\\FlapHandTrueZHU}}{{{_tex_float(float(h['true_ZHU']))}}}",
        f"\\newcommand{{\\FlapHandTrueSAND}}{{{_tex_float(float(h['true_SANDWICH']))}}}",
        f"\\newcommand{{\\FlapHandTrueRhat}}{{{_tex_float(float(h['true_rhat']))}}}",
        f"\\newcommand{{\\FlapHandTrueRare}}{{{_tex_float(float(h['true_rare']))}}}",
        f"\\newcommand{{\\FlapPenTrapF}}{{{_tex_float(float(h['flap_pen_trap']))}}}",
        f"\\newcommand{{\\FlapPenTrapZ}}{{{_tex_float(float(h['zhu_pen_trap']))}}}",
        f"\\newcommand{{\\FlapPenTrapS}}{{{_tex_float(float(h['sand_pen_trap']))}}}",
        f"\\newcommand{{\\FlapPenRareF}}{{{_tex_float(float(h['flap_pen_rare']))}}}",
        f"\\newcommand{{\\FlapPenRareZ}}{{{_tex_float(float(h['zhu_pen_rare']))}}}",
        f"\\newcommand{{\\FlapResidTrap}}{{{_tex_float(float(h['residual_trap']), 4)}}}",
        f"\\newcommand{{\\FlapCovEqC}}{{{_tex_float(summary['coverage_equal']['coverage_flap_b'])}}}",
        f"\\newcommand{{\\FlapCovSkC}}{{{_tex_float(summary['coverage_skewed']['coverage_flap_b'])}}}",
        f"\\newcommand{{\\FlapCovFitC}}{{{_tex_float(summary['coverage_fitted']['coverage_flap_b'])}}}",
        f"\\newcommand{{\\FlapCsEq}}{{{_tex_float(summary['coverage_equal']['max_abs_over_B'], 3)}}}",
        f"\\newcommand{{\\FlapCsSk}}{{{_tex_float(summary['coverage_skewed']['max_abs_over_B'], 3)}}}",
        f"\\newcommand{{\\FlapCsFit}}{{{_tex_float(summary['coverage_fitted']['max_abs_over_B'], 3)}}}",
        f"\\newcommand{{\\FlapRatEq}}{{{_tex_float(summary['coverage_equal']['t_ratio'], 3)}}}",
        f"\\newcommand{{\\FlapRatSk}}{{{_tex_float(summary['coverage_skewed']['t_ratio'], 3)}}}",
        f"\\newcommand{{\\FlapRatFit}}{{{_tex_float(summary['coverage_fitted']['t_ratio'], 3)}}}",
        f"\\newcommand{{\\FlapFailCov}}{{{_tex_float(summary['assumption_failure']['coverage_flap_b'])}}}",
        f"\\newcommand{{\\FlapFailState}}{{{_tex_float(summary['assumption_failure']['coverage_bernstein'])}}}",
        f"\\newcommand{{\\FlapFailRatio}}{{{_tex_float(summary['assumption_failure']['max_abs_over_B'], 2)}}}",
        f"\\newcommand{{\\FlapFailN}}{{{_tex_float(summary['assumption_failure']['n_excluded'], 0)}}}",
        f"\\newcommand{{\\FlapFailP}}{{{_tex_float(summary['assumption_failure']['p_excluded'], 4)}}}",
        f"\\newcommand{{\\FlapHandB}}{{{h['chosen_FLAP_B']}}}",
        f"\\newcommand{{\\FlapHandTrueB}}{{{_tex_float(float(h['true_FLAP_B']))}}}",
        f"\\newcommand{{\\FlapColTMean}}{{{_tex_float(float(h['collapse_max_mean_over_t']), 3)}}}",
        f"\\newcommand{{\\FlapColTRho}}{{{_tex_float(float(h['collapse_rho_rel_range']), 3)}}}",
        f"\\newcommand{{\\FlapColTSig}}{{{_tex_float(float(h['collapse_max_sigma2_over_B2']), 3)}}}",
        f"\\newcommand{{\\FlapSpB}}{{{_tex_float(summary['shift']['spearman_FLAP_B'])}}}",
        f"\\newcommand{{\\FlapRetB}}{{{_tex_float(summary['shift']['return_FLAP_B'])}}}",
        f"\\newcommand{{\\FlapColIMean}}{{{_tex_float(summary['shift']['collapse_max_mean_over_t'], 3)}}}",
        f"\\newcommand{{\\FlapColIRho}}{{{_tex_float(summary['shift']['collapse_rho_rel_range'], 3)}}}",
        f"\\newcommand{{\\FlapColISig}}{{{_tex_float(summary['shift']['collapse_max_sigma2_over_B2'], 3)}}}",
        "",
    ]
    path.write_text("\n".join(lines))


def write_results_json(summary: dict, path: Path | None = None) -> None:
    path = path or (THEORY_DIR / "flap_toy_results.json")

    def _convert(obj):
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        if isinstance(obj, float):
            if np.isnan(obj):
                return None
            return obj
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj

    path.write_text(json.dumps(_convert(summary), indent=2, sort_keys=True) + "\n")


def main() -> None:
    summary = run_all()
    THEORY_DIR.mkdir(parents=True, exist_ok=True)
    render_figures(summary)
    write_generated_tex(summary)
    write_results_json(summary)
    print(json.dumps({k: summary[k] for k in ("r1", "coverage_equal", "coverage_skewed", "coverage_fitted", "hand", "shift", "hetero", "herd", "memorization", "kfold", "segment", "coupled")}, indent=2))


if __name__ == "__main__":
    main()
