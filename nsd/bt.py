"""Bradley–Terry likelihood, converged MLE, and scripted teachers.

Assumptions
-----------
- Labels y ∈ {0,1}; margin m = θᵀ Δφ; P(y=1) = σ(m) under BT.
- fit_bt_exact minimizes SUM NLL + 0.5 π₀ ‖θ‖² (prior washes out with n).
- No silent truncation of pairs. Optimizer raises if ‖∇‖ ≥ grad_tol.

Units: dimensionless logits; π₀ has units 1/(feature²).

Failure modes: empty data → θ=0; singular H → Newton falls back to L-BFGS then
raises if still not converged.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.optimize import minimize

LEGACY_RIDGE = 1e-3


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x = np.clip(np.asarray(x, dtype=float), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def fit_bt_mle_truncated_legacy(
    deltas: np.ndarray,
    labels: np.ndarray,
    theta0: np.ndarray,
    n_steps: int = 80,
    lr: float = 0.25,
) -> np.ndarray:
    """LEGACY mean-NLL SGD (under-converged). Reproduce pre-C6 numbers only."""
    theta = theta0.astype(float).copy()
    for _ in range(n_steps):
        margins = deltas @ theta
        p = sigmoid(margins)
        resid = p - labels
        grad = (resid[:, None] * deltas).mean(axis=0) + LEGACY_RIDGE * theta
        theta = theta - lr * grad
    return theta


def fit_bt_exact(
    deltas: np.ndarray,
    labels: np.ndarray,
    theta0: np.ndarray | None = None,
    prior_precision: float = 1.0,
    grad_tol: float = 1e-8,
    max_iter: int = 200,
    assert_converged: bool = True,
) -> Tuple[np.ndarray, dict]:
    """Converged BT-MLE: SUM NLL + 0.5 * prior_precision * ‖θ‖² (C6)."""
    deltas = np.asarray(deltas, dtype=float)
    labels = np.asarray(labels, dtype=float)
    if deltas.ndim != 2 or len(deltas) == 0:
        d = int(theta0.shape[0]) if theta0 is not None else 2
        th = np.zeros(d)
        info = {
            "n_iter": 0,
            "grad_norm": 0.0,
            "converged": True,
            "prior_precision": prior_precision,
            "solver": "empty",
        }
        return th, info

    n, d = deltas.shape
    theta = np.zeros(d) if theta0 is None else np.asarray(theta0, dtype=float).copy()
    if theta.shape[0] != d:
        theta = np.zeros(d)

    def nll_and_grad_hess(th: np.ndarray):
        m = deltas @ th
        m_clip = np.clip(m, -40.0, 40.0)
        softplus = np.where(
            m_clip > 0, m_clip + np.log1p(np.exp(-m_clip)), np.log1p(np.exp(m_clip))
        )
        loss = float(np.sum(softplus - labels * m)) + 0.5 * prior_precision * float(th @ th)
        p = 1.0 / (1.0 + np.exp(-m_clip))
        resid = p - labels
        grad = deltas.T @ resid + prior_precision * th
        w = p * (1.0 - p)
        H = (deltas * w[:, None]).T @ deltas + prior_precision * np.eye(d)
        return loss, grad, H

    converged = False
    gnorm = float("inf")
    it = 0
    solver = "newton"
    for it in range(1, max_iter + 1):
        loss, grad, H = nll_and_grad_hess(theta)
        gnorm = float(np.linalg.norm(grad))
        if gnorm < grad_tol:
            converged = True
            break
        try:
            step = -np.linalg.solve(H + 1e-12 * np.eye(d), grad)
        except np.linalg.LinAlgError:
            step = -grad / (prior_precision + 1e-8)
        t = 1.0
        armijo_c = 1e-4
        accepted = False
        for _ in range(30):
            th_new = theta + t * step
            loss_new, _, _ = nll_and_grad_hess(th_new)
            if loss_new <= loss + armijo_c * t * float(grad @ step):
                theta = th_new
                accepted = True
                break
            t *= 0.5
        if not accepted:
            break

    if gnorm < grad_tol:
        converged = True

    if not converged:
        solver = "lbfgs"

        def fun(th: np.ndarray) -> float:
            return nll_and_grad_hess(th)[0]

        def jac(th: np.ndarray) -> np.ndarray:
            return nll_and_grad_hess(th)[1]

        res = minimize(
            fun,
            theta,
            jac=jac,
            method="L-BFGS-B",
            options={"ftol": 1e-15, "gtol": grad_tol, "maxiter": 2000, "maxfun": 20000},
        )
        theta = np.asarray(res.x, dtype=float)
        _, grad, _ = nll_and_grad_hess(theta)
        gnorm = float(np.linalg.norm(grad))
        it = it + int(res.nit)
        converged = gnorm < grad_tol or bool(res.success and gnorm < 1e-6)
        if not converged or gnorm >= grad_tol:
            for _ in range(50):
                loss, grad, H = nll_and_grad_hess(theta)
                gnorm = float(np.linalg.norm(grad))
                if gnorm < grad_tol:
                    converged = True
                    break
                try:
                    step = -np.linalg.solve(H + 1e-12 * np.eye(d), grad)
                except np.linalg.LinAlgError:
                    break
                theta = theta + step
                it += 1
            gnorm = float(np.linalg.norm(nll_and_grad_hess(theta)[1]))
            converged = gnorm < grad_tol

    info = {
        "n_iter": it,
        "grad_norm": gnorm,
        "converged": converged,
        "prior_precision": prior_precision,
        "n_pairs": n,
        "solver": solver,
    }
    if assert_converged and not converged:
        raise RuntimeError(
            f"fit_bt_exact did not converge: ||grad||={gnorm:.3e} after {it} iters "
            f"(n={n}, d={d}, pi0={prior_precision}, solver={solver})"
        )
    if not np.all(np.isfinite(theta)):
        raise RuntimeError("fit_bt_exact produced non-finite theta")
    return theta, info


def laplace_posterior_cov(deltas: np.ndarray, theta: np.ndarray, prior_precision: float = 1.0) -> np.ndarray:
    """Cov ≈ (F + π₀ I)⁻¹ at MAP θ."""
    deltas = np.asarray(deltas, dtype=float)
    m = np.clip(deltas @ theta, -40.0, 40.0)
    p = 1.0 / (1.0 + np.exp(-m))
    w = p * (1.0 - p)
    F = (deltas * w[:, None]).T @ deltas + prior_precision * np.eye(deltas.shape[1])
    return np.linalg.inv(F)


# --- teachers (pure NumPy; Walker differential-tested against reward_model) ---

def label_bt(delta_r: np.ndarray, rng: np.random.Generator, beta: float = 1.0) -> np.ndarray:
    """BT / Stoc: P(prefer 2) = σ(β ΔR), ΔR = r2 - r1."""
    p = sigmoid(beta * np.asarray(delta_r, dtype=float))
    return (rng.random(len(p)) < p).astype(np.int64)


def label_mistake(delta_r: np.ndarray, rng: np.random.Generator, eps: float) -> np.ndarray:
    y = (np.asarray(delta_r) > 0).astype(np.int64)
    # ties: fair coin
    ties = np.asarray(delta_r) == 0
    y[ties] = (rng.random(ties.sum()) < 0.5).astype(np.int64)
    flip = rng.random(len(y)) < eps
    y = y.copy()
    y[flip] = 1 - y[flip]
    return y


def label_equal(delta_r: np.ndarray, thresh: float) -> np.ndarray:
    """Return -1 for |ΔR|<thresh else hard GT (1 if ΔR>0)."""
    d = np.asarray(delta_r, dtype=float)
    y = (d > 0).astype(np.int64)
    y[np.abs(d) < thresh] = -1
    return y


def expected_bt_accuracy(abs_margins: np.ndarray, beta: float) -> float:
    abs_margins = np.asarray(abs_margins, dtype=np.float64).reshape(-1)
    if abs_margins.size == 0:
        return float("nan")
    return float(np.mean(sigmoid(float(beta) * abs_margins)))


def bisect_beta_for_target_acc(
    abs_margins: np.ndarray,
    target_acc: float,
    lo: float = 1e-3,
    hi: float = 1e3,
    iters: int = 60,
) -> float:
    """Bisection so E[acc] ≈ target_acc (matches BPref.reward_model)."""
    abs_margins = np.asarray(abs_margins, dtype=np.float64).reshape(-1)
    target = float(target_acc)
    if abs_margins.size == 0:
        return float("nan")
    a_lo = expected_bt_accuracy(abs_margins, lo)
    a_hi = expected_bt_accuracy(abs_margins, hi)
    if not (a_lo == a_lo and a_hi == a_hi):
        return float("nan")
    if target <= a_lo:
        return float(lo)
    if target >= a_hi:
        return float(hi)
    left, right = float(lo), float(hi)
    for _ in range(int(iters)):
        mid = 0.5 * (left + right)
        if expected_bt_accuracy(abs_margins, mid) < target:
            left = mid
        else:
            right = mid
    return float(0.5 * (left + right))


def label_bt_matched(
    delta_r: np.ndarray,
    rng: np.random.Generator,
    target_acc: float,
    tie_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Accuracy-matched BT: bisect β on non-ties, sample labels, return (labels, beta_t)."""
    delta = np.asarray(delta_r, dtype=float).reshape(-1)
    if tie_mask is None:
        tie_mask = delta == 0
    nontie = ~np.asarray(tie_mask, dtype=bool).reshape(-1)
    abs_m = np.abs(delta[nontie])
    beta_t = bisect_beta_for_target_acc(abs_m, target_acc)
    if beta_t != beta_t:
        beta_t = 1.0
    p = sigmoid(beta_t * delta)
    labels = (rng.random(len(p)) < p).astype(np.int64)
    return labels, float(beta_t)
