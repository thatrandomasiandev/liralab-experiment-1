"""Fisher / uncheckedness / κ family — single implementation for toy and Walker.

Assumptions
-----------
- F is the (possibly curvature-weighted) Gram of preference features Δφ or Δg.
- U = τ (F + τ I)^{-1}; eigenvalues of U lie in (0, 1] when τ>0 and F ⪰ 0.
- Ratio κ = (wᵀ U m) / (wᵀ m); κ_abs = (wᵀ U m) / s; gated κ = κ iff wᵀm > c·SE else nan.

Failure modes: near-zero denominators → nan; non-PSD F → numerical error raised by solve.
"""
from __future__ import annotations

from math import erf
from typing import Tuple

import numpy as np

PROXY_STD_FLOOR = 1e-8
WTM_BOOT_SE_FLOOR = 1e-12
GATED_SE_MULT = 2.0


def fisher_matrix(
    deltas: np.ndarray,
    theta: np.ndarray | None = None,
    *,
    curvature: bool = True,
) -> np.ndarray:
    """F = Σ w_i Δ_i Δ_iᵀ. If curvature and θ given, w_i = p_i(1-p_i); else w_i=1."""
    deltas = np.asarray(deltas, dtype=float)
    if deltas.size == 0:
        raise ValueError("fisher_matrix: empty deltas")
    if not curvature or theta is None:
        return deltas.T @ deltas
    m = np.clip(deltas @ np.asarray(theta, dtype=float), -40.0, 40.0)
    p = 1.0 / (1.0 + np.exp(-m))
    w = p * (1.0 - p)
    return (deltas * w[:, None]).T @ deltas


def unchecked_operator(f: np.ndarray, tau: float) -> np.ndarray:
    """U = τ (F + τ I)^{-1}."""
    f = np.asarray(f, dtype=float)
    tau = float(tau)
    if tau <= 0:
        raise ValueError("tau must be positive")
    d = f.shape[0]
    return tau * np.linalg.inv(f + tau * np.eye(d))


def kappa_rho_from_fu(w: np.ndarray, u: np.ndarray, m: np.ndarray) -> Tuple[float, float, float]:
    """Return (κ_ratio, ρ, wᵀm). Matches probe_nullspace_drift.kappa_rho_from_fu."""
    w = np.asarray(w, dtype=float)
    u = np.asarray(u, dtype=float)
    m = np.asarray(m, dtype=float)
    m_norm = float(np.linalg.norm(m))
    um = u @ m
    rho = float(np.linalg.norm(um) / m_norm) if m_norm > 1e-12 else float("nan")
    wtm = float(w @ m)
    kappa = float(w @ um / wtm) if abs(wtm) > 1e-12 else float("nan")
    return kappa, rho, wtm


def kappa_ratio(w: np.ndarray, u: np.ndarray, m: np.ndarray) -> float:
    return kappa_rho_from_fu(w, u, m)[0]


def drift_fraction_rho(u: np.ndarray, m: np.ndarray) -> float:
    return kappa_rho_from_fu(np.ones_like(m), u, m)[1]  # unused w; call carefully


def rho_from_fu(u: np.ndarray, m: np.ndarray) -> float:
    m_norm = float(np.linalg.norm(m))
    if m_norm <= 1e-12:
        return float("nan")
    return float(np.linalg.norm(u @ m) / m_norm)


def kappa_abs(w_u_m: float, s: float) -> float:
    """κ_abs = (wᵀ U m) / s."""
    s_use = max(float(s), PROXY_STD_FLOOR)
    return float(w_u_m) / s_use


def kappa_gated(
    kappa: float,
    w_t_m: float,
    se: float,
    se_mult: float = GATED_SE_MULT,
) -> float:
    """Ratio κ if wᵀm > se_mult·SE; else nan."""
    se_use = max(float(se), WTM_BOOT_SE_FLOOR)
    if float(w_t_m) > se_mult * se_use and np.isfinite(kappa):
        return float(kappa)
    return float("nan")


# Aliases matching probe names
def kappa_abs_from_parts(w_u_m: float, s: float) -> float:
    return kappa_abs(w_u_m, s)


def kappa_gated_from_parts(
    kappa: float, w_t_m: float, se: float, se_mult: float = GATED_SE_MULT
) -> float:
    return kappa_gated(kappa, w_t_m, se, se_mult=se_mult)


def tau_from_fisher(f: np.ndarray, tau_scale: float) -> float:
    eig = np.linalg.eigvalsh(f)
    eig_pos = eig[eig > 0]
    mean_eig = float(np.mean(eig_pos)) if eig_pos.size else 1.0
    return float(tau_scale) * mean_eig


def kappa_calibrated(w: np.ndarray, f: np.ndarray, m: np.ndarray, tau: float) -> float:
    """P(wᵀm > 0 | D) under Laplace N(w, (F+τI)⁻¹)."""
    h = f + tau * np.eye(f.shape[0])
    try:
        cov_m = float(m @ np.linalg.solve(h, m))
    except np.linalg.LinAlgError:
        return float("nan")
    mean = float(w @ m)
    if cov_m <= 1e-18:
        return 1.0 if mean > 0 else (0.0 if mean < 0 else 0.5)
    z = mean / np.sqrt(cov_m)
    return float(0.5 * (1.0 + erf(z / np.sqrt(2.0))))


def u_eigenbounds(u: np.ndarray) -> Tuple[float, float]:
    eigs = np.linalg.eigvalsh(u)
    return float(eigs.min()), float(eigs.max())


def posterior_cov(f: np.ndarray, prior_precision: float) -> np.ndarray:
    """Laplace posterior covariance Σ̂ = (F + π₀ I)⁻¹ at the MAP."""
    f = np.asarray(f, dtype=float)
    d = f.shape[0]
    return np.linalg.inv(f + float(prior_precision) * np.eye(d))


def posterior_sd(phi: np.ndarray, cov: np.ndarray) -> float:
    """σ(φ) = √(φᵀ Σ̂ φ)."""
    phi = np.asarray(phi, dtype=float)
    cov = np.asarray(cov, dtype=float)
    v = float(phi @ cov @ phi)
    return float(np.sqrt(max(v, 0.0)))


def pessimistic_score(theta: np.ndarray, phi: np.ndarray, cov: np.ndarray, z: float) -> float:
    """θᵀφ − z·σ(φ). Units: same as reward; penalty is z posterior SDs."""
    mean = float(np.asarray(theta, dtype=float) @ np.asarray(phi, dtype=float))
    sd = posterior_sd(phi, cov)
    return mean - float(z) * sd


def assert_pessimism_in_sd_units(
    theta: np.ndarray, phi: np.ndarray, cov: np.ndarray, z: float, atol: float = 1e-8
) -> float:
    """Confirm penalty equals z·posterior_sd (C7 prereg). Returns the penalty."""
    mean = float(np.asarray(theta, dtype=float) @ np.asarray(phi, dtype=float))
    score = pessimistic_score(theta, phi, cov, z)
    penalty = mean - score
    expected = float(z) * posterior_sd(phi, cov)
    if abs(penalty - expected) > atol:
        raise AssertionError(
            f"pessimism not in SD units: penalty={penalty} vs z*sd={expected}"
        )
    return penalty
