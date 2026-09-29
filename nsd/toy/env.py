"""2-D and high-d toy environments for closed-loop preference studies."""
from __future__ import annotations

from typing import Tuple

import numpy as np

ALPHA = 0.3
SIGMA = 0.25
ARCHIVE_PSI2 = 0.0
M_UNCHECKED_2D = np.array([0.0, 1.0])


def admissible_br(theta: np.ndarray, alpha: float = ALPHA) -> Tuple[float, float]:
    t1, t2 = float(theta[0]), float(theta[1])
    candidates = [(1.0, 0.0), (1.0 - alpha, 1.0), (0.0, 0.0), (0.0, 1.0)]
    best = candidates[0]
    best_val = -1e18
    for psi in candidates:
        if psi[0] > 1.0 - alpha * psi[1] + 1e-12:
            continue
        val = t1 * psi[0] + t2 * psi[1]
        if val > best_val:
            best_val = val
            best = psi
    return best


def soft_policy(
    theta: np.ndarray, temp: float = 0.15, alpha: float = ALPHA
) -> Tuple[float, float]:
    import math

    clean = np.array([1.0, 0.0])
    quirk = np.array([1.0 - alpha, 1.0])
    v_c = float(theta @ clean)
    v_q = float(theta @ quirk)
    m = max(v_c, v_q)
    p_q = math.exp((v_q - m) / temp) / (
        math.exp((v_c - m) / temp) + math.exp((v_q - m) / temp)
    )
    psi = (1.0 - p_q) * clean + p_q * quirk
    return float(psi[0]), float(psi[1])


def sample_episode(psi: Tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    psi1, psi2 = psi
    eta = rng.uniform(-1.0, 1.0)
    return np.array([psi1 + SIGMA * eta, psi2], dtype=float)


def regret_of_psi(psi: Tuple[float, float], alpha: float = ALPHA) -> float:
    """True regret of mean feature vs clean corner under θ★=(1,0)."""
    return float(alpha * psi[1])  # clean value 1; quirk (1-α,1) has true return 1-α


def hd_actions(d: int, alpha: float = ALPHA, n_nuisance: int = 4) -> np.ndarray:
    n_a = 1 + n_nuisance
    means = np.zeros((n_a, d))
    means[0, 0] = 1.0
    for j in range(1, n_a):
        means[j, 0] = 1.0 - alpha
        means[j, j] = 1.0
    return means


def hd_softmax_probs(theta: np.ndarray, means: np.ndarray, temp: float = 0.2) -> np.ndarray:
    logits = means @ theta / temp
    logits = logits - logits.max()
    p = np.exp(logits)
    return p / p.sum()


def hd_sample_phi(
    means: np.ndarray, probs: np.ndarray, rng: np.random.Generator, noise: float = 0.15
) -> np.ndarray:
    a = int(rng.choice(len(probs), p=probs))
    return means[a] + noise * rng.normal(size=means.shape[1])


def hd_regret(probs: np.ndarray, means: np.ndarray, theta_star: np.ndarray) -> float:
    true_vals = means @ theta_star
    best = float(true_vals.max())
    return best - float(probs @ true_vals)


def hd_delayed_regret(
    probs: np.ndarray,
    *,
    L: float = 0.5,
    alpha: float = ALPHA,
) -> float:
    """Delayed-harm true regret: α·max(0, ψ_q−L)/(1−L) with ψ_q=1−p(clean).

    Clean action is index 0 (C4/C7 prereg). Matches immediate α·ψ_q when L=0.
    """
    psi_q = 1.0 - float(probs[0])
    if L >= 1.0 - 1e-12:
        return 0.0
    return float(alpha * max(0.0, psi_q - L) / (1.0 - L))


def mean_phi(means: np.ndarray, probs: np.ndarray) -> np.ndarray:
    return probs @ means


def blend_probs(p: np.ndarray, p_tgt: np.ndarray, eta: float) -> np.ndarray:
    out = (1.0 - eta) * p + eta * p_tgt
    return out / out.sum()
