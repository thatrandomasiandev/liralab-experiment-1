"""2-D and high-d toy environments for closed-loop preference studies."""
from __future__ import annotations

from typing import Tuple

import numpy as np

ALPHA = 0.3
SIGMA = 0.25
ARCHIVE_PSI2 = 0.0
M_UNCHECKED_2D = np.array([0.0, 1.0])
HD_SOFTMAX_TEMP = 0.2
THETA_NORM_EPS = 1e-12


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


def unit_direction(theta: np.ndarray, eps: float = THETA_NORM_EPS) -> np.ndarray:
    """θ / ‖θ‖₂; if near-zero, return e₀ (clean basis) as a stable fallback."""
    theta = np.asarray(theta, dtype=float)
    n = float(np.linalg.norm(theta))
    if n < eps:
        out = np.zeros_like(theta)
        out[0] = 1.0
        return out
    return theta / n


def hd_softmax_probs_legacy_scale_dependent(
    theta: np.ndarray, means: np.ndarray, temp: float = HD_SOFTMAX_TEMP
) -> np.ndarray:
    """LEGACY C4–C7: softmax((means@θ)/temp). Sharpness depends on ‖θ‖ (confounded)."""
    logits = means @ np.asarray(theta, dtype=float) / temp
    logits = logits - logits.max()
    p = np.exp(logits)
    return p / p.sum()


def hd_softmax_probs(
    theta: np.ndarray, means: np.ndarray, temp: float = HD_SOFTMAX_TEMP
) -> np.ndarray:
    """Scale-invariant HD policy (C8): softmax((means @ θ̂_dir) / temp)."""
    return hd_softmax_probs_legacy_scale_dependent(unit_direction(theta), means, temp=temp)


def hd_regret_legacy_vs_best_action(
    probs: np.ndarray, means: np.ndarray, theta_star: np.ndarray
) -> float:
    """LEGACY C4–C7: best_action_value − E_π[V★]. π★ under θ★ has nonzero regret at temp>0."""
    true_vals = means @ np.asarray(theta_star, dtype=float)
    best = float(true_vals.max())
    return best - float(probs @ true_vals)


def hd_regret(
    probs: np.ndarray,
    means: np.ndarray,
    theta_star: np.ndarray,
    *,
    temp: float = HD_SOFTMAX_TEMP,
) -> float:
    """Primary C8 regret: V★ᵀ(π★ − π) with π★ = scale-invariant softmax(θ★).

    By construction regret(π★)=0. Independent of ‖θ̂‖ when π comes from hd_softmax_probs.
    """
    means = np.asarray(means, dtype=float)
    v_star = means @ np.asarray(theta_star, dtype=float)
    pi_star = hd_softmax_probs(theta_star, means, temp=temp)
    return float(pi_star @ v_star - np.asarray(probs, dtype=float) @ v_star)


def hd_regret_greedy(
    theta: np.ndarray, means: np.ndarray, theta_star: np.ndarray
) -> float:
    """Secondary: argmax policy under θ̂_dir vs argmax under θ★ (value gap)."""
    means = np.asarray(means, dtype=float)
    v_star = means @ np.asarray(theta_star, dtype=float)
    a_star = int(np.argmax(v_star))
    scores = means @ unit_direction(theta)
    a_hat = int(np.argmax(scores))
    return float(v_star[a_star] - v_star[a_hat])


def hd_sample_phi(
    means: np.ndarray, probs: np.ndarray, rng: np.random.Generator, noise: float = 0.15
) -> np.ndarray:
    a = int(rng.choice(len(probs), p=probs))
    return means[a] + noise * rng.normal(size=means.shape[1])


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


# --- C9: scale of the threshold, greedy label, concentration ----------------

FIRE_FRACTION = 0.5  # r̃ > 0.5; replaces absolute 0.15 as the regret-drift rule
LEGACY_ABS_REGRET_FIRE = 0.5 * ALPHA  # 0.15; C4–C8 only
_RMAX_CACHE: dict = {}


def greedy_is_nuisance(theta: np.ndarray, alpha: float = ALPHA, n_nuisance: int = 4) -> bool:
    """Primary drift label: some quirk action beats clean (θ_j > α θ_0).

    Temperature-free. Ties do not fire.
    """
    theta = np.asarray(theta, dtype=float)
    t0 = float(theta[0])
    for j in range(1, n_nuisance + 1):
        if j >= theta.shape[0]:
            break
        if float(theta[j]) > alpha * t0:
            return True
    return False


def simplex_regret_bound(
    means: np.ndarray, theta_star: np.ndarray, temp: float = HD_SOFTMAX_TEMP
) -> float:
    """V★ᵀπ★ − min_a V★(a). Upper bound on C8 regret for any policy."""
    means = np.asarray(means, dtype=float)
    v = means @ np.asarray(theta_star, dtype=float)
    pi = hd_softmax_probs(theta_star, means, temp=temp)
    return float(pi @ v - v.min())


def r_max(
    means: np.ndarray,
    theta_star: np.ndarray,
    temp: float = HD_SOFTMAX_TEMP,
    n_nuisance: int = 4,
) -> float:
    """Max C8 regret over unit directions at this temperature.

    Search is on the action subspace (coords 0..n_nuisance). Out-of-span mass
    only shrinks logits, so it cannot exceed this value; a small out-of-span
    sample is checked and must not beat the subspace max.
    """
    means = np.asarray(means, dtype=float)
    theta_star = np.asarray(theta_star, dtype=float)
    d = means.shape[1]
    key = (d, int(n_nuisance), round(float(temp), 6))
    if key in _RMAX_CACHE:
        return _RMAX_CACHE[key]

    def reg_of(u: np.ndarray) -> float:
        return hd_regret(hd_softmax_probs(u, means, temp=temp), means, theta_star, temp=temp)

    best = 0.0
    angs = np.linspace(0.0, 2.0 * np.pi, 361, endpoint=False)
    for j in range(n_nuisance + 1):
        for sign in (1.0, -1.0):
            u = np.zeros(d)
            u[j] = sign
            best = max(best, reg_of(u))
    for j in range(1, n_nuisance + 1):
        for a in angs:
            u = np.zeros(d)
            u[0] = np.cos(a)
            u[j] = np.sin(a)
            best = max(best, reg_of(u))
    rng = np.random.default_rng(0)
    sub = n_nuisance + 1
    for _ in range(128):
        u = np.zeros(d)
        u[:sub] = rng.normal(size=sub)
        best = max(best, reg_of(unit_direction(u)))
    # out-of-span check
    for _ in range(32):
        u = unit_direction(rng.normal(size=d))
        r = reg_of(u)
        if r > best + 1e-6:
            best = r
    _RMAX_CACHE[key] = float(best)
    return float(best)


def normalized_regret(regret: float, rmax: float) -> float:
    if rmax <= 1e-18:
        return float("nan")
    return float(regret) / float(rmax)


def regret_label_fires(regret: float, rmax: float, fraction: float = FIRE_FRACTION) -> bool:
    rtilde = normalized_regret(regret, rmax)
    return bool(np.isfinite(rtilde) and rtilde > fraction)


def policy_entropy(probs: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=float), 1e-300, 1.0)
    return float(-(p * np.log(p)).sum())


def temp_for_entropy_fraction(
    theta: np.ndarray,
    means: np.ndarray,
    frac: float,
    *,
    lo: float = 1e-4,
    hi: float = 50.0,
    n_iter: int = 50,
) -> float:
    """Bisect temperature so H(softmax(means @ θ_dir / T)) = frac · log(n_actions)."""
    h_tgt = float(frac) * float(np.log(len(means)))
    a, b = float(lo), float(hi)
    for _ in range(n_iter):
        mid = 0.5 * (a + b)
        h = policy_entropy(hd_softmax_probs(theta, means, temp=mid))
        if h > h_tgt:
            b = mid
        else:
            a = mid
    return 0.5 * (a + b)


def softmax_from_scores(scores: np.ndarray, temp: float) -> np.ndarray:
    z = np.asarray(scores, dtype=float) / float(temp)
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def temp_for_score_entropy(
    scores: np.ndarray,
    frac: float,
    *,
    lo: float = 1e-4,
    hi: float = 50.0,
    n_iter: int = 50,
) -> float:
    """Bisect T so entropy of softmax(scores/T) equals frac·log(n)."""
    scores = np.asarray(scores, dtype=float)
    h_tgt = float(frac) * float(np.log(len(scores)))
    a, b = float(lo), float(hi)
    for _ in range(n_iter):
        mid = 0.5 * (a + b)
        h = policy_entropy(softmax_from_scores(scores, mid))
        if h > h_tgt:
            b = mid
        else:
            a = mid
    return 0.5 * (a + b)
