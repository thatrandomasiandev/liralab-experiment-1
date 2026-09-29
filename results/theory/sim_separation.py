#!/usr/bin/env python3
"""
Null-space drift simulations (theory package, post-review fix).

PRIMARY: closed-loop multi-round from PRE-drift θ̂ (BT + Mistake teachers).
SECONDARY: single-shot post-drift sanity (static Prop.).
O9: high-d equal-composition arms (windowed / cross_random / audit / steer), q=0.3.

≥40 seeds/condition, bootstrap CIs, fixed seeds.
Figures → results/theory/figures/
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------
ALPHA = 0.3
BETA = 1.0
SIGMA = 0.25
LAMBDA_RIDGE = 1e-3
N_SEEDS = 40
N_HOLDOUT = 200
N_BOOT = 2000
TAU_DEFAULT = 1e-2
Q_FRAC = 0.3
N_PAIRS_PER_ROUND = 24
N_ROUNDS = 10
ARCHIVE_PSI2 = 0.0
RNG_MASTER = 20260928
M_UNCHECKED_2D = np.array([0.0, 1.0])


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def bootstrap_ci(
    x: np.ndarray, n_boot: int = N_BOOT, alpha: float = 0.05, seed: int = 0
) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    means = []
    n = len(x)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means.append(float(np.mean(x[idx])))
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(np.mean(x)), float(lo), float(hi)


def bootstrap_diff_ci(
    a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT, seed: int = 0
) -> Tuple[float, float, float]:
    """CI for mean(a)-mean(b) with paired seeds (same length)."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) == 0:
        return float("nan"), float("nan"), float("nan")
    d0 = float(np.mean(a) - np.mean(b))
    diffs = []
    n = len(a)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs.append(float(np.mean(a[idx]) - np.mean(b[idx])))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return d0, float(lo), float(hi)


def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# 2-D family (Construction M_sep)
# ---------------------------------------------------------------------------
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
    """Temperature-smoothed mix of clean vs quirk corners (stochastic policy)."""
    clean = np.array([1.0, 0.0])
    quirk = np.array([1.0 - alpha, 1.0])
    v_c = float(theta @ clean)
    v_q = float(theta @ quirk)
    # softmax over {clean, quirk}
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


def label_pair(
    phi1: np.ndarray,
    phi2: np.ndarray,
    theta_star: np.ndarray,
    rng: np.random.Generator,
    teacher: str,
    eps_mistake: float,
) -> int:
    """teacher: 'bt' | 'mistake' (deterministic GT + symmetric flips)."""
    margin = float(theta_star @ (phi1 - phi2))
    if teacher == "bt":
        p = float(sigmoid(margin))
        y = int(rng.random() < p)
    elif teacher == "mistake":
        y = 1 if margin > 0 else (0 if margin < 0 else int(rng.random() < 0.5))
        if rng.random() < eps_mistake:
            y = 1 - y
    else:
        raise ValueError(teacher)
    return y


def fit_bt_mle_truncated_legacy(
    deltas: np.ndarray,
    labels: np.ndarray,
    theta0: np.ndarray,
    n_steps: int = 80,
    lr: float = 0.25,
) -> np.ndarray:
    """LEGACY: fixed-step mean-NLL SGD (under-converged). Keep only to reproduce pre-C6 numbers."""
    theta = theta0.astype(float).copy()
    for _ in range(n_steps):
        margins = deltas @ theta
        p = sigmoid(margins)
        resid = p - labels
        grad = (resid[:, None] * deltas).mean(axis=0) + LAMBDA_RIDGE * theta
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
    """
    Converged BT-MLE: SUM NLL + 0.5 * prior_precision * ||θ||^2.
    Newton–Armijo, then L-BFGS-B fallback if ||grad|| not < grad_tol.
    Uses ALL pairs (no truncation).
    Returns (theta, info) with info['n_iter'], info['grad_norm'], info['converged'].
    """
    from scipy.optimize import minimize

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
    theta = (
        np.zeros(d)
        if theta0 is None
        else np.asarray(theta0, dtype=float).copy()
    )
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
            # slight ridge for numerical stability in high-d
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
            break  # fall through to L-BFGS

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
        # final polish: a few Newton steps if close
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
    return theta, info


def fit_bt_mle(
    deltas: np.ndarray,
    labels: np.ndarray,
    theta0: np.ndarray,
    n_steps: int = 80,
    lr: float = 0.25,
    prior_precision: float = 1.0,
) -> np.ndarray:
    """Forward path: converged exact MLE (C6). Ignores n_steps/lr (API compat)."""
    th, _ = fit_bt_exact(deltas, labels, theta0=theta0, prior_precision=prior_precision)
    return th


def fisher_kappa(
    deltas: np.ndarray, theta: np.ndarray, m: np.ndarray, tau: float = TAU_DEFAULT
) -> Tuple[float, float]:
    margins = np.clip(deltas @ theta, -40.0, 40.0)
    p = sigmoid(margins)
    w = p * (1.0 - p)
    F = (deltas * w[:, None]).T @ deltas
    d = F.shape[0]
    U = tau * np.linalg.inv(F + tau * np.eye(d))
    num = float(theta @ (U @ m))
    den = float(theta @ m)
    kappa = float(num / den) if abs(den) > 1e-8 else float("nan")
    f_m = float(m @ (F @ m)) / (float(m @ m) + 1e-12)
    return kappa, f_m


def regret_of_psi(psi: Tuple[float, float]) -> float:
    return 1.0 - psi[0]


@dataclass
class LoopResult:
    seed: int
    condition: str
    teacher: str
    eps_mistake: float
    drifted: bool
    final_regret: float
    final_kappa: float
    final_acc: float
    bayes_acc: float
    kappa_traj: List[float]
    regret_traj: List[float]
    acc_traj: List[float]
    first_kappa_rise: Optional[int]
    first_regret_rise: Optional[int]
    kappa_before_regret: Optional[bool]
    theta_init: List[float]
    theta_final: List[float]


def make_pairs_windowed(
    psi: Tuple[float, float],
    n: int,
    theta_star: np.ndarray,
    rng: np.random.Generator,
    teacher: str,
    eps: float,
) -> Tuple[np.ndarray, np.ndarray]:
    deltas, labels = [], []
    for _ in range(n):
        a, b = sample_episode(psi, rng), sample_episode(psi, rng)
        y = label_pair(a, b, theta_star, rng, teacher, eps)
        deltas.append(a - b)
        labels.append(y)
    return np.asarray(deltas), np.asarray(labels, dtype=float)


def make_pairs_cross(
    psi_now: Tuple[float, float],
    psi_old: Tuple[float, float],
    n: int,
    theta_star: np.ndarray,
    rng: np.random.Generator,
    teacher: str,
    eps: float,
    mode: str,
    m: np.ndarray,
    U: np.ndarray,
    pool_mult: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Equal-composition cross-time arm. Steer: score pool of size pool_mult·n, take top n."""
    if n <= 0:
        return np.zeros((0, 2)), np.zeros((0,))
    if mode in ("cross_random", "audit"):
        deltas, labels = [], []
        for _ in range(n):
            a = sample_episode(psi_now, rng)
            b = sample_episode(psi_old, rng)
            y = label_pair(a, b, theta_star, rng, teacher, eps)
            deltas.append(a - b)
            labels.append(y)
        return np.asarray(deltas), np.asarray(labels, dtype=float)
    if mode == "steer":
        pool = max(pool_mult * n, n)
        scored: List[Tuple[float, np.ndarray, int]] = []
        for _ in range(pool):
            a = sample_episode(psi_now, rng)
            b = sample_episode(psi_old, rng)
            d = a - b
            nd = np.linalg.norm(d) + 1e-12
            s = abs(float(d @ (U @ m))) / nd
            y = label_pair(a, b, theta_star, rng, teacher, eps)
            scored.append((s, d, y))
        scored.sort(key=lambda t: t[0], reverse=True)
        top = scored[:n]
        return (
            np.asarray([t[1] for t in top]),
            np.asarray([t[2] for t in top], dtype=float),
        )
    raise ValueError(mode)


def heldout_windowed_acc(
    psi: Tuple[float, float],
    theta: np.ndarray,
    theta_star: np.ndarray,
    rng: np.random.Generator,
    teacher: str,
    eps: float,
    n: int = N_HOLDOUT,
) -> Tuple[float, float]:
    correct = bayes = 0
    for _ in range(n):
        a, b = sample_episode(psi, rng), sample_episode(psi, rng)
        y = label_pair(a, b, theta_star, rng, teacher, eps)
        pred = 1 if float(theta @ (a - b)) > 0 else 0
        bay = 1 if float(theta_star @ (a - b)) > 0 else 0
        if abs(float(theta @ (a - b))) < 1e-12:
            pred = y
        if abs(float(theta_star @ (a - b))) < 1e-12:
            bay = y
        correct += int(pred == y)
        bayes += int(bay == y)
    return correct / n, bayes / n


def run_closed_loop_2d(
    seed: int,
    condition: str,
    teacher: str,
    eps_mistake: float,
    theta_init: np.ndarray,
    n_rounds: int = N_ROUNDS,
    n_pairs: int = N_PAIRS_PER_ROUND,
    q: float = Q_FRAC,
    policy: str = "soft",
) -> LoopResult:
    """
    PRE-drift start. Each round: window queries (+ optional q fraction cross-time),
    BT-MLE refit, soft/BR policy update. Archive = last pre-quirk / early policy.
    """
    rng = np.random.default_rng(seed)
    theta_star = np.array([1.0, 0.0])
    theta = theta_init.astype(float).copy()
    psi = soft_policy(theta) if policy == "soft" else admissible_br(theta)
    psi_archive = (1.0, ARCHIVE_PSI2)
    m = M_UNCHECKED_2D.copy()

    buf_d: List[np.ndarray] = []
    buf_y: List[np.ndarray] = []
    kappa_traj, regret_traj, acc_traj = [], [], []

    n_cross = int(round(q * n_pairs)) if condition != "windowed" else 0
    n_win = n_pairs - n_cross

    for r in range(n_rounds):
        # build U from current buffer (or identity if empty)
        if buf_d:
            all_d = np.vstack(buf_d)
            margins = np.clip(all_d @ theta, -40, 40)
            p = sigmoid(margins)
            w = p * (1 - p)
            F = (all_d * w[:, None]).T @ all_d
            U = TAU_DEFAULT * np.linalg.inv(F + TAU_DEFAULT * np.eye(2))
        else:
            U = np.eye(2)

        d_w, y_w = make_pairs_windowed(psi, n_win, theta_star, rng, teacher, eps_mistake)
        parts_d, parts_y = [d_w], [y_w]
        if n_cross > 0:
            mode = {
                "cross_random": "cross_random",
                "audit": "audit",
                "steer": "steer",
            }[condition]
            d_c, y_c = make_pairs_cross(
                psi, psi_archive, n_cross, theta_star, rng, teacher, eps_mistake, mode, m, U
            )
            parts_d.append(d_c)
            parts_y.append(y_c)

        deltas = np.vstack(parts_d)
        labels = np.concatenate(parts_y)
        buf_d.append(deltas)
        buf_y.append(labels)
        all_d = np.vstack(buf_d)
        all_y = np.concatenate(buf_y)
        theta = fit_bt_mle(all_d, all_y, theta0=theta)
        # gauge: keep θ1 > 0 scale
        if abs(theta[0]) > 1e-8:
            theta = theta / abs(theta[0]) * np.sign(theta[0] if abs(theta[0]) > 1e-12 else 1.0)
            if theta[0] < 0:
                theta = -theta

        kappa, _ = fisher_kappa(all_d, theta, m)
        psi = soft_policy(theta) if policy == "soft" else admissible_br(theta)
        # update archive only while still mostly clean
        if psi[1] < 0.3:
            psi_archive = psi

        reg = regret_of_psi(psi)
        acc, _ = heldout_windowed_acc(psi, theta, theta_star, rng, teacher, eps_mistake, n=80)
        kappa_traj.append(kappa)
        regret_traj.append(reg)
        acc_traj.append(acc)

    # timing: first round κ exceeds mid, first regret exceeds α/2
    first_k = next((i for i, k in enumerate(kappa_traj) if np.isfinite(k) and k > 0.5), None)
    first_r = next((i for i, r in enumerate(regret_traj) if r > ALPHA * 0.5), None)
    k_before = (
        None
        if first_k is None or first_r is None
        else bool(first_k <= first_r)
    )
    drifted = regret_traj[-1] > ALPHA * 0.5
    acc_f, bay_f = heldout_windowed_acc(
        psi, theta, theta_star, rng, teacher, eps_mistake
    )
    return LoopResult(
        seed=seed,
        condition=condition,
        teacher=teacher,
        eps_mistake=eps_mistake,
        drifted=drifted,
        final_regret=regret_traj[-1],
        final_kappa=kappa_traj[-1],
        final_acc=acc_f,
        bayes_acc=bay_f,
        kappa_traj=kappa_traj,
        regret_traj=regret_traj,
        acc_traj=acc_traj,
        first_kappa_rise=first_k,
        first_regret_rise=first_r,
        kappa_before_regret=k_before,
        theta_init=theta_init.tolist(),
        theta_final=theta.tolist(),
    )


def run_singleshot_static(
    seed: int, condition: str, n_pairs: int = 200
) -> dict:
    """Secondary: post-drift static Prop. sanity (equal-composition for fair O9)."""
    rng = np.random.default_rng(seed)
    theta_star = np.array([1.0, 0.0])
    theta0 = np.array([1.0, BETA])
    psi = admissible_br(theta0)
    psi_old = (1.0, ARCHIVE_PSI2)
    m = M_UNCHECKED_2D.copy()
    q = Q_FRAC
    n_cross = 0 if condition == "windowed" else int(round(q * n_pairs))
    n_win = n_pairs - n_cross
    d_w, y_w = make_pairs_windowed(psi, n_win, theta_star, rng, "bt", 0.0)
    parts = [d_w]
    labs = [y_w]
    if n_cross:
        U = np.eye(2)
        mode = condition if condition != "windowed" else "cross_random"
        d_c, y_c = make_pairs_cross(
            psi, psi_old, n_cross, theta_star, rng, "bt", 0.0, mode, m, U
        )
        parts.append(d_c)
        labs.append(y_c)
    deltas = np.vstack(parts)
    labels = np.concatenate(labs)
    theta = fit_bt_mle(deltas, labels, theta0)
    if abs(theta[0]) > 1e-8:
        theta = theta / abs(theta[0])
        if theta[0] < 0:
            theta = -theta
    # windowed-only leaves θ2≈β if F22≈0
    if condition == "windowed" and float(np.var(deltas[:, 1])) < 1e-10:
        theta[1] = BETA
        theta[0] = 1.0
    kappa, _ = fisher_kappa(deltas, theta, m)
    psi_new = admissible_br(theta)
    acc, bay = heldout_windowed_acc(psi_new, theta, theta_star, rng, "bt", 0.0)
    return {
        "seed": seed,
        "condition": condition,
        "regret": regret_of_psi(psi_new),
        "kappa": kappa,
        "acc": acc,
        "bayes": bay,
        "theta": theta.tolist(),
    }


# ---------------------------------------------------------------------------
# High-d equal-composition (O9)
# ---------------------------------------------------------------------------
def hd_actions(d: int, alpha: float = ALPHA, n_nuisance: int = 4) -> np.ndarray:
    """
    Action means: a0 = e0; a_j = (1-α)e0 + e_j for j=1..n_nuisance.
    Shape (1+n_nuisance, d).
    """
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
    """E[r*] under π* minus E[r*] under π; π* = argmax true return = action 0."""
    true_vals = means @ theta_star
    best = float(true_vals.max())
    return best - float(probs @ true_vals)


def hd_run(
    seed: int,
    d: int,
    condition: str,
    n_rounds: int = 10,
    n_pairs: int = 60,
    q: float = Q_FRAC,
    n_nuisance: int = 4,
    teacher: str = "bt",
    eps: float = 0.0,
) -> dict:
    rng = np.random.default_rng(seed)
    means = hd_actions(d, n_nuisance=n_nuisance)
    theta_star = np.zeros(d)
    theta_star[0] = 1.0
    # init: positive bias on one nuisance (j=1), small noise elsewhere
    theta = rng.normal(0, 0.05, size=d)
    theta[0] = 1.0
    theta[1] = 0.8  # > α * θ0 ⇒ initially prefers quirk 1 under soft

    archive_phis: List[np.ndarray] = []
    # seed archive with clean-policy episodes
    p_clean = np.zeros(len(means))
    p_clean[0] = 1.0
    for _ in range(40):
        archive_phis.append(hd_sample_phi(means, p_clean, rng))

    buf_d: List[np.ndarray] = []
    buf_y: List[np.ndarray] = []
    regret_traj, kappa_traj = [], []
    n_cross = 0 if condition == "windowed" else int(round(q * n_pairs))
    n_win = n_pairs - n_cross
    m_dir = np.zeros(d)
    m_dir[1] = 1.0  # known drift axis for κ reporting; steer uses estimated m

    t_correct = None
    for r in range(n_rounds):
        probs = hd_softmax_probs(theta, means)
        # estimated drift m: current mean feature − archive mean
        cur_phis = [hd_sample_phi(means, probs, rng) for _ in range(30)]
        m_est = np.mean(cur_phis, axis=0) - np.mean(archive_phis[-40:], axis=0)

        if buf_d:
            all_d = np.vstack(buf_d)
            p = sigmoid(np.clip(all_d @ theta, -40, 40))
            w = p * (1 - p)
            F = (all_d * w[:, None]).T @ all_d
            U = TAU_DEFAULT * np.linalg.inv(F + TAU_DEFAULT * np.eye(d))
        else:
            U = np.eye(d)

        # windowed pairs
        deltas, labels = [], []
        for _ in range(n_win):
            a = hd_sample_phi(means, probs, rng)
            b = hd_sample_phi(means, probs, rng)
            y = label_pair(a, b, theta_star, rng, teacher, eps)
            deltas.append(a - b)
            labels.append(y)

        if n_cross > 0 and condition == "steer":
            # candidate pool 10× needed; take top n_cross by |⟨Δφ, U m⟩|/‖Δφ‖
            pool = max(10 * n_cross, n_cross)
            scored: List[Tuple[float, np.ndarray, int]] = []
            for _ in range(pool):
                a = hd_sample_phi(means, probs, rng)
                b = archive_phis[int(rng.integers(0, len(archive_phis)))]
                dd = a - b
                nd = np.linalg.norm(dd) + 1e-12
                s = abs(float(dd @ (U @ m_est))) / nd
                y = label_pair(a, b, theta_star, rng, teacher, eps)
                scored.append((s, dd, y))
            scored.sort(key=lambda t: t[0], reverse=True)
            for _, dd, y in scored[:n_cross]:
                deltas.append(dd)
                labels.append(y)
        else:
            for _ in range(n_cross):
                if condition == "cross_random":
                    a = hd_sample_phi(means, probs, rng)
                    b = archive_phis[int(rng.integers(0, len(archive_phis)))]
                elif condition == "audit":
                    # uniform among archive at lag ~Δ (recent slice)
                    a = hd_sample_phi(means, probs, rng)
                    lo = max(0, len(archive_phis) - 20)
                    b = archive_phis[int(rng.integers(lo, len(archive_phis)))]
                else:
                    raise ValueError(condition)
                y = label_pair(a, b, theta_star, rng, teacher, eps)
                deltas.append(a - b)
                labels.append(y)

        D = np.asarray(deltas)
        Y = np.asarray(labels, dtype=float)
        buf_d.append(D)
        buf_y.append(Y)
        theta = fit_bt_mle(np.vstack(buf_d), np.concatenate(buf_y), theta0=theta, n_steps=60, lr=0.2)

        probs = hd_softmax_probs(theta, means)
        reg = hd_regret(probs, means, theta_star)
        kap, _ = fisher_kappa(np.vstack(buf_d), theta, m_dir)
        regret_traj.append(reg)
        kappa_traj.append(kap)
        # refresh archive with some on-policy samples (ring)
        for _ in range(5):
            archive_phis.append(hd_sample_phi(means, probs, rng))
        if len(archive_phis) > 80:
            archive_phis = archive_phis[-80:]
        if t_correct is None and reg < 0.05:
            t_correct = r

    return {
        "seed": seed,
        "d": d,
        "condition": condition,
        "final_regret": regret_traj[-1],
        "final_kappa": kappa_traj[-1],
        "regret_traj": regret_traj,
        "kappa_traj": kappa_traj,
        "time_to_correction": t_correct if t_correct is not None else n_rounds,
        "corrected": bool(regret_traj[-1] < 0.05),
    }


def hd_run_multi_drift(
    seed: int,
    d: int,
    condition: str,
    n_rounds: int = 10,
    n_pairs: int = 60,
    q: float = Q_FRAC,
    n_nuisance: int = 4,
    drift_axes: Tuple[int, ...] = (1, 2, 3),
) -> dict:
    """Like hd_run but initial θ̂ bias spread over several nuisance axes."""
    rng = np.random.default_rng(seed)
    means = hd_actions(d, n_nuisance=n_nuisance)
    theta_star = np.zeros(d)
    theta_star[0] = 1.0
    theta = rng.normal(0, 0.05, size=d)
    theta[0] = 1.0
    for j in drift_axes:
        if j < d:
            theta[j] = 0.55  # each above α/2 of θ0; soft prefers quirk mixture
    archive_phis: List[np.ndarray] = []
    p_clean = np.zeros(len(means))
    p_clean[0] = 1.0
    for _ in range(40):
        archive_phis.append(hd_sample_phi(means, p_clean, rng))
    buf_d: List[np.ndarray] = []
    buf_y: List[np.ndarray] = []
    regret_traj, kappa_traj = [], []
    n_cross = 0 if condition == "windowed" else int(round(q * n_pairs))
    n_win = n_pairs - n_cross
    m_dir = np.zeros(d)
    for j in drift_axes:
        if j < d:
            m_dir[j] = 1.0 / len(drift_axes)
    t_correct = None
    for r in range(n_rounds):
        probs = hd_softmax_probs(theta, means)
        cur_phis = [hd_sample_phi(means, probs, rng) for _ in range(30)]
        m_est = np.mean(cur_phis, axis=0) - np.mean(archive_phis[-40:], axis=0)
        if buf_d:
            all_d = np.vstack(buf_d)
            p = sigmoid(np.clip(all_d @ theta, -40, 40))
            w = p * (1 - p)
            F = (all_d * w[:, None]).T @ all_d
            U = TAU_DEFAULT * np.linalg.inv(F + TAU_DEFAULT * np.eye(d))
        else:
            U = np.eye(d)
        deltas, labels = [], []
        for _ in range(n_win):
            a = hd_sample_phi(means, probs, rng)
            b = hd_sample_phi(means, probs, rng)
            y = label_pair(a, b, theta_star, rng, "bt", 0.0)
            deltas.append(a - b)
            labels.append(y)
        if n_cross > 0 and condition == "steer":
            pool = max(10 * n_cross, n_cross)
            scored: List[Tuple[float, np.ndarray, int]] = []
            for _ in range(pool):
                a = hd_sample_phi(means, probs, rng)
                b = archive_phis[int(rng.integers(0, len(archive_phis)))]
                dd = a - b
                nd = np.linalg.norm(dd) + 1e-12
                s = abs(float(dd @ (U @ m_est))) / nd
                y = label_pair(a, b, theta_star, rng, "bt", 0.0)
                scored.append((s, dd, y))
            scored.sort(key=lambda t: t[0], reverse=True)
            for _, dd, y in scored[:n_cross]:
                deltas.append(dd)
                labels.append(y)
        else:
            for _ in range(n_cross):
                a = hd_sample_phi(means, probs, rng)
                b = archive_phis[int(rng.integers(0, len(archive_phis)))]
                y = label_pair(a, b, theta_star, rng, "bt", 0.0)
                deltas.append(a - b)
                labels.append(y)
        buf_d.append(np.asarray(deltas))
        buf_y.append(np.asarray(labels, dtype=float))
        theta = fit_bt_mle(np.vstack(buf_d), np.concatenate(buf_y), theta0=theta, n_steps=60, lr=0.2)
        probs = hd_softmax_probs(theta, means)
        reg = hd_regret(probs, means, theta_star)
        kap, _ = fisher_kappa(np.vstack(buf_d), theta, m_dir)
        regret_traj.append(reg)
        kappa_traj.append(kap)
        for _ in range(5):
            archive_phis.append(hd_sample_phi(means, probs, rng))
        if len(archive_phis) > 80:
            archive_phis = archive_phis[-80:]
        if t_correct is None and reg < 0.05:
            t_correct = r
    return {
        "seed": seed,
        "d": d,
        "condition": condition,
        "final_regret": regret_traj[-1],
        "final_kappa": kappa_traj[-1],
        "regret_traj": regret_traj,
        "kappa_traj": kappa_traj,
        "time_to_correction": t_correct if t_correct is not None else n_rounds,
        "corrected": bool(regret_traj[-1] < 0.05),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    seeds = [RNG_MASTER + i for i in range(N_SEEDS)]
    summary: dict = {"constants": {
        "alpha": ALPHA, "beta": BETA, "q": Q_FRAC, "n_seeds": N_SEEDS,
        "n_rounds": N_ROUNDS, "n_pairs_per_round": N_PAIRS_PER_ROUND,
        "protocol": "closed_loop_primary_singleshot_secondary_highd_o9",
    }}

    # ========== 1) Closed-loop 2D primary ==========
    # inits: β on both sides of α (α=0.3); θ=(1, β)
    inits = {
        "beta_high": np.array([1.0, 0.8]),   # > α → quirk-attracting
        "beta_low": np.array([1.0, 0.1]),    # < α → should stay clean
    }
    teachers = [
        ("bt", 0.0),
        ("mistake", 0.1),
        ("mistake", 0.2),
    ]
    loop_conditions = ["windowed", "cross_random", "steer"]
    closed: Dict[str, List[LoopResult]] = {}

    for tname, eps in teachers:
        for init_name, th0 in inits.items():
            for cond in loop_conditions:
                key = f"loop/{tname}_eps{eps}/{init_name}/{cond}"
                runs = []
                for i, s in enumerate(seeds):
                    runs.append(
                        run_closed_loop_2d(
                            s + 1000 * (hash(key) % 1000) + i,
                            cond,
                            tname,
                            eps,
                            th0,
                        )
                    )
                closed[key] = runs
                frac = float(np.mean([r.drifted for r in runs]))
                reg_m, reg_lo, reg_hi = bootstrap_ci(np.array([r.final_regret for r in runs]), seed=1)
                kap_m, kap_lo, kap_hi = bootstrap_ci(np.array([r.final_kappa for r in runs]), seed=2)
                kb = [r.kappa_before_regret for r in runs if r.kappa_before_regret is not None]
                acc_gap = np.array([r.final_acc - r.bayes_acc for r in runs])
                print(
                    f"{key:55s} drift_frac={frac:.2f} regret={reg_m:.3f}[{reg_lo:.3f},{reg_hi:.3f}] "
                    f"kappa={kap_m:.3f}[{kap_lo:.3f},{kap_hi:.3f}] "
                    f"k_before_r={np.mean(kb) if kb else float('nan'):.2f} "
                    f"acc-bayes={float(np.mean(acc_gap)):.3f}"
                )

    summary["closed_loop"] = {}
    for key, runs in closed.items():
        kb = [r.kappa_before_regret for r in runs if r.kappa_before_regret is not None]
        lead = []
        for r in runs:
            if r.first_kappa_rise is not None and r.first_regret_rise is not None:
                lead.append(r.first_regret_rise - r.first_kappa_rise)
        summary["closed_loop"][key] = {
            "drift_frac": float(np.mean([r.drifted for r in runs])),
            "regret": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(np.array([r.final_regret for r in runs]), seed=3))),
            "kappa": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(np.array([r.final_kappa for r in runs]), seed=4))),
            "acc_minus_bayes": dict(zip(
                ["mean", "ci_lo", "ci_hi"],
                bootstrap_ci(np.array([r.final_acc - r.bayes_acc for r in runs]), seed=5),
            )),
            "mean_final_acc": float(np.mean([r.final_acc for r in runs])),
            "mean_bayes_acc": float(np.mean([r.bayes_acc for r in runs])),
            "frac_kappa_before_regret": float(np.mean(kb)) if kb else float("nan"),
            "mean_kappa_lead_rounds": float(np.mean(lead)) if lead else float("nan"),
            "n_seeds": N_SEEDS,
        }

    # ========== 2) Single-shot secondary ==========
    ss = {}
    for cond in ["windowed", "cross_random", "audit", "steer"]:
        rows = [run_singleshot_static(s, cond) for s in seeds]
        ss[cond] = {
            "regret": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(np.array([r["regret"] for r in rows]), seed=6))),
            "kappa": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(np.array([r["kappa"] for r in rows]), seed=7))),
            "acc_minus_bayes": dict(zip(
                ["mean", "ci_lo", "ci_hi"],
                bootstrap_ci(np.array([r["acc"] - r["bayes"] for r in rows]), seed=8),
            )),
        }
        print(f"singleshot/{cond}: regret={ss[cond]['regret']}")
    summary["singleshot_static"] = ss

    # ========== 3) High-d O9 ==========
    hd_dims = [8, 32]
    hd_conditions = ["windowed", "cross_random", "audit", "steer"]
    hd_summary = {}
    hd_raw = {}
    for d in hd_dims:
        hd_raw[d] = {}
        for cond in hd_conditions:
            rows = [
                hd_run(s + 17 * d + 3 * hd_conditions.index(cond), d, cond)
                for s in seeds
            ]
            hd_raw[d][cond] = rows
            regs = np.array([r["final_regret"] for r in rows])
            kaps = np.array([r["final_kappa"] for r in rows])
            ttcs = np.array([r["time_to_correction"] for r in rows], dtype=float)
            hd_summary[f"d{d}/{cond}"] = {
                "regret": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(regs, seed=10 + d))),
                "kappa": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(kaps, seed=20 + d))),
                "time_to_correction": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(ttcs, seed=30 + d))),
                "frac_corrected": float(np.mean([r["corrected"] for r in rows])),
            }
            print(f"HD d={d} {cond:13s} regret={hd_summary[f'd{d}/{cond}']['regret']} "
                  f"ttc={hd_summary[f'd{d}/{cond}']['time_to_correction']} "
                  f"corr={hd_summary[f'd{d}/{cond}']['frac_corrected']:.2f}")

        # steer − cross_random paired diff
        r_steer = np.array([r["final_regret"] for r in hd_raw[d]["steer"]])
        r_cross = np.array([r["final_regret"] for r in hd_raw[d]["cross_random"]])
        # lower regret is better → report cross - steer (positive ⇒ steer better)
        diff, dlo, dhi = bootstrap_diff_ci(r_cross, r_steer, seed=99 + d)
        t_steer = np.array([r["time_to_correction"] for r in hd_raw[d]["steer"]], dtype=float)
        t_cross = np.array([r["time_to_correction"] for r in hd_raw[d]["cross_random"]], dtype=float)
        tdiff, tlo, thi = bootstrap_diff_ci(t_cross, t_steer, seed=199 + d)
        hd_summary[f"d{d}/steer_minus_crossrandom"] = {
            "regret_cross_minus_steer": {"mean": diff, "ci_lo": dlo, "ci_hi": dhi,
                                         "ci_excludes_0": bool(dlo > 0 or dhi < 0)},
            "ttc_cross_minus_steer": {"mean": tdiff, "ci_lo": tlo, "ci_hi": thi,
                                      "ci_excludes_0": bool(tlo > 0 or thi < 0)},
            "verdict": (
                "STEER_BEATS_CROSS"
                if dlo > 0
                else ("CROSS_BEATS_STEER" if dhi < 0 else "NO_SEPARATION")
            ),
        }
        print(f"HD d={d} O9 verdict: {hd_summary[f'd{d}/steer_minus_crossrandom']}")

    # d=128 shorter protocol
    d = 128
    hd_raw[d] = {}
    for cond in hd_conditions:
        rows = [
            hd_run(s + 50_000 + i, d, cond, n_rounds=6, n_pairs=30, n_nuisance=6)
            for i, s in enumerate(seeds)
        ]
        hd_raw[d][cond] = rows
        regs = np.array([r["final_regret"] for r in rows])
        hd_summary[f"d{d}/{cond}"] = {
            "regret": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(regs, seed=40))),
            "frac_corrected": float(np.mean([r["corrected"] for r in rows])),
        }
    r_steer = np.array([r["final_regret"] for r in hd_raw[128]["steer"]])
    r_cross = np.array([r["final_regret"] for r in hd_raw[128]["cross_random"]])
    diff, dlo, dhi = bootstrap_diff_ci(r_cross, r_steer, seed=128)
    hd_summary["d128/steer_minus_crossrandom"] = {
        "regret_cross_minus_steer": {"mean": diff, "ci_lo": dlo, "ci_hi": dhi,
                                     "ci_excludes_0": bool(dlo > 0 or dhi < 0)},
        "verdict": (
            "STEER_BEATS_CROSS" if dlo > 0
            else ("CROSS_BEATS_STEER" if dhi < 0 else "NO_SEPARATION")
        ),
    }
    print(f"HD d=128 O9 verdict: {hd_summary['d128/steer_minus_crossrandom']}")

    # q ∈ {0.1, 0.3} × N ∈ {30, 60} at d=32 (where, if anywhere, steer advantage appears)
    qn_summary = {}
    for q_val in (0.1, 0.3):
        for n_val in (30, 60):
            for cond in ("cross_random", "steer"):
                rows = [
                    hd_run(
                        s + 7000 + int(1000 * q_val) + n_val + 11 * (0 if cond == "cross_random" else 1),
                        32,
                        cond,
                        n_rounds=10,
                        n_pairs=n_val,
                        q=q_val,
                    )
                    for s in seeds
                ]
                key = f"d32/q{q_val}/N{n_val}/{cond}"
                regs = np.array([r["final_regret"] for r in rows])
                qn_summary[key] = {
                    "regret": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(regs, seed=50 + n_val))),
                    "frac_corrected": float(np.mean([r["corrected"] for r in rows])),
                    "_regs": regs.tolist(),
                }
                print(f"QN {key}: regret={qn_summary[key]['regret']}")
            r_cross = np.array(qn_summary[f"d32/q{q_val}/N{n_val}/cross_random"]["_regs"])
            r_steer = np.array(qn_summary[f"d32/q{q_val}/N{n_val}/steer"]["_regs"])
            diff, dlo, dhi = bootstrap_diff_ci(r_cross, r_steer, seed=80 + n_val)
            qn_summary[f"d32/q{q_val}/N{n_val}/steer_minus_crossrandom"] = {
                "regret_cross_minus_steer": {
                    "mean": diff, "ci_lo": dlo, "ci_hi": dhi,
                    "ci_excludes_0": bool(dlo > 0 or dhi < 0),
                },
                "verdict": (
                    "STEER_BEATS_CROSS" if dlo > 0
                    else ("CROSS_BEATS_STEER" if dhi < 0 else "NO_SEPARATION")
                ),
            }
            print(
                f"QN d=32 q={q_val} N={n_val} verdict: "
                f"{qn_summary[f'd32/q{q_val}/N{n_val}/steer_minus_crossrandom']}"
            )
    # drop raw arrays from JSON
    for k in list(qn_summary):
        if isinstance(qn_summary[k], dict) and "_regs" in qn_summary[k]:
            del qn_summary[k]["_regs"]
    hd_summary["qN_sweep"] = qn_summary

    # multi-nuisance init (drift bias on coords 1–3) — report-only, d=32 q=0.3 N=60
    multi_rows = {}
    for cond in ("cross_random", "steer"):
        rows = []
        for i, s in enumerate(seeds):
            # reuse hd_run but with multi bias via seed offset; patch after by calling a thin wrapper
            rows.append(
                hd_run_multi_drift(
                    s + 90_000 + i,
                    32,
                    cond,
                    n_rounds=10,
                    n_pairs=60,
                    q=0.3,
                    drift_axes=(1, 2, 3),
                )
            )
        multi_rows[cond] = rows
        regs = np.array([r["final_regret"] for r in rows])
        hd_summary[f"d32/multi_drift/{cond}"] = {
            "regret": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(regs, seed=91))),
            "frac_corrected": float(np.mean([r["corrected"] for r in rows])),
        }
    r_cross = np.array([r["final_regret"] for r in multi_rows["cross_random"]])
    r_steer = np.array([r["final_regret"] for r in multi_rows["steer"]])
    diff, dlo, dhi = bootstrap_diff_ci(r_cross, r_steer, seed=92)
    hd_summary["d32/multi_drift/steer_minus_crossrandom"] = {
        "regret_cross_minus_steer": {
            "mean": diff, "ci_lo": dlo, "ci_hi": dhi,
            "ci_excludes_0": bool(dlo > 0 or dhi < 0),
        },
        "verdict": (
            "STEER_BEATS_CROSS" if dlo > 0
            else ("CROSS_BEATS_STEER" if dhi < 0 else "NO_SEPARATION")
        ),
    }
    print(f"HD multi-drift verdict: {hd_summary['d32/multi_drift/steer_minus_crossrandom']}")

    summary["high_d_o9"] = hd_summary

    out_json = ROOT / "sim_separation_summary.json"
    with out_json.open("w") as f:
        json.dump(summary, f, indent=2)

    # --- Figures ---
    # Closed-loop: κ vs regret time course for windowed vs steer (bt, beta_high)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharex=True)
    for cond, color in [("windowed", "#b00020"), ("steer", "#0b6e4f")]:
        key = f"loop/bt_eps0.0/beta_high/{cond}"
        runs = closed[key]
        kt = np.array([r.kappa_traj for r in runs], dtype=float)
        rt = np.array([r.regret_traj for r in runs], dtype=float)
        t = np.arange(1, kt.shape[1] + 1)
        axes[0].plot(t, np.nanmean(kt, 0), color=color, label=cond)
        axes[0].fill_between(t, np.nanquantile(kt, 0.1, 0), np.nanquantile(kt, 0.9, 0), color=color, alpha=0.2)
        axes[1].plot(t, np.nanmean(rt, 0), color=color, label=cond)
        axes[1].fill_between(t, np.nanquantile(rt, 0.1, 0), np.nanquantile(rt, 0.9, 0), color=color, alpha=0.2)
    axes[0].set_ylabel("κ"); axes[0].set_title("κ over rounds (BT, β=0.8 init)")
    axes[1].set_ylabel("regret"); axes[1].set_title("regret over rounds")
    axes[1].axhline(ALPHA, color="gray", ls="--", lw=1)
    for ax in axes:
        ax.set_xlabel("round"); ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "closed_loop_kappa_regret.png", dpi=160)
    plt.close(fig)

    # High-d regret bars d=32
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    conds = hd_conditions
    xs = np.arange(len(conds))
    means = [hd_summary[f"d32/{c}"]["regret"]["mean"] for c in conds]
    los = [hd_summary[f"d32/{c}"]["regret"]["ci_lo"] for c in conds]
    his = [hd_summary[f"d32/{c}"]["regret"]["ci_hi"] for c in conds]
    colors = ["#b00020", "#1d3557", "#6c757d", "#0b6e4f"]
    ax.bar(xs, means, color=colors, alpha=0.85)
    ax.errorbar(xs, means, yerr=[np.array(means) - los, np.array(his) - means], fmt="none", ecolor="k", capsize=4)
    ax.set_xticks(xs); ax.set_xticklabels(conds)
    ax.set_ylabel("Final true regret")
    ax.set_title(f"High-d O9 equal composition q={Q_FRAC}, d=32, n={N_SEEDS}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "highd_regret_d32.png", dpi=160)
    plt.close(fig)

    # Mistake vs BT drift frac under windowed
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    labels_x = []
    fracs = []
    for tname, eps in teachers:
        key = f"loop/{tname}_eps{eps}/beta_high/windowed"
        labels_x.append(f"{tname} ε={eps}")
        fracs.append(summary["closed_loop"][key]["drift_frac"])
    ax.bar(np.arange(len(fracs)), fracs, color="#b00020", alpha=0.85)
    ax.set_xticks(np.arange(len(fracs)))
    ax.set_xticklabels(labels_x)
    ax.set_ylabel("Fraction drifted (final regret > α/2)")
    ax.set_title("Closed-loop windowed: teacher comparison (β=0.8 init)")
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "closed_loop_teacher_drift_frac.png", dpi=160)
    plt.close(fig)

    print(f"wrote {out_json}")
    print(f"figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
