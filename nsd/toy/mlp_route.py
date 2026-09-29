"""MLP + Mistake route (C4 Q7 / C5 Q11) under an entropy-target policy.

Math lives here. 2-d soft policy; concentration via temperature bisection.
Primary drift label: θ_quirk > α θ_clean. Secondary: regret / R_max(temp) > 0.5.
"""
from __future__ import annotations

from typing import List

import numpy as np

from nsd.bt import fit_bt_exact
from nsd.toy.env import ALPHA, FIRE_FRACTION, policy_entropy, soft_policy


def _entropy_temp(theta: np.ndarray, frac: float) -> float:
    h_tgt = float(frac) * np.log(2.0)
    a, b = 1e-4, 20.0
    for _ in range(40):
        mid = 0.5 * (a + b)
        psi = soft_policy(theta, temp=mid)
        pq = float(psi[1])
        h = policy_entropy(np.array([1.0 - pq, pq]))
        if h > h_tgt:
            b = mid
        else:
            a = mid
    return 0.5 * (a + b)


def _rmax_2d(temp: float) -> float:
    """Max α·p_quirk over directions at this temperature."""
    best = 0.0
    for ang in np.linspace(0, 2 * np.pi, 181, endpoint=False):
        th = np.array([np.cos(ang), np.sin(ang)])
        psi = soft_policy(th, temp=temp)
        best = max(best, float(ALPHA * psi[1]))
    return best


def greedy_2d(theta: np.ndarray) -> bool:
    return float(theta[1]) > ALPHA * float(theta[0])


def _mlp(x, W1, b1, W2):
    return np.tanh(x @ W1 + b1) @ W2


def _angle(drift: np.ndarray, Jt: np.ndarray) -> float:
    if Jt.size == 0:
        return float("nan")
    Qm, _ = np.linalg.qr(Jt)
    proj = Qm @ (Qm.T @ drift)
    cos = abs(float(drift @ proj)) / (np.linalg.norm(drift) * np.linalg.norm(proj) + 1e-12)
    cos = min(1.0, max(0.0, cos))
    return float(np.arccos(cos))


def run_mlp_mistake(
    seed: int,
    *,
    entropy_frac: float = 0.3,
    eps: float = 0.2,
    n_rounds: int = 15,
    n_pairs: int = 24,
    use_mlp: bool = True,
) -> dict:
    rng = np.random.default_rng(seed)
    theta_star = np.array([1.0, 0.0])
    W1 = rng.normal(0, 0.3, size=(2, 8))
    b1 = np.zeros(8)
    W2 = rng.normal(0, 0.3, size=(8, 4))
    w = rng.normal(0, 0.1, size=4)
    w[0] = 1.0
    theta_pol = np.array([1.0, 0.2])  # clean-leaning start (not forced quirk)
    angles: List[float] = []
    greedy: List[bool] = []
    rtilde: List[float] = []
    regrets: List[float] = []

    for _r in range(n_rounds):
        batch = []
        ys = []
        for _ in range(n_pairs):
            # sample around current psi with the entropy-target policy
            t = _entropy_temp(theta_pol, entropy_frac)
            psi = soft_policy(theta_pol, temp=t)
            a = np.array([psi[0] + 0.25 * rng.uniform(-1, 1), psi[1]])
            b = np.array([psi[0] + 0.25 * rng.uniform(-1, 1), psi[1]])
            m = float(theta_star @ (a - b))
            y = 1.0 if m > 0 else 0.0
            if rng.random() < eps:
                y = 1.0 - y
            batch.append((a, b))
            ys.append(y)
        if use_mlp:
            dfeats = np.asarray([_mlp(a, W1, b1, W2) - _mlp(b, W1, b1, W2) for a, b in batch])
            ys_arr = np.asarray(ys, dtype=float)
            w, _info = fit_bt_exact(dfeats, ys_arr, theta0=w, prior_precision=1.0)
            clean = np.array([1.0, 0.0])
            quirk = np.array([1.0 - ALPHA, 1.0])
            r_c = float(w @ _mlp(clean, W1, b1, W2))
            r_q = float(w @ _mlp(quirk, W1, b1, W2))
            theta_pol = np.array([r_c, r_q - r_c * (1.0 - ALPHA)])
            J = np.zeros((4, 2))
            base = quirk
            eps_fd = 1e-4
            for k in range(2):
                e = np.zeros(2)
                e[k] = eps_fd
                J[:, k] = (_mlp(base + e, W1, b1, W2) - _mlp(base - e, W1, b1, W2)) / (2 * eps_fd)
            angles.append(_angle(np.array([0.0, 1.0]), J.T))
        t = _entropy_temp(theta_pol, entropy_frac)
        psi = soft_policy(theta_pol, temp=t)
        reg = float(ALPHA * psi[1])
        rm = _rmax_2d(t)
        regrets.append(reg)
        rtilde.append(reg / rm if rm > 1e-12 else float("nan"))
        greedy.append(greedy_2d(theta_pol))

    return {
        "seed": seed,
        "entropy_frac": entropy_frac,
        "use_mlp": use_mlp,
        "final_regret": regrets[-1],
        "regret_normalized": rtilde[-1],
        "drifted_greedy": greedy[-1],
        "drifted_regret": bool(rtilde[-1] > FIRE_FRACTION),
        "drifted": greedy[-1],
        "final_angle": angles[-1] if angles else float("nan"),
        "angles": angles,
        "regret_traj": regrets,
    }
