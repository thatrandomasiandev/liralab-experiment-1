"""Query construction for windowed / cross-time preference pairs."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from nsd.bt import sigmoid
from nsd.toy.env import sample_episode


def label_pair(
    phi1: np.ndarray,
    phi2: np.ndarray,
    theta_star: np.ndarray,
    rng: np.random.Generator,
    teacher: str,
    eps_mistake: float,
    bt_beta: float = 1.0,
) -> int:
    """teacher: 'bt' | 'mistake' | 'hard' (β=∞ BT)."""
    delta_r = np.array([float(theta_star @ (phi2 - phi1))])  # prefer-2 convention elsewhere
    # Toy legacy uses margin = θ★ᵀ(φ1−φ2) and y=1 means prefer φ1 in some places.
    # Match legacy sim_separation: margin = θ★ᵀ(φ1−φ2), y=1 prefers first arg.
    margin = float(theta_star @ (phi1 - phi2))
    if teacher == "bt":
        p = float(sigmoid(bt_beta * margin))
        return int(rng.random() < p)
    if teacher in ("hard", "inf"):
        if margin > 0:
            return 1
        if margin < 0:
            return 0
        return int(rng.random() < 0.5)
    if teacher == "mistake":
        y = 1 if margin > 0 else (0 if margin < 0 else int(rng.random() < 0.5))
        if rng.random() < eps_mistake:
            y = 1 - y
        return y
    raise ValueError(teacher)


def make_pairs_windowed(
    psi: Tuple[float, float],
    n: int,
    theta_star: np.ndarray,
    rng: np.random.Generator,
    teacher: str,
    eps_mistake: float,
    bt_beta: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    deltas, labels = [], []
    for _ in range(n):
        a = sample_episode(psi, rng)
        b = sample_episode(psi, rng)
        y = label_pair(a, b, theta_star, rng, teacher, eps_mistake, bt_beta=bt_beta)
        deltas.append(a - b)
        labels.append(y)
    return np.asarray(deltas), np.asarray(labels, dtype=float)


def make_pairs_cross(
    psi: Tuple[float, float],
    psi_archive: Tuple[float, float],
    n: int,
    theta_star: np.ndarray,
    rng: np.random.Generator,
    teacher: str,
    eps_mistake: float,
    mode: str,
    m: np.ndarray,
    u: np.ndarray,
    bt_beta: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    deltas: List[np.ndarray] = []
    labels: List[float] = []
    if mode == "cross_random":
        for _ in range(n):
            a = sample_episode(psi, rng)
            b = sample_episode(psi_archive, rng)
            y = label_pair(a, b, theta_star, rng, teacher, eps_mistake, bt_beta=bt_beta)
            deltas.append(a - b)
            labels.append(y)
    elif mode == "audit":
        for _ in range(n):
            a = sample_episode(psi, rng)
            b = sample_episode(psi_archive, rng)
            y = label_pair(a, b, theta_star, rng, teacher, eps_mistake, bt_beta=bt_beta)
            deltas.append(a - b)
            labels.append(y)
    elif mode == "steer":
        pool = max(10 * n, n)
        scored = []
        for _ in range(pool):
            a = sample_episode(psi, rng)
            b = sample_episode(psi_archive, rng)
            dd = a - b
            nd = np.linalg.norm(dd) + 1e-12
            score = abs(float(dd @ (u @ m))) / nd
            y = label_pair(a, b, theta_star, rng, teacher, eps_mistake, bt_beta=bt_beta)
            scored.append((score, dd, y))
        scored.sort(key=lambda t: t[0], reverse=True)
        for _, dd, y in scored[:n]:
            deltas.append(dd)
            labels.append(y)
    else:
        raise ValueError(mode)
    return np.asarray(deltas), np.asarray(labels, dtype=float)


def heldout_windowed_acc(
    psi: Tuple[float, float],
    theta: np.ndarray,
    theta_star: np.ndarray,
    rng: np.random.Generator,
    teacher: str,
    eps_mistake: float,
    n: int = 200,
    bt_beta: float = 1.0,
) -> Tuple[float, float]:
    correct = 0.0
    bayes = 0.0
    for _ in range(n):
        a = sample_episode(psi, rng)
        b = sample_episode(psi, rng)
        y = label_pair(a, b, theta_star, rng, teacher, eps_mistake, bt_beta=bt_beta)
        pred = 1 if float(theta @ (a - b)) > 0 else 0
        correct += float(pred == y)
        # Bayes under true θ★ (noise-free GT prefer)
        gt = 1 if float(theta_star @ (a - b)) > 0 else 0
        bayes += float(pred == gt)
    return correct / n, bayes / n
