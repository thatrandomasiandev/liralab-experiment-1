"""Preference mixup from the official MCP training loop.

Source read: https://github.com/JongKook-Heo/MCP commit
b1cd9c522a9e19d981723162f1ba56982251c42f
``reward_model/vanilla_reward_model_mixup.py`` ``mixup_batch``.

``λ`` is one Beta(α, α) draw. Both segments and the two-class soft target
are mixed with the same λ and the same permutation. ``config/train_PEBBLE_mixup.yaml``
sets ``mixup_alpha: 8`` and ``original_concat: true``.
"""

from __future__ import annotations

import numpy as np


def apply_mixup(
    sa_t_1: np.ndarray,
    sa_t_2: np.ndarray,
    target: np.ndarray,
    lam: float,
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``x' = λ x + (1 - λ) x[perm]`` on both segments and the soft target."""
    left = np.asarray(sa_t_1, dtype=np.float64)
    right = np.asarray(sa_t_2, dtype=np.float64)
    soft = np.asarray(target, dtype=np.float64)
    perm = np.asarray(indices, dtype=np.int64).reshape(-1)
    if left.shape[0] != right.shape[0] or left.shape[0] != soft.shape[0]:
        raise ValueError("mixup inputs must share the batch axis")
    if perm.shape[0] != left.shape[0]:
        raise ValueError("the permutation must cover the batch")
    weight = float(lam)
    mixed_left = left * weight + left[perm] * (1.0 - weight)
    mixed_right = right * weight + right[perm] * (1.0 - weight)
    mixed_target = soft * weight + soft[perm] * (1.0 - weight)
    return mixed_left, mixed_right, mixed_target


def draw_mixup(
    sa_t_1: np.ndarray,
    sa_t_2: np.ndarray,
    target: np.ndarray,
    alpha: float,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """One mixup draw. ``λ ~ Beta(α, α)``, permutation uniform on the batch.

    The official loop uses ``np.random.beta`` and ``torch.randperm``. This
    helper takes a Generator so a test can replay the draw. The training
    path uses the global NumPy generator, matching ``np.random.beta``.
    """
    left = np.asarray(sa_t_1)
    n = int(left.shape[0])
    if n == 0:
        raise ValueError("mixup needs a non-empty batch")
    rate = float(alpha)
    if rate <= 0.0:
        raise ValueError(f"mixup alpha must be positive, got {alpha}")
    if rng is None:
        lam = float(np.random.beta(rate, rate))
        perm = np.random.permutation(n)
    else:
        lam = float(rng.beta(rate, rate))
        perm = rng.permutation(n)
    mixed = apply_mixup(sa_t_1, sa_t_2, target, lam, perm)
    return mixed[0], mixed[1], mixed[2], lam
