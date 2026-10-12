"""RIME filter during reward training, then plain r̂.

The filter is ``nsd.rime``. Environment rewards are not passed in.
``discriminator_precision_recall`` is not called: that helper scores against
segment returns and those returns are not a method input.
"""

from __future__ import annotations

import numpy as np
import torch.nn as nn

from nsd.flap import fit_preference_module, forward_reward
from nsd.rime import (
    K_DMCONTROL,
    KLRunningStats,
    beta_schedule,
    lower_threshold,
    preference_cross_entropy,
    selection_masks,
    targets_from_labels,
    training_indices,
    upper_threshold,
)


def _segment_sum(model: nn.Module, seg: np.ndarray) -> np.ndarray:
    array = np.asarray(seg, dtype=np.float64)
    if array.ndim == 2:
        return forward_reward(model, array)
    n, length, width = array.shape
    flat = array.reshape(n * length, width)
    return forward_reward(model, flat).reshape(n, length).sum(axis=1)


def _ensemble_probs(
    models: list[nn.Module],
    seg1: np.ndarray,
    seg2: np.ndarray,
) -> np.ndarray:
    members = []
    for model in models:
        logits = np.stack([_segment_sum(model, seg1), _segment_sum(model, seg2)], axis=-1)
        shifted = logits - logits.max(axis=-1, keepdims=True)
        exp = np.exp(shifted)
        members.append(exp / exp.sum(axis=-1, keepdims=True))
    return np.mean(np.stack(members, axis=0), axis=0)


def rime_keep_index(
    models: list[nn.Module],
    seg1: np.ndarray,
    seg2: np.ndarray,
    labels: np.ndarray,
    stats: KLRunningStats,
    update_step: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(train_index, flipped_labels)`` for one filter pass.

    Flips apply only to the returned label copy. ``labels`` is not written.
    """
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    predict = _ensemble_probs(models, seg1, seg2)
    target = targets_from_labels(y, label_margin=0.0, teacher_eps_equal=0.0)
    scores = preference_cross_entropy(predict, target)
    beta = beta_schedule(update_step, k_code=K_DMCONTROL)
    tau_lower, _base, _uncertainty = lower_threshold(
        float(stats.max),
        alpha=0.5,
        beta=beta,
        kl_var=float(stats.var),
        variance_mode="kl",
    )
    tau_upper = upper_threshold()
    _kept, _flip, _excluded, _overlap, trust = selection_masks(scores, tau_lower, tau_upper)
    if np.any(trust):
        stats.update(scores[trust])
    train_index, flip_index = training_indices(trust, _flip)
    flipped = y.copy()
    if flip_index.size:
        flipped[flip_index] = 1.0 - flipped[flip_index]
    return train_index, flipped


def train_rime_offline(
    models: list[nn.Module],
    seg1: np.ndarray,
    seg2: np.ndarray,
    labels: np.ndarray,
    *,
    updates: int,
    lr: float,
    seed: int,
) -> None:
    """Filter, then fit the BT loss on the kept and flipped hard labels."""
    stats = KLRunningStats()
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    hard = (y == 0.0) | (y == 1.0)
    if not np.any(hard):
        raise ValueError("RIME-offline needs at least one hard label")
    left = np.asarray(seg1)[hard]
    right = np.asarray(seg2)[hard]
    y_hard = y[hard]
    for update in range(int(updates)):
        train_index, flipped = rime_keep_index(models, left, right, y_hard, stats, update)
        usable = train_index[(flipped[train_index] == 0.0) | (flipped[train_index] == 1.0)]
        if usable.size == 0:
            continue
        for member, model in enumerate(models):
            fit_preference_module(
                model,
                left[usable],
                right[usable],
                flipped[usable].astype(np.int64),
                steps=1,
                lr=float(lr),
                seed=int(seed) + 17 * (update + 1) + member,
            )


def ensemble_mean_reward(models: list[nn.Module], features: np.ndarray) -> np.ndarray:
    stacked = np.stack([forward_reward(model, features) for model in models], axis=0)
    return stacked.mean(axis=0)
