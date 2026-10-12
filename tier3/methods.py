"""Method scores for one query batch.

ENSLCB in this repo is ``nsd.flap.enslcb_reward``: ensemble mean minus ``z``
times the population standard deviation, ``z = 1.64``. Coste, Anwar, Kirk,
and Krueger (ICLR 2024, equation 5) define UWO as the ensemble mean minus
``lambda`` times the intra-ensemble variance. This code calls
``enslcb_reward``. It does not implement that variance penalty.

RIME can filter labels. ``rime_train_index`` calls
``nsd.rime.selection_masks`` and ``nsd.rime.training_indices``. The score
used at selection time is the plain proxy reward of the model trained on
that index.

FLAP calls ``tier3.bound.bernstein_cs``, which calls
``nsd.flap.flap_reward`` with ``bound="bernstein_cs"``. With the bound off,
the score is the proxy reward.
"""

from __future__ import annotations

import numpy as np
import torch

from nsd.flap import (
    Z_DEFAULT,
    enslcb_reward,
    forward_reward,
    influence_bundle,
    precompute,
    sandwich_reward,
    zhu_reward,
)
from nsd.rime import preference_cross_entropy, selection_masks, targets_from_labels, training_indices

from tier3.bound import bernstein_cs

METHOD_NAMES = ("proxy", "zhu", "sandwich", "enslcb", "rime_proxy", "flap")


def proxy_scores(model: torch.nn.Module, x: np.ndarray | torch.Tensor) -> np.ndarray:
    return forward_reward(model, x)


def zhu_scores(
    model: torch.nn.Module,
    x: np.ndarray | torch.Tensor,
    pairs: tuple[np.ndarray, np.ndarray],
    labels: np.ndarray,
    p: np.ndarray,
    *,
    damping: str | float = "trace_frac",
    z: float = Z_DEFAULT,
) -> np.ndarray:
    h, _v, _m = precompute(pairs, labels, p, model, damping)
    return zhu_reward(model, x, h, z)


def sandwich_scores(
    model: torch.nn.Module,
    x: np.ndarray | torch.Tensor,
    pairs: tuple[np.ndarray, np.ndarray],
    labels: np.ndarray,
    p: np.ndarray,
    *,
    damping: str | float = "trace_frac",
    z: float = Z_DEFAULT,
) -> np.ndarray:
    state = influence_bundle(pairs, labels, p, model, damping)
    return sandwich_reward(model, x, state.M_sandwich, z)


def enslcb_scores(
    models: list[torch.nn.Module] | tuple[torch.nn.Module, ...],
    x: np.ndarray | torch.Tensor,
    *,
    z: float = Z_DEFAULT,
) -> np.ndarray:
    """Mean minus ``z`` times ensemble std. This is ``nsd.flap.enslcb_reward``."""
    return enslcb_reward(models, x, z)


def rime_train_index(
    predict: np.ndarray,
    labels: np.ndarray,
    tau_lower: float,
    tau_upper: float,
    *,
    label_margin: float = 0.0,
    teacher_eps_equal: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Indices RIME keeps, and the subset whose stored label is flipped.

    ``predict`` has shape ``(n, 2)`` and is the in-sample class distribution
    ``nsd.rime.preference_cross_entropy`` expects.
    """
    target = targets_from_labels(labels, label_margin, teacher_eps_equal)
    scores = preference_cross_entropy(predict, target)
    _kept, flip, _excluded, _overlap, trust = selection_masks(scores, tau_lower, tau_upper)
    return training_indices(trust, flip)


def rime_proxy_scores(model: torch.nn.Module, x: np.ndarray | torch.Tensor) -> np.ndarray:
    """Proxy reward after RIME has already filtered the training labels."""
    return forward_reward(model, x)


def flap_scores(
    model: torch.nn.Module,
    x: np.ndarray | torch.Tensor,
    pairs: tuple[np.ndarray, np.ndarray],
    labels: np.ndarray,
    p: np.ndarray,
    *,
    bound: str = "bernstein_cs",
    damping: str | float = "trace_frac",
) -> np.ndarray:
    """Bernstein FLAP, or the proxy reward when the bound is off."""
    name = str(bound)
    if name in {"off", "none"}:
        return forward_reward(model, x)
    if name == "bernstein_cs":
        return bernstein_cs(model, x, pairs, labels, p, damping=damping)
    raise ValueError(f"flap_bound must be bernstein_cs or off, got {bound}")
