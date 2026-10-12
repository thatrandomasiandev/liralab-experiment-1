"""Scalar head on frozen features.

``nsd.flap.last_layer_grad`` accepts ``nn.Linear`` and ``nn.Sequential``.
The proxy passed to FLAP is this head. The backbone stays frozen and is
not an input to the bound. ``hidden_size`` 896 is the Qwen2.5-0.5B config.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from nsd.flap import fit_preference_module

from tier3.models import PROXY_BACKBONE


def new_scalar_head(width: int | None = None, *, seed: int) -> nn.Linear:
    """Last-layer reward. ``width`` defaults to the recorded backbone hidden size."""
    torch.manual_seed(int(seed))
    size = int(PROXY_BACKBONE["hidden_size"] if width is None else width)
    return nn.Linear(size, 1)


def fit_scalar_head(
    features: np.ndarray,
    seg1_index: np.ndarray,
    seg2_index: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
    steps: int = 50,
    lr: float = 1e-2,
) -> nn.Linear:
    """Adam on the Bradley-Terry loss of the scalar head. Features stay fixed."""
    model = new_scalar_head(int(np.asarray(features).shape[1]), seed=seed)
    rows = np.asarray(features, dtype=np.float64)
    fit_preference_module(
        model,
        rows[np.asarray(seg1_index, dtype=np.int64)],
        rows[np.asarray(seg2_index, dtype=np.int64)],
        np.asarray(labels),
        steps=int(steps),
        lr=float(lr),
        seed=int(seed),
    )
    return model
