"""Tier 3 Bernstein reward.

The width and the range factor live in ``nsd.flap``. This wrapper calls
``precompute_bound`` and ``flap_reward(..., bound="bernstein_cs")``.
``precompute_bound`` returns ``B_max`` from ``b_max_of``.
``flap_reward`` with that bound subtracts ``bernstein_width``.
Omitting ``bound`` on ``flap_reward`` would select ``normal_z``.
"""

from __future__ import annotations

import numpy as np
import torch

from nsd.flap import flap_reward, precompute_bound


def bernstein_cs(
    model: torch.nn.Module,
    x: np.ndarray | torch.Tensor,
    pairs: tuple[np.ndarray, np.ndarray],
    labels: np.ndarray,
    p: np.ndarray,
    *,
    damping: str | float = "trace_frac",
) -> np.ndarray:
    """``r_hat + g^T v - t`` with the library Bernstein width."""
    h, v, m, radius = precompute_bound(pairs, labels, p, model, damping)
    return flap_reward(
        model,
        x,
        v,
        m,
        bound="bernstein_cs",
        h=h,
        b_max=radius,
    )
