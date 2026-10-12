"""Bernstein confidence-sequence reward.

``nsd.flap`` accepts no bound keyword and does not export Bernstein or
``B_max`` (module inspected 2026-10-12). This function is the stand-in
until S2's library call exists. It calls public ``nsd.flap`` functions
for ``g``, ``r_hat``, ``H``, ``v``, and ``M``.

The norm in the spec is ``||u||_{H^{-1}} = sqrt(u^T H^{-1} u)``. It is
applied to ``g(x)`` and to each ``Delta_i``. The FLAP vector ``v`` enters
the reward only as the inner product ``g^T v``.

``L = log(1/0.05)`` is the natural log. ``B_max`` is 0 when no label has
``p_i >= 1e-3``. A negative radicand from roundoff is clipped to 0.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from nsd.flap import (
    forward_reward,
    hard_label_index,
    last_layer_grad,
    oriented_delta,
    precompute,
    quadratic_form,
    quadratic_penalty,
    segment_sums_and_grads,
)


def bernstein_cs(
    model: torch.nn.Module,
    x: np.ndarray | torch.Tensor,
    pairs: tuple[np.ndarray, np.ndarray],
    labels: np.ndarray,
    p: np.ndarray,
    *,
    damping: str | float = "trace_frac",
) -> np.ndarray:
    """``r = r_hat + g^T v - t`` with the Bernstein width ``t``."""
    h, v, m = precompute(pairs, labels, p, model, damping)
    r_hat = forward_reward(model, x)
    g = last_layer_grad(model, x)
    y, index = hard_label_index(labels)
    seg1, seg2 = pairs
    _s0, _s1, g0, g1 = segment_sums_and_grads(
        model,
        np.asarray(seg1)[index],
        np.asarray(seg2)[index],
    )
    delta = oriented_delta(g0, g1, y[index])
    flip = np.asarray(p, dtype=np.float64).reshape(-1)[index]
    eye = np.eye(h.shape[0], dtype=np.float64)
    h_inv = np.linalg.solve(np.asarray(h, dtype=np.float64), eye)
    g_norm = quadratic_penalty(g, h_inv)
    delta_norm = quadratic_penalty(delta, h_inv)
    eligible = delta_norm[flip >= 1e-3]
    b_max = float(eligible.max()) if eligible.size else 0.0
    b = g_norm * b_max
    sigma2 = np.maximum(quadratic_form(g, m), 0.0)
    width = math.log(1.0 / 0.05)
    rad = (b * width / 3.0) ** 2 + 2.0 * sigma2 * width
    t = (b / 3.0) * width + np.sqrt(np.maximum(rad, 0.0))
    shift = g @ np.asarray(v, dtype=np.float64)
    return r_hat + shift - t
