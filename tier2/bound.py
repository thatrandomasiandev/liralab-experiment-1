"""Thin name for relabel. The Bernstein radius lives in ``nsd.flap``.

``score_bernstein_cs`` calls ``precompute_bound`` or ``b_max_of``, then
``flap_reward(..., bound="bernstein_cs")``. That reward subtracts
``bernstein_width``. Omitting ``bound`` on ``flap_reward`` still means
``normal_z``. This module does not keep a second copy of the radius.
"""

from __future__ import annotations

import inspect

import numpy as np
import torch.nn as nn

from nsd.flap import (
    ALPHA_DEFAULT,
    b_max_of,
    bernstein_width,
    flap_reward,
    last_layer_grad,
    precompute_bound,
)

BOUND_NAME = "bernstein_cs"


def bound_implementation() -> str:
    """Which callable scores ``bernstein_cs`` in this checkout."""
    if "bound" not in inspect.signature(flap_reward).parameters:
        raise RuntimeError("nsd.flap.flap_reward has no bound argument")
    return "nsd.flap.flap_reward"


BOUND_IMPLEMENTATION = bound_implementation()


def score_bernstein_cs(
    model: nn.Module,
    x: np.ndarray,
    h: np.ndarray | None = None,
    v: np.ndarray | None = None,
    m: np.ndarray | None = None,
    delta: np.ndarray | None = None,
    p: np.ndarray | None = None,
    *,
    pairs: tuple[np.ndarray, np.ndarray] | None = None,
    labels: np.ndarray | None = None,
    alpha: float = ALPHA_DEFAULT,
) -> np.ndarray:
    """Library Bernstein reward. Relabel passes pairs; the hand check passes Δ.

    Pairs go through ``precompute_bound``, which returns ``(H, v, M, B_max)``.
    A supplied ``Δ`` goes through ``b_max_of``. ``flap_reward`` with
    ``bound="bernstein_cs"`` applies ``bernstein_width`` once.
    """
    if pairs is not None:
        if labels is None or p is None:
            raise ValueError("preference scoring needs labels and p")
        h, v, m, radius = precompute_bound(pairs, labels, p, model)
    else:
        if h is None or v is None or m is None or delta is None or p is None:
            raise ValueError("bernstein_cs needs H, v, M, delta, and p, or preference pairs")
        radius = b_max_of(delta, p, h)
        width = bernstein_width(last_layer_grad(model, x), h, m, radius, alpha)
        if not np.all(np.isfinite(width)):
            raise ValueError("bernstein_width is not finite")
    return flap_reward(
        model,
        x,
        v,
        m,
        bound=BOUND_NAME,
        h=h,
        b_max=float(radius),
        alpha=alpha,
    )
