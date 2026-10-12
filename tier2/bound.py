"""Bernstein CS reward used until ``nsd.flap`` grows a bound argument.

``flap_reward(model, x, v, m, z=1.64)`` has no ``bound`` parameter, and
``precompute`` returns ``(H, v, M)``. S2's library function should replace
``bernstein_cs_reward``. That function is the only place the radius is computed.
"""

from __future__ import annotations

import inspect

import numpy as np
import torch.nn as nn

from nsd.flap import flap_reward, forward_reward, last_layer_grad, quadratic_form, quadratic_penalty

ALPHA = 0.05
P_MIN = 1e-3
BOUND_NAME = "bernstein_cs"


def bound_implementation() -> str:
    """Which callable scores ``bernstein_cs`` in this checkout."""
    parameters = inspect.signature(flap_reward).parameters
    if "bound" in parameters:
        return "nsd.flap.flap_reward"
    flap = inspect.getmodule(flap_reward)
    if flap is not None and hasattr(flap, "bernstein_cs") and hasattr(flap, "B_max"):
        return "nsd.flap.bernstein_cs"
    return "tier2.bound.bernstein_cs_reward"


BOUND_IMPLEMENTATION = bound_implementation()


def _h_inverse(h: np.ndarray) -> np.ndarray:
    matrix = np.asarray(h, dtype=np.float64)
    solved = np.linalg.solve(matrix, np.eye(matrix.shape[0], dtype=np.float64))
    return 0.5 * (solved + solved.T)


def bernstein_cs_reward(
    model: nn.Module,
    x: np.ndarray,
    h: np.ndarray,
    v: np.ndarray,
    m: np.ndarray,
    delta: np.ndarray,
    p: np.ndarray,
    *,
    alpha: float = ALPHA,
    p_min: float = P_MIN,
) -> np.ndarray:
    """``r = r̂ + gᵀv − t`` with the local Bernstein radius.

    ``L = log(1/α)`` (natural log). ``||v||_{H^{-1}} = sqrt(vᵀ H^{-1} v)``.
    ``B_max = max_{i: p_i ≥ p_min} ||Δ_i||_{H^{-1}}`` and is 0 if none qualify.
    ``B(x) = ||g||_{H^{-1}} B_max``, ``σ² = gᵀ M g``, and
    ``t = (B/3) L + sqrt((B L / 3)² + 2 σ² L)``.
    """
    if alpha <= 0.0 or alpha >= 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    reward = forward_reward(model, x)
    grad = last_layer_grad(model, x)
    hinv = _h_inverse(h)
    shift_v = np.asarray(v, dtype=np.float64).reshape(1, -1)
    v_norm = float(quadratic_penalty(shift_v, hinv)[0])
    if not np.isfinite(v_norm):
        raise ValueError("||v||_Hinv is not finite")
    diff = np.atleast_2d(np.asarray(delta, dtype=np.float64))
    flip = np.asarray(p, dtype=np.float64).reshape(-1)
    if diff.shape[0] != flip.shape[0]:
        raise ValueError("delta and p must share the label axis")
    if diff.shape[1] != grad.shape[1]:
        raise ValueError("delta width must match the last-layer gradient")
    eligible = np.isfinite(flip) & (flip >= float(p_min))
    if not np.any(eligible):
        b_max = 0.0
    else:
        b_max = float(np.max(quadratic_penalty(diff[eligible], hinv)))
    b_of_x = quadratic_penalty(grad, hinv) * b_max
    sigma2 = np.maximum(quadratic_form(grad, np.asarray(m, dtype=np.float64)), 0.0)
    length = float(np.log(1.0 / float(alpha)))
    t = (b_of_x / 3.0) * length + np.sqrt((b_of_x * length / 3.0) ** 2 + 2.0 * sigma2 * length)
    shift = grad @ np.asarray(v, dtype=np.float64)
    return reward + shift - t


def score_bernstein_cs(
    model: nn.Module,
    x: np.ndarray,
    h: np.ndarray,
    v: np.ndarray,
    m: np.ndarray,
    delta: np.ndarray,
    p: np.ndarray,
) -> np.ndarray:
    """Call S2's helper when this checkout has one. Otherwise the local formula."""
    source = bound_implementation()
    if source == "nsd.flap.flap_reward":
        parameters = inspect.signature(flap_reward).parameters
        kwargs: dict[str, object] = {"bound": BOUND_NAME}
        for name, value in (("h", h), ("delta", delta), ("p", p)):
            if name in parameters:
                kwargs[name] = value
        required = [
            name
            for name, param in parameters.items()
            if name not in {"model", "x", "v", "m", "z", "bound"}
            and param.default is inspect.Parameter.empty
            and name not in kwargs
        ]
        if required:
            raise TypeError(
                "nsd.flap.flap_reward bound=bernstein_cs needs " + ", ".join(required)
            )
        return flap_reward(model, x, v, m, **kwargs)  # type: ignore[arg-type]
    if source == "nsd.flap.bernstein_cs":
        helper = getattr(inspect.getmodule(flap_reward), "bernstein_cs")
        return helper(model, x, h, v, m, delta, p)
    return bernstein_cs_reward(model, x, h, v, m, delta, p)
