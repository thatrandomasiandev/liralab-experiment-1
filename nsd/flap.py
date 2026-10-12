"""Flip-Aware Pessimism for a Bradley–Terry reward.

``docs/FLAP_SPEC.md`` is the lock. This module imports PyTorch and NumPy only.
The label-oriented difference is preferred segment minus the other one, and
every hard label uses ``s_i = -1``. That product matches ``s_raw * Δ_raw``
with ``s_raw = 1 - 2 y`` and ``Δ_raw = Σ_seg2 g - Σ_seg1 g``.

``flap_reward`` without ``bound`` is the ``normal_z`` formula. The training
config default is ``bernstein_cs``, which subtracts the ``B_max`` width.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIGN = -1.0
Z_DEFAULT = 1.64
ALPHA_DEFAULT = 0.05
P_BMAX_MIN = 1e-3
BOUND_NORMAL_Z = "normal_z"
BOUND_BERNSTEIN_CS = "bernstein_cs"
Q_CLIP = 1e-6
EM_INIT = 0.1
EM_MAX_ITER = 100
EM_TOL = 1e-12
EPS_LO = 0.0
EPS_HI = 0.49
DAMPING_FRAC = 1e-3
DAMPING_FLOOR = 1e-6
DAMPING_VALUE = 1e-3
FOLD_STEPS_DEFAULT = 200
FOLD_LR_DEFAULT = 3e-4
FOLD_BATCH = 128
FOLD_FULL_BATCH_AT = 256
REPLAY_PENALTY_CAP = 1024


@dataclass(frozen=True)
class FlipPosterior:
    """Out-of-sample flip weights aligned with the buffer that was passed in."""

    p: np.ndarray
    fold_id: np.ndarray
    eps: float
    eps_per_label: np.ndarray
    q_heldout: np.ndarray


def last_linear(model: nn.Module) -> nn.Linear:
    """Last ``nn.Linear`` in module order. BPref's reward net ends in Linear then Tanh."""
    found: list[nn.Linear] = [m for m in model.modules() if isinstance(m, nn.Linear)]
    if not found:
        raise ValueError("FLAP needs a model with an nn.Linear last layer")
    return found[-1]


def _parameter_dtype_device(model: nn.Module) -> tuple[torch.dtype, torch.device]:
    linear = last_linear(model)
    return linear.weight.dtype, linear.weight.device


def _as_rows(x: np.ndarray | torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        rows = x.to(device=device, dtype=dtype)
    else:
        rows = torch.as_tensor(np.asarray(x), dtype=dtype, device=device)
    if rows.ndim == 1:
        rows = rows.unsqueeze(0)
    if rows.ndim != 2:
        raise ValueError(f"features must be rank 1 or 2, got {tuple(rows.shape)}")
    return rows


def _tail_after_last_linear(model: nn.Module) -> tuple[nn.Linear, nn.Module]:
    """Return the last linear layer and the elementwise modules that follow it."""
    if isinstance(model, nn.Linear):
        return model, nn.Identity()
    if isinstance(model, nn.Sequential):
        last_i = None
        children = list(model.children())
        for index, child in enumerate(children):
            if isinstance(child, nn.Linear):
                last_i = index
        if last_i is None:
            raise ValueError("Sequential reward model has no Linear layer")
        linear = children[last_i]
        if not isinstance(linear, nn.Linear):
            raise ValueError("last Linear lookup failed")
        if last_i + 1 >= len(children):
            return linear, nn.Identity()
        return linear, nn.Sequential(*children[last_i + 1 :])
    raise TypeError(
        "last_layer_grad supports nn.Linear and nn.Sequential; "
        f"got {type(model).__name__}"
    )


def last_layer_grad(model: nn.Module, x: np.ndarray | torch.Tensor) -> np.ndarray:
    """``g(x) = ∂r̂(x)/∂θ_last`` through the output nonlinearity.

    Rows follow ``weight.reshape(-1)`` in C order, then ``bias.reshape(-1)``.
    Shape is ``(n, p)``. A length-``p`` feature vector is one row.
    """
    dtype, device = _parameter_dtype_device(model)
    rows = _as_rows(x, dtype, device)
    linear, tail = _tail_after_last_linear(model)
    captured: dict[str, torch.Tensor] = {}

    def _hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        captured["phi"] = inputs[0]
        captured["pre"] = output

    handle = linear.register_forward_hook(_hook)
    training = model.training
    model.eval()
    try:
        with torch.enable_grad():
            model(rows)
            if "phi" not in captured:
                raise RuntimeError("last linear layer did not run")
            phi = captured["phi"]
            pre = captured["pre"].detach().requires_grad_(True)
            y = tail(pre)
            reward = y.reshape(y.shape[0], -1).sum(dim=-1)
            dy = torch.autograd.grad(reward.sum(), pre)[0]
    finally:
        handle.remove()
        model.train(training)
    # (n, out, in) in C order matches Linear.weight.reshape(-1).
    g_weight = (dy.unsqueeze(-1) * phi.unsqueeze(-2)).reshape(rows.shape[0], -1)
    parts = [g_weight]
    if linear.bias is not None:
        parts.append(dy.reshape(rows.shape[0], -1))
    flat = torch.cat(parts, dim=-1)
    return flat.detach().cpu().numpy().astype(np.float64, copy=False)


def forward_reward(model: nn.Module, x: np.ndarray | torch.Tensor) -> np.ndarray:
    """Scalar reward per row, summing extra output units. Shape ``(n,)``."""
    dtype, device = _parameter_dtype_device(model)
    rows = _as_rows(x, dtype, device)
    training = model.training
    model.eval()
    try:
        with torch.no_grad():
            y = model(rows)
    finally:
        model.train(training)
    reward = y.reshape(y.shape[0], -1).sum(dim=-1)
    return reward.detach().cpu().numpy().astype(np.float64, copy=False)


def _as_segments(seg: np.ndarray) -> np.ndarray:
    array = np.asarray(seg)
    if array.ndim == 2:
        array = array[:, None, :]
    if array.ndim != 3:
        raise ValueError(f"segments must have rank 2 or 3, got {array.shape}")
    return array


def hard_label_index(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(labels, hard_index)``. Hard labels are exactly 0 or 1."""
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    index = np.flatnonzero((y == 0.0) | (y == 1.0))
    return y, index


def segment_sums_and_grads(
    model: nn.Module,
    seg1: np.ndarray,
    seg2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-pair segment sums and summed last-layer gradients.

    Returns ``s0, s1, g0, g1`` with ``g*`` shaped ``(n, p)``.
    """
    left = _as_segments(seg1)
    right = _as_segments(seg2)
    if left.shape[0] != right.shape[0] or left.shape[-1] != right.shape[-1]:
        raise ValueError("the two segments of a pair must share batch and width")
    n, t_left, width = left.shape
    _, t_right, _ = right.shape

    def _pack(seg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        flat = np.ascontiguousarray(seg.reshape(-1, width))
        reward = forward_reward(model, flat).reshape(seg.shape[0], seg.shape[1])
        grad = last_layer_grad(model, flat).reshape(seg.shape[0], seg.shape[1], -1)
        return reward.sum(axis=1), grad.sum(axis=1)

    s0, g0 = _pack(left)
    s1, g1 = _pack(right)
    _ = (n, t_left, t_right)
    return s0, s1, g0, g1


def oriented_delta(g0: np.ndarray, g1: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Preferred minus other. Label 0 prefers segment 1."""
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    prefer_second = y == 1.0
    return np.where(prefer_second[:, None], g1 - g0, g0 - g1)


def stored_label_prob(s0: np.ndarray, s1: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Model probability of the stored hard label."""
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    p0 = 1.0 / (1.0 + np.exp(-(s0 - s1)))
    return np.where(y == 0.0, p0, 1.0 - p0)


def class1_prob(s0: np.ndarray, s1: np.ndarray) -> np.ndarray:
    """``sigmoid(s1 - s0)``, the in-sample probability of class 1."""
    return 1.0 / (1.0 + np.exp(-(s1 - s0)))


def lambda_from_rule(
    h0: np.ndarray,
    rule: str | float,
    *,
    frac: float = DAMPING_FRAC,
    floor: float = DAMPING_FLOOR,
    value: float = DAMPING_VALUE,
) -> float:
    """Damping ``λ`` from ``docs/FLAP_SPEC.md`` Section 2. A float is used as ``λ``."""
    if isinstance(rule, (int, float)) and not isinstance(rule, bool):
        lam = float(rule)
        if lam < 0.0:
            raise ValueError(f"damping must be nonnegative, got {lam}")
        return lam
    name = str(rule)
    if name == "none":
        return 0.0
    if name == "fixed":
        return float(value)
    if name == "trace_frac":
        trace = float(np.trace(np.asarray(h0, dtype=np.float64)))
        dim = int(np.asarray(h0).shape[0])
        if dim < 1:
            raise ValueError("H_0 is empty")
        if trace <= 0.0:
            return float(floor)
        return float(frac) * trace / dim
    raise ValueError(f"flap_damping_rule must be trace_frac, fixed, or none, got {rule}")


def gauss_newton(delta: np.ndarray, q: np.ndarray) -> np.ndarray:
    """``H_0 = Σ q(1-q) Δ Δᵀ``, symmetrized."""
    diff = np.asarray(delta, dtype=np.float64)
    weight = np.asarray(q, dtype=np.float64).reshape(-1)
    if diff.ndim != 2 or weight.shape[0] != diff.shape[0]:
        raise ValueError("delta and q must describe the same pairs")
    scale = weight * (1.0 - weight)
    h0 = (diff.T * scale) @ diff
    return 0.5 * (h0 + h0.T)


def assemble(
    delta: np.ndarray,
    q: np.ndarray,
    p: np.ndarray,
    lam: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(H, v, M)`` for label-oriented ``Δ`` and ``s_i = -1``.

    ``p = 0`` skips the solve and returns ``v = 0``, ``M = 0``.
    """
    diff = np.asarray(delta, dtype=np.float64)
    prob = np.asarray(q, dtype=np.float64).reshape(-1)
    flip = np.asarray(p, dtype=np.float64).reshape(-1)
    if diff.ndim != 2 or prob.shape[0] != diff.shape[0] or flip.shape[0] != diff.shape[0]:
        raise ValueError("delta, q, and p must share the pair axis")
    if diff.shape[0] == 0:
        raise ValueError("FLAP precompute needs at least one hard label")
    h0 = gauss_newton(diff, prob)
    dim = diff.shape[1]
    eye = np.eye(dim, dtype=np.float64)
    h = h0 + float(lam) * eye
    h = 0.5 * (h + h.T)
    if np.all(flip == 0.0):
        return h, np.zeros(dim, dtype=np.float64), np.zeros((dim, dim), dtype=np.float64)
    rhs = (flip[:, None] * (SIGN * diff)).sum(axis=0)
    v = np.linalg.solve(h, rhs)
    scale = flip * (1.0 - flip)
    a = (diff.T * scale) @ diff
    a = 0.5 * (a + a.T)
    m = _congruence(h, a)
    return h, v, m


def _congruence(h: np.ndarray, a: np.ndarray) -> np.ndarray:
    """``H⁻¹ A H⁻¹`` for symmetric ``H`` and ``A``."""
    solved = np.linalg.solve(h, a)
    m = np.linalg.solve(h, solved.T).T
    return 0.5 * (m + m.T)


def quadratic_form(g: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """``gᵀ matrix g`` per row. Negative roundoff is clipped to zero by the caller of the root."""
    grad = np.atleast_2d(np.asarray(g, dtype=np.float64))
    mat = np.asarray(matrix, dtype=np.float64)
    return np.einsum("ij,jk,ik->i", grad, mat, grad)


def quadratic_penalty(g: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """``sqrt(max(gᵀ matrix g, 0))``."""
    return np.sqrt(np.maximum(quadratic_form(g, matrix), 0.0))


def bound_name(bound: str) -> str:
    """``bernstein_cs`` or ``normal_z``. Anything else is an error."""
    name = str(bound)
    if name not in {BOUND_NORMAL_Z, BOUND_BERNSTEIN_CS}:
        raise ValueError(f"flap_bound must be bernstein_cs or normal_z, got {bound}")
    return name


def h_inv_norm(vectors: np.ndarray, h: np.ndarray) -> np.ndarray:
    """``||u||_{H^{-1}} = sqrt(uᵀ H^{-1} u)`` per row. Negative roundoff is zero."""
    mat = np.atleast_2d(np.asarray(vectors, dtype=np.float64))
    solved = np.linalg.solve(np.asarray(h, dtype=np.float64), mat.T).T
    raw = np.einsum("ij,ij->i", mat, solved)
    return np.sqrt(np.maximum(raw, 0.0))


def b_max_of(
    delta: np.ndarray,
    p: np.ndarray,
    h: np.ndarray,
    p_min: float = P_BMAX_MIN,
) -> float:
    """``max_{i : p_i >= p_min} ||Δ_i||_{H^{-1}}``. No such ``i`` gives 0."""
    diff = np.asarray(delta, dtype=np.float64)
    flip = np.asarray(p, dtype=np.float64).reshape(-1)
    if diff.ndim != 2 or flip.shape[0] != diff.shape[0]:
        raise ValueError("delta and p must share the pair axis")
    mask = flip >= float(p_min)
    if not np.any(mask):
        return 0.0
    return float(np.max(h_inv_norm(diff[mask], h)))


def bernstein_width(
    g: np.ndarray,
    h: np.ndarray,
    m: np.ndarray,
    b_max: float,
    alpha: float = ALPHA_DEFAULT,
) -> np.ndarray:
    """``t(x) = (B(x)/3) L + sqrt( (B(x) L / 3)^2 + 2 σ²(x) L )``.

    ``L = log(1/α)`` is the natural logarithm, ``α = 0.05`` unless passed.
    ``B(x) = ||g(x)||_{H^{-1}} B_max`` and ``σ²(x) = g(x)ᵀ M g(x)``.
    """
    rate = float(alpha)
    if not 0.0 < rate < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    radius = float(b_max)
    if radius < 0.0:
        raise ValueError(f"B_max must be nonnegative, got {b_max}")
    grad = np.atleast_2d(np.asarray(g, dtype=np.float64))
    ell = float(np.log(1.0 / rate))
    width_b = h_inv_norm(grad, h) * radius
    sigma2 = np.maximum(quadratic_form(grad, m), 0.0)
    half = width_b * ell / 3.0
    return half + np.sqrt(half * half + 2.0 * sigma2 * ell)


@dataclass(frozen=True)
class MemberInfluence:
    """Per-member matrices. ``M_sandwich`` uses in-sample residuals, not ``p``.

    ``B_max`` is the Bernstein range factor. It is 0 when the caller did not
    compute it. ``precompute`` does not return it.
    """

    H: np.ndarray
    v: np.ndarray
    M: np.ndarray
    M_sandwich: np.ndarray
    B_max: float = 0.0


def influence_bundle(
    pairs: tuple[np.ndarray, np.ndarray],
    labels: np.ndarray,
    p: np.ndarray,
    model: nn.Module,
    damping: str | float = "trace_frac",
    *,
    damping_frac: float = DAMPING_FRAC,
    damping_floor: float = DAMPING_FLOOR,
    damping_value: float = DAMPING_VALUE,
) -> MemberInfluence:
    """One member's ``(H, v, M)`` and the residual sandwich matrix.

    ``p`` is aligned with ``labels``. Rows that are not hard labels are dropped.
    """
    seg1, seg2 = pairs
    y, index = hard_label_index(labels)
    if index.size == 0:
        raise ValueError("FLAP precompute needs at least one hard label")
    flip = np.asarray(p, dtype=np.float64).reshape(-1)
    if flip.shape[0] != y.shape[0]:
        raise ValueError(f"p has length {flip.shape[0]} and labels have length {y.shape[0]}")
    s0, s1, g0, g1 = segment_sums_and_grads(
        model, _as_segments(seg1)[index], _as_segments(seg2)[index]
    )
    hard_y = y[index]
    delta = oriented_delta(g0, g1, hard_y)
    q = stored_label_prob(s0, s1, hard_y)
    h0 = gauss_newton(delta, q)
    lam = lambda_from_rule(
        h0,
        damping,
        frac=damping_frac,
        floor=damping_floor,
        value=damping_value,
    )
    h, v, m = assemble(delta, q, flip[index], lam)
    radius = b_max_of(delta, flip[index], h)
    m_s = sandwich_matrix(delta, class1_prob(s0, s1), hard_y, h)
    return MemberInfluence(H=h, v=v, M=m, M_sandwich=m_s, B_max=radius)


def precompute(
    pairs: tuple[np.ndarray, np.ndarray],
    labels: np.ndarray,
    p: np.ndarray,
    model: nn.Module,
    damping: str | float = "trace_frac",
    *,
    damping_frac: float = DAMPING_FRAC,
    damping_floor: float = DAMPING_FLOOR,
    damping_value: float = DAMPING_VALUE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(H, v, M)`` on the hard labels inside ``pairs``."""
    state = influence_bundle(
        pairs,
        labels,
        p,
        model,
        damping,
        damping_frac=damping_frac,
        damping_floor=damping_floor,
        damping_value=damping_value,
    )
    return state.H, state.v, state.M


def precompute_bound(
    pairs: tuple[np.ndarray, np.ndarray],
    labels: np.ndarray,
    p: np.ndarray,
    model: nn.Module,
    damping: str | float = "trace_frac",
    *,
    damping_frac: float = DAMPING_FRAC,
    damping_floor: float = DAMPING_FLOOR,
    damping_value: float = DAMPING_VALUE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """``(H, v, M, B_max)``. ``precompute`` stays the 3-tuple."""
    state = influence_bundle(
        pairs,
        labels,
        p,
        model,
        damping,
        damping_frac=damping_frac,
        damping_floor=damping_floor,
        damping_value=damping_value,
    )
    return state.H, state.v, state.M, float(state.B_max)


def sandwich_matrix(
    delta: np.ndarray,
    q_class1: np.ndarray,
    labels: np.ndarray,
    h: np.ndarray,
) -> np.ndarray:
    """Huber–White ``M`` with in-sample residuals ``(q̂_class1 − y)²``."""
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    resid = np.asarray(q_class1, dtype=np.float64).reshape(-1) - y
    diff = np.asarray(delta, dtype=np.float64)
    a = (diff.T * (resid**2)) @ diff
    a = 0.5 * (a + a.T)
    return _congruence(np.asarray(h, dtype=np.float64), a)


def flap_reward(
    model: nn.Module,
    x: np.ndarray | torch.Tensor,
    v: np.ndarray,
    m: np.ndarray,
    z: float = Z_DEFAULT,
    *,
    bound: str = BOUND_NORMAL_Z,
    h: np.ndarray | None = None,
    b_max: float = 0.0,
    alpha: float = ALPHA_DEFAULT,
) -> np.ndarray:
    """Corrected reward. Omitted ``bound`` is ``normal_z``.

    ``normal_z`` is ``r̂ + gᵀ v − z sqrt(gᵀ M g)``.
    ``bernstein_cs`` is ``r̂ + gᵀ v − t(x)`` from ``bernstein_width``.
    The yaml training default is ``bernstein_cs``. This default is not.
    """
    reward = forward_reward(model, x)
    grad = last_layer_grad(model, x)
    shift = grad @ np.asarray(v, dtype=np.float64)
    name = bound_name(bound)
    if name == BOUND_NORMAL_Z:
        return reward + shift - float(z) * quadratic_penalty(grad, m)
    if h is None:
        raise ValueError("bernstein_cs needs H")
    width = bernstein_width(grad, h, m, b_max, alpha)
    return reward + shift - width


def zhu_reward(
    model: nn.Module,
    x: np.ndarray | torch.Tensor,
    h: np.ndarray,
    z: float = Z_DEFAULT,
) -> np.ndarray:
    """``r̂ − z sqrt(gᵀ H⁻¹ g)``."""
    reward = forward_reward(model, x)
    grad = last_layer_grad(model, x)
    solved = np.linalg.solve(np.asarray(h, dtype=np.float64), grad.T).T
    raw = np.einsum("ij,ij->i", grad, solved)
    return reward - float(z) * np.sqrt(np.maximum(raw, 0.0))


def sandwich_reward(
    model: nn.Module,
    x: np.ndarray | torch.Tensor,
    m_sandwich: np.ndarray,
    z: float = Z_DEFAULT,
) -> np.ndarray:
    """``r̂ − z sqrt(gᵀ M_s g)``."""
    reward = forward_reward(model, x)
    grad = last_layer_grad(model, x)
    return reward - float(z) * quadratic_penalty(grad, m_sandwich)


def enslcb_reward(
    models: list[nn.Module] | tuple[nn.Module, ...],
    x: np.ndarray | torch.Tensor,
    z: float = Z_DEFAULT,
) -> np.ndarray:
    """Ensemble mean minus ``z`` times the population standard deviation."""
    if len(models) == 0:
        raise ValueError("ENSLCB needs at least one member")
    stacked = np.stack([forward_reward(model, x) for model in models], axis=0)
    return stacked.mean(axis=0) - float(z) * stacked.std(axis=0, ddof=0)


def ensemble_corrected_reward(
    models: list[nn.Module] | tuple[nn.Module, ...],
    states: list[MemberInfluence] | tuple[MemberInfluence, ...],
    x: np.ndarray | torch.Tensor,
    z: float = Z_DEFAULT,
    comparator: str = "none",
    *,
    bound: str = BOUND_NORMAL_Z,
    alpha: float = ALPHA_DEFAULT,
) -> np.ndarray:
    """Mean of per-member corrected rewards. ENSLCB is defined on the raw ensemble.

    ``bound`` applies only when the comparator is FLAP. Omitted, it is ``normal_z``.
    """
    if len(models) == 0:
        raise ValueError("the reward ensemble is empty")
    kind = str(comparator)
    name = bound_name(bound)
    if kind == "enslcb":
        return enslcb_reward(models, x, z)
    if len(states) != len(models):
        raise ValueError("each ensemble member needs its own influence state")
    parts: list[np.ndarray] = []
    for model, state in zip(models, states):
        if kind in {"none", "flap"}:
            parts.append(
                flap_reward(
                    model,
                    x,
                    state.v,
                    state.M,
                    z,
                    bound=name,
                    h=state.H,
                    b_max=state.B_max,
                    alpha=alpha,
                )
            )
        elif kind == "zhu":
            parts.append(zhu_reward(model, x, state.H, z))
        elif kind == "sandwich":
            parts.append(sandwich_reward(model, x, state.M_sandwich, z))
        else:
            raise ValueError(
                "flap_comparator must be none, zhu, sandwich, or enslcb, "
                f"got {comparator}"
            )
    return np.mean(np.stack(parts, axis=0), axis=0)


def ensemble_flap_penalty(
    models: list[nn.Module] | tuple[nn.Module, ...],
    states: list[MemberInfluence] | tuple[MemberInfluence, ...],
    x: np.ndarray | torch.Tensor,
    z: float = Z_DEFAULT,
    *,
    bound: str = BOUND_NORMAL_Z,
    alpha: float = ALPHA_DEFAULT,
) -> tuple[np.ndarray, np.ndarray]:
    """FLAP penalty and uncorrected ensemble-mean reward, both shape ``(n,)``.

    Omitted ``bound`` is ``z`` times the square root. ``bernstein_cs`` uses ``t(x)``.
    """
    name = bound_name(bound)
    penalties = []
    raw = []
    for model, state in zip(models, states):
        grad = last_layer_grad(model, x)
        if name == BOUND_BERNSTEIN_CS:
            penalties.append(bernstein_width(grad, state.H, state.M, state.B_max, alpha))
        else:
            penalties.append(float(z) * quadratic_penalty(grad, state.M))
        raw.append(forward_reward(model, x))
    return np.mean(np.stack(penalties, axis=0), axis=0), np.mean(np.stack(raw, axis=0), axis=0)


def explicit_label_sum(
    grad_x: np.ndarray,
    delta: np.ndarray,
    p: np.ndarray,
    h: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``(Σ p_i d_i, Σ p_i(1-p_i) d_i²)`` at one or many ``x``.

    ``grad_x`` is ``(n_x, p)`` and ``d_i(x) = g(x)ᵀ H⁻¹ (s_i Δ_i)``.
    """
    g = np.atleast_2d(np.asarray(grad_x, dtype=np.float64))
    diff = np.asarray(delta, dtype=np.float64)
    flip = np.asarray(p, dtype=np.float64).reshape(-1)
    signed = np.linalg.solve(np.asarray(h, dtype=np.float64), (SIGN * diff).T).T
    d_i = g @ signed.T
    mean = d_i @ flip
    var = (d_i**2) @ (flip * (1.0 - flip))
    return mean, var


def assign_folds(n: int, n_folds: int, seed: int) -> np.ndarray:
    """Seeded fold id per buffer index. Sizes differ by at most one.

    If ``n < n_folds``, only ``n`` folds are used. ``n == 0`` returns an empty array.
    """
    count = int(n)
    folds = int(n_folds)
    if count < 0 or folds < 1:
        raise ValueError(f"n and n_folds must satisfy n >= 0 and n_folds >= 1, got {n}, {n_folds}")
    if count == 0:
        return np.zeros(0, dtype=np.int64)
    k_eff = min(folds, count)
    generator = np.random.Generator(np.random.PCG64(int(seed)))
    order = np.arange(count)
    generator.shuffle(order)
    fold_id = np.empty(count, dtype=np.int64)
    sizes = [count // k_eff + (1 if i < (count % k_eff) else 0) for i in range(k_eff)]
    start = 0
    for fold, size in enumerate(sizes):
        fold_id[order[start : start + size]] = fold
        start += size
    return fold_id


def _posterior(eps: np.ndarray | float, q: np.ndarray) -> np.ndarray:
    rate = np.asarray(eps, dtype=np.float64)
    prob = np.asarray(q, dtype=np.float64)
    numer = rate * (1.0 - prob)
    denom = numer + (1.0 - rate) * prob
    return numer / denom


def _m_step(p: np.ndarray, prior: tuple[float, float] | None) -> float:
    weights = np.asarray(p, dtype=np.float64).reshape(-1)
    n = int(weights.size)
    if n == 0:
        return 0.0
    if prior is None:
        return float(weights.mean())
    alpha, beta = float(prior[0]), float(prior[1])
    return float((alpha + float(weights.sum())) / (alpha + beta + n))


def em_flip_rate(
    q: np.ndarray,
    *,
    annotator_ids: np.ndarray | None = None,
    prior: tuple[float, float] | None = None,
    init: float = EM_INIT,
    max_iter: int = EM_MAX_ITER,
    tol: float = EM_TOL,
) -> tuple[float, np.ndarray, np.ndarray]:
    """EM for a symmetric flip rate in ``[0, 0.49]``.

    Returns ``(eps_logged, p, eps_per_label)``. ``eps_logged`` is the single
    rate, or the size-weighted mean of per-annotator rates.
    """
    prob = np.clip(np.asarray(q, dtype=np.float64).reshape(-1), Q_CLIP, 1.0 - Q_CLIP)
    n = int(prob.size)
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return 0.0, empty, empty
    if annotator_ids is None:
        groups = np.zeros(n, dtype=np.int64)
    else:
        groups = np.asarray(annotator_ids).reshape(-1)
        if groups.shape[0] != n:
            raise ValueError("annotator_ids must align with q")
    unique = np.unique(groups)
    eps = {int(group): float(np.clip(init, EPS_LO, EPS_HI)) for group in unique}
    for _ in range(int(max_iter)):
        previous = dict(eps)
        for group in unique:
            key = int(group)
            mask = groups == group
            p_group = _posterior(eps[key], prob[mask])
            eps[key] = float(np.clip(_m_step(p_group, prior), EPS_LO, EPS_HI))
        if all(abs(eps[int(group)] - previous[int(group)]) < tol for group in unique):
            break
    eps_per = np.empty(n, dtype=np.float64)
    p = np.empty(n, dtype=np.float64)
    for group in unique:
        key = int(group)
        mask = groups == group
        eps_per[mask] = eps[key]
        p[mask] = _posterior(eps[key], prob[mask])
    logged = float(np.mean(eps_per))
    return logged, p, eps_per


def _segment_reward_sums(model: nn.Module, seg: torch.Tensor) -> torch.Tensor:
    if seg.ndim == 2:
        out = model(seg)
        return out.reshape(seg.shape[0], -1).sum(dim=-1)
    if seg.ndim != 3:
        raise ValueError(f"segment tensor must have rank 2 or 3, got {tuple(seg.shape)}")
    n, length, width = seg.shape
    flat = seg.reshape(n * length, width)
    out = model(flat).reshape(n, length, -1).sum(dim=-1)
    return out.sum(dim=-1)


def _preference_ce(model: nn.Module, seg1: torch.Tensor, seg2: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = torch.stack(
        [_segment_reward_sums(model, seg1), _segment_reward_sums(model, seg2)],
        dim=-1,
    )
    return F.cross_entropy(logits, labels)


def _heldout_q(model: nn.Module, seg1: torch.Tensor, seg2: torch.Tensor, labels: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        s0 = _segment_reward_sums(model, seg1)
        s1 = _segment_reward_sums(model, seg2)
        p0 = torch.sigmoid(s0 - s1)
        q = torch.where(labels == 0, p0, 1.0 - p0)
    return q.detach().cpu().numpy().astype(np.float64, copy=False)


def fit_preference_module(
    model: nn.Module,
    seg1: np.ndarray,
    seg2: np.ndarray,
    labels: np.ndarray,
    *,
    steps: int,
    lr: float,
    seed: int,
) -> None:
    """Adam on mean cross-entropy. Batch order comes from ``PCG64(seed + step)``."""
    y_np = np.asarray(labels, dtype=np.int64).reshape(-1)
    left = _as_segments(seg1)
    right = _as_segments(seg2)
    if left.shape[0] != y_np.shape[0] or right.shape[0] != y_np.shape[0]:
        raise ValueError("segments and labels must share the pair axis")
    if y_np.size == 0 or int(steps) <= 0:
        return
    dtype, device = _parameter_dtype_device(model)
    trainable = [param for param in model.parameters() if param.requires_grad]
    if not trainable:
        return
    opt = torch.optim.Adam(trainable, lr=float(lr), betas=(0.9, 0.999))
    s1 = torch.as_tensor(np.ascontiguousarray(left), dtype=dtype, device=device)
    s2 = torch.as_tensor(np.ascontiguousarray(right), dtype=dtype, device=device)
    y = torch.as_tensor(y_np, dtype=torch.long, device=device)
    n = int(y_np.size)
    model.train()
    for step in range(int(steps)):
        if n <= FOLD_FULL_BATCH_AT:
            batches = [np.arange(n)]
        else:
            generator = np.random.Generator(np.random.PCG64(int(seed) + 1 + step))
            order = np.arange(n)
            generator.shuffle(order)
            batches = [order[start : start + FOLD_BATCH] for start in range(0, n, FOLD_BATCH)]
        for batch in batches:
            index = torch.as_tensor(batch, dtype=torch.long, device=device)
            opt.zero_grad()
            loss = _preference_ce(model, s1[index], s2[index], y[index])
            loss.backward()
            opt.step()


def _reinit_last_linear(layer: nn.Linear) -> None:
    layer.reset_parameters()


def _freeze_except_last(model: nn.Module) -> nn.Linear:
    linear = last_linear(model)
    for param in model.parameters():
        param.requires_grad_(False)
    linear.weight.requires_grad_(True)
    if linear.bias is not None:
        linear.bias.requires_grad_(True)
    return linear


def _save_rng() -> tuple[torch.Tensor, object, list[torch.Tensor] | None]:
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return torch.get_rng_state(), np.random.get_state(), cuda_state


def _restore_rng(state: tuple[torch.Tensor, object, list[torch.Tensor] | None]) -> None:
    torch_state, numpy_state, cuda_state = state
    torch.set_rng_state(torch_state)
    np.random.set_state(numpy_state)
    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_state)


def kfold_flip_posterior(
    seg1: np.ndarray,
    seg2: np.ndarray,
    labels: np.ndarray,
    *,
    mode: str,
    n_folds: int = 5,
    seed: int = 0,
    build_model,
    steps: int = FOLD_STEPS_DEFAULT,
    lr: float = FOLD_LR_DEFAULT,
    update_index: int = 0,
    base_model: nn.Module | None = None,
    annotator_ids: np.ndarray | None = None,
    prior: tuple[float, float] | None = None,
) -> FlipPosterior:
    """K-fold ``p_i`` from models that did not train on label ``i``.

    ``mode="full"`` trains ``build_model()`` from a seeded init.
    ``mode="last_layer"`` copies ``base_model``, freezes every parameter except
    the last linear layer, reinitializes that layer, and refits it.
    Global NumPy and Torch generator states are restored before return.
    """
    name = str(mode)
    if name not in {"full", "last_layer"}:
        raise ValueError(f"flap_mode must be full or last_layer, got {mode}")
    if name == "last_layer" and base_model is None:
        raise ValueError("last_layer mode needs base_model")
    y, hard = hard_label_index(labels)
    n = int(y.shape[0])
    fold_all = assign_folds(n, int(n_folds), int(seed))
    fold_id = np.full(n, -1, dtype=np.int64)
    q = np.full(n, np.nan, dtype=np.float64)
    if hard.size:
        fold_id[hard] = fold_all[hard]
    rng_state = _save_rng()
    try:
        if hard.size:
            k_used = int(fold_id[hard].max()) + 1
            left = _as_segments(seg1)
            right = _as_segments(seg2)
            for fold in range(k_used):
                held = hard[fold_id[hard] == fold]
                train = hard[fold_id[hard] != fold]
                fold_seed = int(seed) + 10007 * (int(update_index) + 1) + fold
                torch.manual_seed(fold_seed)
                if name == "full":
                    model = build_model()
                else:
                    model = copy.deepcopy(base_model)
                    layer = _freeze_except_last(model)
                    torch.manual_seed(fold_seed)
                    _reinit_last_linear(layer)
                if train.size == 0:
                    q[held] = 0.5
                    continue
                fit_preference_module(
                    model,
                    left[train],
                    right[train],
                    y[train],
                    steps=int(steps),
                    lr=float(lr),
                    seed=fold_seed,
                )
                dtype, device = _parameter_dtype_device(model)
                s1 = torch.as_tensor(np.ascontiguousarray(left[held]), dtype=dtype, device=device)
                s2 = torch.as_tensor(np.ascontiguousarray(right[held]), dtype=dtype, device=device)
                y_held = torch.as_tensor(y[held].astype(np.int64), dtype=torch.long, device=device)
                q[held] = _heldout_q(model, s1, s2, y_held)
    finally:
        _restore_rng(rng_state)
    if hard.size == 0:
        return FlipPosterior(
            p=np.zeros(n, dtype=np.float64),
            fold_id=fold_id,
            eps=0.0,
            eps_per_label=np.zeros(n, dtype=np.float64),
            q_heldout=q,
        )
    group = None if annotator_ids is None else np.asarray(annotator_ids).reshape(-1)[hard]
    eps, p_hard, eps_hard = em_flip_rate(q[hard], annotator_ids=group, prior=prior)
    p = np.zeros(n, dtype=np.float64)
    eps_per = np.zeros(n, dtype=np.float64)
    p[hard] = p_hard
    eps_per[hard] = eps_hard
    return FlipPosterior(p=p, fold_id=fold_id, eps=float(eps), eps_per_label=eps_per, q_heldout=q)


def linear_quantiles(values: np.ndarray, probs: tuple[float, ...] = (0.1, 0.5, 0.9)) -> np.ndarray:
    """``numpy.quantile`` with the linear method. Empty input is NaN."""
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0:
        return np.full(len(probs), np.nan, dtype=np.float64)
    return np.quantile(array, probs, method="linear")
