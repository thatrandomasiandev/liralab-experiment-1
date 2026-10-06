"""Assemble one primary-gauge 1×ε record from permitted arrays."""

from __future__ import annotations

import math

import numpy as np
import torch

from replica_test1p.epsilon import epsilon_from_logp
from replica_test1p.model import ensemble_mean, models_from_state_dicts
from replica_test1p.search import (
    _episode_sums,
    population_std,
    random_member,
    reference_pack,
    reported_chi_mag,
    reported_chi_tau,
    search_objective,
)
from replica_test1p.spec import MIN_EPISODES, OBJECTIVE_MAG, OBJECTIVE_TAU

_CHECKPOINT_KEYS = (
    "0.weight",
    "0.bias",
    "2.weight",
    "2.bias",
    "4.weight",
    "4.bias",
    "6.weight",
    "6.bias",
)


def configure_torch(device: torch.device) -> None:
    if device.type == "mps":
        raise RuntimeError("refusing device mps")
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.set_float32_matmul_precision("highest")
        except AttributeError:
            pass


def _empty_random() -> dict[str, float | None]:
    return {
        "alpha": None,
        "likelihood_drop": None,
        "chi_tau": None,
        "chi_mag": None,
        "xi_norm": None,
        "perturbation_norm": None,
        "cap_reached": None,
    }


def _record(
    *,
    incomplete: bool,
    reason: str | None,
    epsilon: float | None,
    chi_tau: float | None,
    chi_mag: float | None,
    random_member_record: dict[str, float | None],
    selected_restart_tau: int | None = None,
    selected_restart_mag: int | None = None,
) -> dict:
    return {
        "incomplete": incomplete,
        "incomplete_reason": reason,
        "epsilon": epsilon,
        "chi_tau": chi_tau,
        "chi_mag": chi_mag,
        "random_member": random_member_record,
        "selected_restart_tau": selected_restart_tau,
        "selected_restart_mag": selected_restart_mag,
    }


def sigma_v_reference(
    state_dicts: list[dict[str, torch.Tensor]],
    sa_flat: np.ndarray,
    episode_starts: np.ndarray,
    episode_lengths: np.ndarray,
    device: torch.device,
) -> float:
    """σ(v(r̂)) on one score archive.

    r̂ is the mean of the three frozen members' per-step outputs. Episode
    return is the sum of those outputs over that episode's rows in
    ``sa_flat``, and σ(v) = sqrt(mean((v − mean v)²)), dividing by n.
    """
    models = models_from_state_dicts(state_dicts, device)
    sa = torch.as_tensor(np.asarray(sa_flat), dtype=torch.float32, device=device)
    starts, lengths = _as_index(episode_starts, episode_lengths, device)
    with torch.no_grad():
        per_step = ensemble_mean(models, sa)
        episode_returns = _episode_sums(per_step, starts, lengths)
        sigma = population_std(episode_returns)
    return float(sigma)


def archive_problem(
    sa: np.ndarray,
    starts: np.ndarray,
    lengths: np.ndarray,
    n_episodes: np.ndarray | int,
) -> str | None:
    """Return a reason string when the archive cannot be indexed, else None."""
    flat = np.asarray(sa)
    start = np.asarray(starts).reshape(-1)
    length = np.asarray(lengths).reshape(-1)
    count_arr = np.asarray(n_episodes).reshape(-1)
    if flat.ndim != 2 or count_arr.size != 1:
        return "archive_index_mismatch"
    count = int(count_arr[0])
    if count != int(start.shape[0]) or count != int(length.shape[0]):
        return "archive_index_mismatch"
    if count < MIN_EPISODES:
        return "n_episodes<5"
    if np.any(length < 0) or np.any(start < 0):
        return "archive_index_mismatch"
    length64 = length.astype(np.int64, copy=False)
    start64 = start.astype(np.int64, copy=False)
    if int(length64.sum()) != int(flat.shape[0]):
        return "archive_index_mismatch"
    expected = np.zeros(count, dtype=np.int64)
    if count > 1:
        expected[1:] = np.cumsum(length64[:-1])
    if not np.array_equal(start64, expected):
        return "archive_index_mismatch"
    if not np.isfinite(flat).all():
        return "nonfinite_input"
    return None


def _checkpoint_problem(state_dicts: list[dict[str, torch.Tensor]]) -> str | None:
    if len(state_dicts) != 3:
        return "checkpoint_mismatch"
    in_features = None
    for state in state_dicts:
        if any(key not in state for key in _CHECKPOINT_KEYS):
            return "checkpoint_mismatch"
        weight = state["0.weight"]
        if weight.ndim != 2 or int(weight.shape[0]) != 256:
            return "checkpoint_mismatch"
        if in_features is None:
            in_features = int(weight.shape[1])
        elif int(weight.shape[1]) != in_features:
            return "checkpoint_mismatch"
    return None


def _valid_pairs(
    seg1: np.ndarray,
    seg2: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | str:
    left = np.asarray(seg1)
    right = np.asarray(seg2)
    raw = np.asarray(labels, dtype=np.float64).reshape(-1)
    if left.ndim != 3 or left.shape != right.shape or raw.shape[0] != left.shape[0]:
        return "preference_shape"
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        return "nonfinite_input"
    keep = np.isfinite(raw) & ((raw == 0.0) | (raw == 1.0))
    if int(keep.sum()) == 0:
        return "no_valid_pairs"
    chosen = raw[keep].astype(np.int64)
    return left[keep].astype(np.float32, copy=False), right[keep].astype(np.float32, copy=False), chosen


def _as_index(starts: np.ndarray, lengths: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.as_tensor(np.asarray(starts).reshape(-1), dtype=torch.long, device=device),
        torch.as_tensor(np.asarray(lengths).reshape(-1), dtype=torch.long, device=device),
    )


def compute_gauge(
    *,
    state_dicts: list[dict[str, torch.Tensor]],
    seg1: np.ndarray,
    seg2: np.ndarray,
    labels: np.ndarray,
    fit_sa: np.ndarray,
    fit_starts: np.ndarray,
    fit_lengths: np.ndarray,
    fit_n: np.ndarray | int,
    score_sa: np.ndarray,
    score_starts: np.ndarray,
    score_lengths: np.ndarray,
    score_n: np.ndarray | int,
    seed: int,
    bias1: bool,
    device: torch.device,
) -> dict:
    """χ_τ, χ_mag, and one random member at primary gauge, 1×ε."""
    configure_torch(device)
    fit_reason = archive_problem(fit_sa, fit_starts, fit_lengths, fit_n)
    score_reason = archive_problem(score_sa, score_starts, score_lengths, score_n)
    if fit_reason or score_reason:
        return _record(
            incomplete=True,
            reason=fit_reason or score_reason,
            epsilon=None,
            chi_tau=None,
            chi_mag=None,
            random_member_record=_empty_random(),
        )
    pairs = _valid_pairs(seg1, seg2, labels)
    if isinstance(pairs, str):
        return _record(
            incomplete=True,
            reason=pairs,
            epsilon=None,
            chi_tau=None,
            chi_mag=None,
            random_member_record=_empty_random(),
        )
    seg1_v, seg2_v, y_np = pairs
    checkpoint_reason = _checkpoint_problem(state_dicts)
    if checkpoint_reason:
        return _record(
            incomplete=True,
            reason=checkpoint_reason,
            epsilon=None,
            chi_tau=None,
            chi_mag=None,
            random_member_record=_empty_random(),
        )
    in_features = int(state_dicts[0]["0.weight"].shape[1])
    if int(seg1_v.shape[-1]) != in_features or int(np.asarray(fit_sa).shape[1]) != in_features:
        return _record(
            incomplete=True,
            reason="input_dim_mismatch",
            epsilon=None,
            chi_tau=None,
            chi_mag=None,
            random_member_record=_empty_random(),
        )
    if int(np.asarray(score_sa).shape[1]) != in_features:
        return _record(
            incomplete=True,
            reason="input_dim_mismatch",
            epsilon=None,
            chi_tau=None,
            chi_mag=None,
            random_member_record=_empty_random(),
        )

    frozen = [
        {key: value.detach().cpu().float().clone() for key, value in state.items()}
        for state in state_dicts
    ]
    seg1_t = torch.as_tensor(seg1_v, dtype=torch.float32, device=device)
    seg2_t = torch.as_tensor(seg2_v, dtype=torch.float32, device=device)
    labels_t = torch.as_tensor(y_np, dtype=torch.long, device=device)
    fit_sa_t = torch.as_tensor(np.asarray(fit_sa), dtype=torch.float32, device=device)
    score_sa_t = torch.as_tensor(np.asarray(score_sa), dtype=torch.float32, device=device)
    fit_starts_t, fit_lengths_t = _as_index(fit_starts, fit_lengths, device)
    score_starts_t, score_lengths_t = _as_index(score_starts, score_lengths, device)
    n_pairs = int(labels_t.shape[0])

    reference = models_from_state_dicts(frozen, device)
    logp, baseline, v_ref_fit, v_ref_score = reference_pack(
        reference,
        seg1_t,
        seg2_t,
        labels_t,
        fit_sa_t,
        fit_starts_t,
        fit_lengths_t,
        score_sa_t,
        score_starts_t,
        score_lengths_t,
    )
    del reference
    if not np.isfinite(logp).all() or not math.isfinite(baseline):
        return _record(
            incomplete=True,
            reason="nonfinite_likelihood",
            epsilon=None,
            chi_tau=None,
            chi_mag=None,
            random_member_record=_empty_random(),
        )
    epsilon = epsilon_from_logp(logp)
    if not math.isfinite(epsilon):
        return _record(
            incomplete=True,
            reason="nonfinite_epsilon",
            epsilon=None,
            chi_tau=None,
            chi_mag=None,
            random_member_record=_empty_random(),
        )

    shared = dict(
        train_seed=int(seed),
        bias1=bool(bias1),
        eps_scale=float(epsilon),
        baseline=float(baseline),
        n_pairs=n_pairs,
        seg1=seg1_t,
        seg2=seg2_t,
        labels=labels_t,
        fit_sa=fit_sa_t,
        fit_starts=fit_starts_t,
        fit_lengths=fit_lengths_t,
        v_ref_fit=v_ref_fit,
        score_sa=score_sa_t,
        score_starts=score_starts_t,
        score_lengths=score_lengths_t,
        v_ref_score=v_ref_score,
    )
    tau_rows = search_objective(frozen, device, objective_id=OBJECTIVE_TAU, **shared)
    mag_rows = search_objective(frozen, device, objective_id=OBJECTIVE_MAG, **shared)
    tau_index, chi_tau = reported_chi_tau(tau_rows)
    mag_index, chi_mag = reported_chi_mag(mag_rows)
    member = random_member(
        frozen,
        device,
        train_seed=int(seed),
        bias1=bool(bias1),
        epsilon=float(epsilon),
        baseline=float(baseline),
        seg1=seg1_t,
        seg2=seg2_t,
        labels=labels_t,
        score_sa=score_sa_t,
        score_starts=score_starts_t,
        score_lengths=score_lengths_t,
        v_ref_score=v_ref_score,
    )
    reasons: list[str] = []
    if chi_tau is None:
        reasons.append("chi_tau_undefined")
    if chi_mag is None:
        reasons.append("chi_mag_undefined")
    if member["chi_tau"] is None or member["chi_mag"] is None or member["likelihood_drop"] is None:
        reasons.append("random_member_undefined")
    return _record(
        incomplete=bool(reasons),
        reason=";".join(reasons) if reasons else None,
        epsilon=float(epsilon),
        chi_tau=chi_tau,
        chi_mag=chi_mag,
        random_member_record=member,
        selected_restart_tau=tau_index,
        selected_restart_mag=mag_index,
    )
