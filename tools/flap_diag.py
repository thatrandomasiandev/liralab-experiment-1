#!/usr/bin/env python3
"""Post-hoc diagnostic of the failed FLAP replay. Exploratory.

Imports ``nsd.flap`` and ``tools/flap_replay.py`` and does not modify them.
Does not write ``PLAN.md``, ``REPORT.md``, or any phase-2 path. The P5
verdict stays the one in ``results/flap_replay/REPORT.md``.

CPU use is capped at four threads. Archive rewards are used only as the
scoring target. ``r_seg1`` and ``r_seg2`` are used only to mark true flips.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"

import numpy as np
import torch
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nsd.flap import (  # noqa: E402
    ALPHA_DEFAULT,
    SIGN,
    Z_DEFAULT,
    MemberInfluence,
    assemble,
    b_max_of,
    forward_reward,
    gauss_newton,
    hard_label_index,
    lambda_from_rule,
    last_layer_grad,
    linear_quantiles,
    oriented_delta,
    segment_sums_and_grads,
    stored_label_prob,
)

_REPLAY_SPEC = importlib.util.spec_from_file_location("flap_replay", ROOT / "tools" / "flap_replay.py")
replay = importlib.util.module_from_spec(_REPLAY_SPEC)
sys.modules["flap_replay"] = replay
_REPLAY_SPEC.loader.exec_module(replay)

LABEL = "EXPLORATORY"
THREADS = 4
BATCH = 4096
QUANTILES = (0.1, 0.5, 0.9)
TRUE_MISTAKE_RATE = 0.2
DAMP_FACTORS = (10, 100, 1000)
Q_VAR_FLOORS = (0.01, 0.05)
NOT_EVIDENCE = "not evidence; cannot be confirmed on these runs."
SATURATION_FRAC = 0.5
RANK_FRAC = 0.5
RANK_COND = 1e8
AUROC_DETECT = 0.55
TRACK_DROP = 0.15
LEVEL_RATIO = 5.0
REPLAY_ATOL = 1e-5
SHARD_DIR = Path("/tmp/flap_diag_shards")
ABLATION_KEYS = ("rhat_plus_correction", "rhat_minus_bernstein", "rhat_minus_z_sigma")
METHOD_KEYS = ("rhat", "bernstein_cs", "normal_z", "zhu")
MAG_KEYS = (
    "mean_abs_rhat",
    "mean_rhat",
    "mean_abs_correction",
    "mean_signed_correction",
    "mean_bernstein_width",
    "mean_z_sigma",
    "mean_zhu",
    "mean_hinv",
)


def limit_threads() -> None:
    torch.set_num_threads(THREADS)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def assert_diagnostic_path(path: Path) -> None:
    replay.assert_allowed(path)
    text = str(path)
    if "PLAN.md" in text or text.endswith("REPORT.md"):
        raise RuntimeError(f"refusing a locked replay file: {path}")


def load_replay_module():
    return replay


def q_variance(q: np.ndarray, floor: float | None = None) -> np.ndarray:
    prob = np.asarray(q, dtype=np.float64).reshape(-1)
    scale = prob * (1.0 - prob)
    if floor is not None:
        scale = np.maximum(scale, float(floor))
    return scale


def curvature_matrix(delta: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Symmetrized ``Σ w_i Δ_i Δ_iᵀ``. ``w = q(1-q)`` is the Gauss–Newton weight."""
    diff = np.asarray(delta, dtype=np.float64)
    scale = np.asarray(weights, dtype=np.float64).reshape(-1)
    if diff.ndim != 2 or scale.shape[0] != diff.shape[0]:
        raise ValueError("weights must align with delta")
    h0 = (diff.T * scale) @ diff
    return 0.5 * (h0 + h0.T)


def assemble_from_h0(
    h0: np.ndarray,
    delta: np.ndarray,
    p: np.ndarray,
    lam: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``assemble`` after ``H_0`` is already built. Used when ``q(1-q)`` is floored."""
    diff = np.asarray(delta, dtype=np.float64)
    flip = np.asarray(p, dtype=np.float64).reshape(-1)
    dim = int(diff.shape[1])
    h = np.asarray(h0, dtype=np.float64) + float(lam) * np.eye(dim, dtype=np.float64)
    h = 0.5 * (h + h.T)
    if np.all(flip == 0.0):
        return h, np.zeros(dim, dtype=np.float64), np.zeros((dim, dim), dtype=np.float64)
    rhs = (flip[:, None] * (SIGN * diff)).sum(axis=0)
    v = np.linalg.solve(h, rhs)
    scale = flip * (1.0 - flip)
    a = (diff.T * scale) @ diff
    a = 0.5 * (a + a.T)
    solved = np.linalg.solve(h, a)
    m = np.linalg.solve(h, solved.T).T
    return h, v, 0.5 * (m + m.T)


def eigenvalue_summary(matrix: np.ndarray) -> dict:
    mat = np.asarray(matrix, dtype=np.float64)
    mat = 0.5 * (mat + mat.T)
    ev = np.linalg.eigvalsh(mat)
    ev_max = float(ev[-1])
    ev_min = float(ev[0])
    n_eig = int(ev.size)
    n_nonpositive = int(np.count_nonzero(ev <= 0.0))
    if ev_max > 0.0:
        n_below = int(np.count_nonzero(ev < (1e-6 * ev_max)))
    else:
        n_below = n_eig
    cond = None
    if ev_min > 0.0 and ev_max > 0.0 and math.isfinite(ev_min) and math.isfinite(ev_max):
        cond = float(ev_max / ev_min)
    return {
        "min": ev_min,
        "max": ev_max,
        "n_below_1e-6_max": n_below,
        "n_eigenvalues": n_eig,
        "frac_below_1e-6_max": float(n_below / n_eig) if n_eig else None,
        "n_nonpositive": n_nonpositive,
        "condition_number": cond,
    }


def quantile_block(values: np.ndarray) -> dict:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = array[np.isfinite(array)]
    chosen = linear_quantiles(finite, QUANTILES)
    if finite.size == 0:
        return {"min": None, "q10": None, "q50": None, "q90": None, "max": None, "n": 0}
    return {
        "min": float(np.min(finite)),
        "q10": float(chosen[0]),
        "q50": float(chosen[1]),
        "q90": float(chosen[2]),
        "max": float(np.max(finite)),
        "n": int(finite.size),
    }


def training_accuracy(s0: np.ndarray, s1: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Strict preference for the stored label. Equal segment sums count as wrong."""
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    left = np.asarray(s0, dtype=np.float64).reshape(-1)
    right = np.asarray(s1, dtype=np.float64).reshape(-1)
    prefer_second = y == 1.0
    correct = np.where(prefer_second, right > left, left > right)
    ties = left == right
    return float(np.mean(correct)), float(np.mean(ties))


def saturation_block(q: np.ndarray, s0: np.ndarray, s1: np.ndarray, labels: np.ndarray) -> dict:
    prob = np.asarray(q, dtype=np.float64).reshape(-1)
    var = q_variance(prob)
    accuracy, tie_fraction = training_accuracy(s0, s1, labels)
    return {
        "n": int(prob.size),
        "train_accuracy": accuracy,
        "tie_fraction": tie_fraction,
        "q_quantiles": quantile_block(prob),
        "frac_q_var_below_1e-3": float(np.mean(var < 1e-3)),
        "frac_q_var_below_1e-2": float(np.mean(var < 1e-2)),
    }


def auroc(scores: np.ndarray, positive: np.ndarray) -> float | None:
    """Mann–Whitney AUROC. Average ranks handle tied scores. Empty class is null."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(positive, dtype=bool).reshape(-1)
    if s.shape != y.shape:
        raise ValueError("scores and labels must share a length")
    mask = np.isfinite(s)
    s = s[mask]
    y = y[mask]
    n_pos = int(np.count_nonzero(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(s, method="average")
    sum_pos = float(ranks[y].sum())
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def true_flip_mask(stored: np.ndarray, r_seg1: np.ndarray, r_seg2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Non-tied finite pairs. Label 1 iff segment 2 has the larger return.

    Ties are not a rational preference, so they are left out of the mask.
    The returns are diagnosis truth only.
    """
    y = np.asarray(stored, dtype=np.float64).reshape(-1)
    left = np.asarray(r_seg1, dtype=np.float64).reshape(-1)
    right = np.asarray(r_seg2, dtype=np.float64).reshape(-1)
    if left.shape != y.shape or right.shape != y.shape:
        raise ValueError("stored labels and segment returns must share a length")
    finite = np.isfinite(left) & np.isfinite(right) & np.isfinite(y)
    nontie = left != right
    keep = finite & nontie
    rational = np.zeros(y.shape[0], dtype=np.int64)
    rational[keep] = np.where(left[keep] < right[keep], 1, 0)
    stored_hard = np.zeros(y.shape[0], dtype=np.int64)
    stored_hard[keep] = np.rint(y[keep]).astype(np.int64)
    flip = np.zeros(y.shape[0], dtype=bool)
    flip[keep] = stored_hard[keep] != rational[keep]
    return keep, flip


def buffer_rows(seg1: np.ndarray, seg2: np.ndarray, index: np.ndarray) -> np.ndarray:
    left = np.asarray(seg1)[index]
    right = np.asarray(seg2)[index]
    if left.ndim == 2:
        left = left[:, None, :]
        right = right[:, None, :]
    width = left.shape[-1]
    return np.ascontiguousarray(
        np.concatenate([left.reshape(-1, width), right.reshape(-1, width)], axis=0)
    )


def blank_influence(state: MemberInfluence, h, v, m, b_max: float) -> MemberInfluence:
    return MemberInfluence(
        H=np.asarray(h, dtype=np.float64),
        v=np.asarray(v, dtype=np.float64),
        M=np.asarray(m, dtype=np.float64),
        M_sandwich=np.zeros_like(np.asarray(h, dtype=np.float64)),
        B_max=float(b_max),
    )


def variant_states(delta: np.ndarray, q: np.ndarray, p: np.ndarray, lam: float, baseline: MemberInfluence) -> dict:
    """Baseline object is the replay fit. Sweeps rebuild ``H`` around the same ``λ`` and ``p``."""
    out = {"baseline": baseline}
    for factor in DAMP_FACTORS:
        h, v, m = assemble(delta, q, p, float(lam) * float(factor))
        out[f"damp_x{factor}"] = blank_influence(baseline, h, v, m, b_max_of(delta, p, h))
    for floor in Q_VAR_FLOORS:
        h0 = curvature_matrix(delta, q_variance(q, floor))
        h, v, m = assemble_from_h0(h0, delta, p, float(lam))
        key = f"floor_{floor:.2f}"
        out[key] = blank_influence(baseline, h, v, m, b_max_of(delta, p, h))
    return out


def _add(total, value):
    if total is None:
        return value
    return total + value


def _quadratic(grad: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """``gᵀ M g`` per row. GEMM, same value as ``nsd.flap.quadratic_form``."""
    mat = np.asarray(matrix, dtype=np.float64)
    return np.einsum("ij,ij->i", grad @ mat, grad)


def _width_and_norm(grad: np.ndarray, state: MemberInfluence) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bernstein width, ``||g||_{H^{-1}}``, and ``gᵀ M g``. One solve, one GEMM."""
    solved = np.linalg.solve(np.asarray(state.H, dtype=np.float64), grad.T).T
    hinv = np.sqrt(np.maximum(np.einsum("ij,ij->i", grad, solved), 0.0))
    sigma2 = np.maximum(_quadratic(grad, state.M), 0.0)
    ell = float(math.log(1.0 / ALPHA_DEFAULT))
    half = hinv * float(state.B_max) * ell / 3.0
    width = half + np.sqrt(half * half + 2.0 * sigma2 * ell)
    return width, hinv, sigma2


def reduce_members(rewards_and_grads, states: list) -> dict[str, np.ndarray]:
    """Ensemble means. Formulas match ``tools/flap_replay.py`` ``score_rows``."""
    if len(rewards_and_grads) != len(states) or not states:
        raise ValueError("each member needs a reward, a gradient, and a state")
    sum_r = sum_shift = sum_width = sum_z = sum_zhu = sum_hinv = None
    for (reward, grad), state in zip(rewards_and_grads, states):
        shift = grad @ np.asarray(state.v, dtype=np.float64)
        width, hinv, sigma2 = _width_and_norm(grad, state)
        z_sigma = float(Z_DEFAULT) * np.sqrt(sigma2)
        zhu = float(Z_DEFAULT) * hinv
        sum_r = _add(sum_r, reward)
        sum_shift = _add(sum_shift, shift)
        sum_width = _add(sum_width, width)
        sum_z = _add(sum_z, z_sigma)
        sum_zhu = _add(sum_zhu, zhu)
        sum_hinv = _add(sum_hinv, hinv)
    scale = float(len(states))
    rhat = sum_r / scale
    correction = sum_shift / scale
    width = sum_width / scale
    z_sigma = sum_z / scale
    return {
        "rhat": rhat,
        "correction": correction,
        "bernstein_width": width,
        "z_sigma": z_sigma,
        "zhu": sum_zhu / scale,
        "hinv": sum_hinv / scale,
        "bernstein_cs": rhat + correction - width,
        "normal_z": rhat + correction - z_sigma,
        "zhu_reward": rhat - (sum_zhu / scale),
        "rhat_plus_correction": rhat + correction,
        "rhat_minus_bernstein": rhat - width,
        "rhat_minus_z_sigma": rhat - z_sigma,
    }


def member_features(models, block: np.ndarray):
    return [(forward_reward(model, block), last_layer_grad(model, block)) for model in models]


def member_grads(models, block: np.ndarray):
    return [last_layer_grad(model, block) for model in models]


def score_matrix(models, states_by_variant: dict[str, list], sa: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    rows = np.asarray(sa)
    n = int(rows.shape[0])
    names = list(states_by_variant)
    store = {
        name: {key: np.empty(n, dtype=np.float64) for key in (
            "rhat", "correction", "bernstein_width", "z_sigma", "zhu", "hinv",
            "bernstein_cs", "normal_z", "zhu_reward",
            "rhat_plus_correction", "rhat_minus_bernstein", "rhat_minus_z_sigma",
        )}
        for name in names
    }
    for start in range(0, n, BATCH):
        stop = min(n, start + BATCH)
        features = member_features(models, rows[start:stop])
        for name in names:
            reduced = reduce_members(features, states_by_variant[name])
            for key, value in reduced.items():
                store[name][key][start:stop] = value
    return store


def mean_hinv(models, states_by_variant: dict[str, list], rows: np.ndarray) -> dict[str, float | None]:
    data = np.asarray(rows)
    n = int(data.shape[0])
    if n == 0:
        return {name: None for name in states_by_variant}
    totals = {name: 0.0 for name in states_by_variant}
    for start in range(0, n, BATCH):
        stop = min(n, start + BATCH)
        grads = member_grads(models, data[start:stop])
        scale = float(len(grads))
        for name, states in states_by_variant.items():
            acc = None
            for grad, state in zip(grads, states):
                solved = np.linalg.solve(np.asarray(state.H, dtype=np.float64), grad.T).T
                hinv = np.sqrt(np.maximum(np.einsum("ij,ij->i", grad, solved), 0.0))
                acc = hinv if acc is None else acc + hinv
            totals[name] += float(np.sum(acc / scale))
    return {name: totals[name] / float(n) for name in totals}


def _std(values: np.ndarray) -> float | None:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    if array.size < 2:
        return None
    return float(np.std(array, ddof=0))


def archive_report(scored: dict[str, dict[str, np.ndarray]], truth: np.ndarray, starts, lengths) -> dict:
    true_seg = replay.segment_sums(truth, starts, lengths)
    reports = {}
    for name, series in scored.items():
        def seg(key, _series=series):
            return replay.segment_sums(_series[key], starts, lengths)

        step_abs_r = np.abs(series["rhat"])
        reports[name] = {
            "mean_abs_rhat": float(np.mean(step_abs_r)),
            "mean_rhat": float(np.mean(series["rhat"])),
            "mean_abs_correction": float(np.mean(np.abs(series["correction"]))),
            "mean_signed_correction": float(np.mean(series["correction"])),
            "mean_bernstein_width": float(np.mean(series["bernstein_width"])),
            "mean_z_sigma": float(np.mean(series["z_sigma"])),
            "mean_zhu": float(np.mean(series["zhu"])),
            "mean_hinv": float(np.mean(series["hinv"])),
            "mean_episode_return_rhat": replay.mean_finite(replay.episode_returns(series["rhat"], starts, lengths)),
            "mean_episode_return_bernstein": replay.mean_finite(
                replay.episode_returns(series["bernstein_cs"], starts, lengths)
            ),
            "segment_std": {
                "rhat": _std(seg("rhat")),
                "correction": _std(seg("correction")),
                "bernstein_width": _std(seg("bernstein_width")),
                "z_sigma": _std(seg("z_sigma")),
                "zhu": _std(seg("zhu")),
            },
            "spearman": {
                "rhat": replay.spearman(true_seg, seg("rhat")),
                "bernstein_cs": replay.spearman(true_seg, seg("bernstein_cs")),
                "normal_z": replay.spearman(true_seg, seg("normal_z")),
                "zhu": replay.spearman(true_seg, seg("zhu_reward")),
                "rhat_plus_correction": replay.spearman(true_seg, seg("rhat_plus_correction")),
                "rhat_minus_bernstein": replay.spearman(true_seg, seg("rhat_minus_bernstein")),
                "rhat_minus_z_sigma": replay.spearman(true_seg, seg("rhat_minus_z_sigma")),
            },
        }
    return reports


def ratios_from_means(means: dict) -> dict:
    denom = means.get("mean_abs_rhat")
    keys = {
        "correction": "mean_abs_correction",
        "signed_correction": "mean_signed_correction",
        "bernstein_width": "mean_bernstein_width",
        "z_sigma": "mean_z_sigma",
        "zhu": "mean_zhu",
        "hinv_archive": "mean_hinv",
    }
    out = {}
    for name, source in keys.items():
        value = means.get(source)
        if denom is None or value is None or not denom:
            out[name] = None
        else:
            out[name] = float(value) / float(denom)
    buffer = means.get("mean_hinv_buffer")
    archive = means.get("mean_hinv")
    if denom is None or buffer is None or not denom:
        out["hinv_buffer"] = None
    else:
        out["hinv_buffer"] = float(buffer) / float(denom)
    if buffer is None or archive is None or not buffer:
        out["hinv_archive_over_buffer"] = None
    else:
        out["hinv_archive_over_buffer"] = float(archive) / float(buffer)
    return out


def _weighted_mean(archives: list[dict], variant: str, key: str) -> float | None:
    num = 0.0
    den = 0
    for archive in archives:
        value = archive[variant][key]
        if value is None or not math.isfinite(float(value)):
            continue
        weight = int(archive["n_steps"])
        num += float(value) * weight
        den += weight
    if den == 0:
        return None
    return float(num / den)


def _spearman_mean(archives: list[dict], variant: str, key: str) -> float | None:
    return replay.mean_finite([archive[variant]["spearman"][key] for archive in archives])


def _std_mean(archives: list[dict], variant: str, key: str) -> float | None:
    return replay.mean_finite([archive[variant]["segment_std"][key] for archive in archives])


def seed_variant_summary(archives: list[dict], variant: str, buffer_hinv: float | None) -> dict:
    means = {key: _weighted_mean(archives, variant, key) for key in MAG_KEYS}
    means["mean_hinv_buffer"] = buffer_hinv
    means["mean_episode_return_rhat"] = replay.mean_finite(
        [archive[variant]["mean_episode_return_rhat"] for archive in archives]
    )
    means["mean_episode_return_bernstein"] = replay.mean_finite(
        [archive[variant]["mean_episode_return_bernstein"] for archive in archives]
    )
    means["segment_std"] = {
        key: _std_mean(archives, variant, key)
        for key in ("rhat", "correction", "bernstein_width", "z_sigma", "zhu")
    }
    spearman = {
        key: _spearman_mean(archives, variant, key)
        for key in METHOD_KEYS + ABLATION_KEYS
    }
    summary = {
        "reduction": "step-weighted mean of archive step-means; unweighted mean of archive Spearmans",
        **means,
        "ratio_to_mean_abs_rhat": ratios_from_means(means),
        "spearman": spearman,
    }
    return summary


def mean_over(records: list[dict], path: tuple[str, ...]) -> float | None:
    values = []
    for record in records:
        cursor = record
        missing = False
        for key in path:
            if not isinstance(cursor, dict) or key not in cursor:
                missing = True
                break
            cursor = cursor[key]
        if missing or cursor is None:
            continue
        number = float(cursor)
        if math.isfinite(number):
            values.append(number)
    if not values:
        return None
    return float(np.mean(values))


def spread(records: list[dict], path: tuple[str, ...]) -> dict:
    values = []
    for record in records:
        cursor = record
        ok = True
        for key in path:
            if not isinstance(cursor, dict) or key not in cursor:
                ok = False
                break
            cursor = cursor[key]
        if ok and cursor is not None and math.isfinite(float(cursor)):
            values.append(float(cursor))
    if not values:
        return {"mean": None, "min": None, "max": None, "n": 0}
    return {"mean": float(np.mean(values)), "min": float(np.min(values)), "max": float(np.max(values)), "n": len(values)}


def member_mean(seed: dict, key: str, block: str | None = None) -> float | None:
    values = []
    for member in seed["members"]:
        cursor = member if block is None else member[block]
        value = cursor[key] if block is not None else member[key]
        if value is None or not math.isfinite(float(value)):
            continue
        values.append(float(value))
    if not values:
        return None
    return float(np.mean(values))


def collate(seed_records: list[dict]) -> dict[str, dict]:
    seeds = [int(record["seed"]) for record in seed_records]
    order = sorted(seed_records, key=lambda record: int(record["seed"]))

    def seed_sat(record):
        return {
            "train_accuracy": member_mean(record, "train_accuracy"),
            "tie_fraction": member_mean(record, "tie_fraction"),
            "frac_q_var_below_1e-3": member_mean(record, "frac_q_var_below_1e-3"),
            "frac_q_var_below_1e-2": member_mean(record, "frac_q_var_below_1e-2"),
            "q50": member_mean(record, "q50"),
        }

    sat_rows = []
    curv_rows = []
    flip_rows = []
    mag_rows = []
    abl_rows = []
    sens_rows = []
    for record in order:
        for member in record["members"]:
            member["q50"] = member["q_quantiles"]["q50"]
        sat = seed_sat(record)
        sat_rows.append(
            {
                "seed": record["seed"],
                **sat,
                "members": [
                    {
                        "member": member["member"],
                        "n": member["n"],
                        "train_accuracy": member["train_accuracy"],
                        "tie_fraction": member["tie_fraction"],
                        "q_quantiles": member["q_quantiles"],
                        "frac_q_var_below_1e-3": member["frac_q_var_below_1e-3"],
                        "frac_q_var_below_1e-2": member["frac_q_var_below_1e-2"],
                    }
                    for member in record["members"]
                ],
            }
        )
        curv_rows.append(
            {
                "seed": record["seed"],
                "d": record["d"],
                "n_labels": record["n_labels"],
                "lambda": member_mean(record, "lambda"),
                "b_max": member_mean(record, "b_max"),
                "h0_frac_below": member_mean(record, "frac_below_1e-6_max", "h0"),
                "h_frac_below": member_mean(record, "frac_below_1e-6_max", "h"),
                "h0_condition": member_mean(record, "condition_number", "h0"),
                "h_condition": member_mean(record, "condition_number", "h"),
                "h0_min": member_mean(record, "min", "h0"),
                "h0_max": member_mean(record, "max", "h0"),
                "h_min": member_mean(record, "min", "h"),
                "h_max": member_mean(record, "max", "h"),
                "members": [
                    {
                        "member": member["member"],
                        "d": member["d"],
                        "n": member["n"],
                        "lambda": member["lambda"],
                        "b_max": member["b_max"],
                        "h0": member["h0"],
                        "h": member["h"],
                        "rebuild_max_abs": member["rebuild_max_abs"],
                    }
                    for member in record["members"]
                ],
            }
        )
        flip_rows.append(
            {
                "seed": record["seed"],
                "eps_hat": record["eps_hat"],
                "true_rate": TRUE_MISTAKE_RATE,
                "eps_hat_minus_true_rate": (
                    None if record["eps_hat"] is None else float(record["eps_hat"]) - TRUE_MISTAKE_RATE
                ),
                "p_quantiles": record["p_quantiles"],
                "auroc": record["auroc"],
                "n_scored_pairs": record["n_scored_pairs"],
                "n_flips": record["n_flips"],
                "n_ties_dropped": record["n_ties_dropped"],
                "n_nonfinite_dropped": record["n_nonfinite_dropped"],
                "realized_flip_rate": record["realized_flip_rate"],
                "p_scored": record["p_scored"],
                "flip_scored": record["flip_scored"],
                "shared_across_members": True,
            }
        )
        baseline = record["variants"]["baseline"]
        mag_rows.append({"seed": record["seed"], **baseline, "archives": record["archives_baseline"]})
        abl_rows.append(
            {
                "seed": record["seed"],
                "spearman": baseline["spearman"],
                "per_archive": record["archives_spearman_baseline"],
                "replay_check": record["replay_check"],
                "precompute_fingerprint_match": record["precompute_fingerprint_match"],
            }
        )
        sens_rows.append({"seed": record["seed"], "variants": record["variants"]})

    pooled_scores = np.concatenate([np.asarray(row["p_scored"], dtype=np.float64) for row in flip_rows]) if flip_rows else np.zeros(0)
    pooled_flips = np.concatenate([np.asarray(row["flip_scored"], dtype=bool) for row in flip_rows]) if flip_rows else np.zeros(0, dtype=bool)
    pooled_auroc = auroc(pooled_scores, pooled_flips) if pooled_scores.size else None
    n_pos = int(np.count_nonzero(pooled_flips)) if pooled_flips.size else 0
    n_scored = int(pooled_flips.size)

    sat_mean_frac = spread(sat_rows, ("frac_q_var_below_1e-3",))["mean"]
    curv_h_frac = spread(curv_rows, ("h_frac_below",))["mean"]
    curv_h0_frac = spread(curv_rows, ("h0_frac_below",))["mean"]
    curv_h_cond = spread(curv_rows, ("h_condition",))["mean"]
    curv_h0_cond = spread(curv_rows, ("h0_condition",))["mean"]
    width_ratio = spread(mag_rows, ("ratio_to_mean_abs_rhat", "bernstein_width"))["mean"]
    drops = {}
    rhat_mean = spread(abl_rows, ("spearman", "rhat"))["mean"]
    for key in ABLATION_KEYS:
        value = spread(abl_rows, ("spearman", key))["mean"]
        drops[key] = None if rhat_mean is None or value is None else float(rhat_mean - value)
    tracking_breaks = [key for key, drop in drops.items() if drop is not None and drop >= TRACK_DROP]

    saturation = {
        "label": LABEL,
        "scope": "in-sample q_i of each frozen ensemble member on stored hard labels",
        "seeds": seeds,
        "decision_rule": {
            "frac_q_var_below_1e-3_at_least": SATURATION_FRAC,
            "supported_if": "mean over seeds of the mean over members is at least the cut",
        },
        "per_seed": sat_rows,
        "over_seeds": {
            "train_accuracy": spread(sat_rows, ("train_accuracy",)),
            "frac_q_var_below_1e-3": spread(sat_rows, ("frac_q_var_below_1e-3",)),
            "frac_q_var_below_1e-2": spread(sat_rows, ("frac_q_var_below_1e-2",)),
            "q50": spread(sat_rows, ("q50",)),
        },
        "supported": bool(sat_mean_frac is not None and sat_mean_frac >= SATURATION_FRAC),
    }
    curvature = {
        "label": LABEL,
        "scope": "Gauss-Newton H_0 and damped H used by the replay fit",
        "seeds": seeds,
        "decision_rule": {
            "frac_below_at_least": RANK_FRAC,
            "condition_at_least": RANK_COND,
            "supported_if": "mean over seeds of the mean over members meets either cut",
        },
        "per_seed": curv_rows,
        "over_seeds": {
            "d": spread(curv_rows, ("d",)),
            "n_labels": spread(curv_rows, ("n_labels",)),
            "lambda": spread(curv_rows, ("lambda",)),
            "b_max": spread(curv_rows, ("b_max",)),
            "h0_frac_below": spread(curv_rows, ("h0_frac_below",)),
            "h_frac_below": spread(curv_rows, ("h_frac_below",)),
            "h0_condition": spread(curv_rows, ("h0_condition",)),
            "h_condition": spread(curv_rows, ("h_condition",)),
            "h0_min": spread(curv_rows, ("h0_min",)),
            "h0_max": spread(curv_rows, ("h0_max",)),
            "h_min": spread(curv_rows, ("h_min",)),
            "h_max": spread(curv_rows, ("h_max",)),
        },
        "undamped_supported": bool(
            (curv_h0_frac is not None and curv_h0_frac >= RANK_FRAC)
            or (curv_h0_cond is not None and curv_h0_cond >= RANK_COND)
        ),
        "damped_supported": bool(
            (curv_h_frac is not None and curv_h_frac >= RANK_FRAC)
            or (curv_h_cond is not None and curv_h_cond >= RANK_COND)
        ),
    }
    flip = {
        "label": LABEL,
        "scope": "one K-fold posterior per run, shared by the three members; truth is diagnosis only",
        "seeds": seeds,
        "true_rate": TRUE_MISTAKE_RATE,
        "decision_rule": {
            "detects_if_pooled_auroc_at_least": AUROC_DETECT,
        },
        "per_seed": flip_rows,
        "over_seeds": {
            "eps_hat": spread(flip_rows, ("eps_hat",)),
            "auroc": spread(flip_rows, ("auroc",)),
            "realized_flip_rate": spread(flip_rows, ("realized_flip_rate",)),
            "p_q10": spread([{ "q": row["p_quantiles"]["q10"] } for row in flip_rows], ("q",)),
            "p_q50": spread([{ "q": row["p_quantiles"]["q50"] } for row in flip_rows], ("q",)),
            "p_q90": spread([{ "q": row["p_quantiles"]["q90"] } for row in flip_rows], ("q",)),
        },
        "pooled_auroc": pooled_auroc,
        "pooled_n_scored": n_scored,
        "pooled_n_flips": n_pos,
        "pooled_realized_flip_rate": None if n_scored == 0 else float(n_pos / n_scored),
        "detects_flips": bool(pooled_auroc is not None and pooled_auroc >= AUROC_DETECT),
        "uninformative_p": bool(pooled_auroc is not None and pooled_auroc < AUROC_DETECT),
    }
    magnitudes = {
        "label": LABEL,
        "scope": "post-freeze archive steps; ensemble mean, then the mean over steps",
        "seeds": seeds,
        "decision_rule": {
            "width_dominates_level_if_ratio_at_least": LEVEL_RATIO,
        },
        "per_seed": mag_rows,
        "over_seeds": {
            "mean_abs_rhat": spread(mag_rows, ("mean_abs_rhat",)),
            "mean_rhat": spread(mag_rows, ("mean_rhat",)),
            "mean_abs_correction": spread(mag_rows, ("mean_abs_correction",)),
            "mean_signed_correction": spread(mag_rows, ("mean_signed_correction",)),
            "mean_bernstein_width": spread(mag_rows, ("mean_bernstein_width",)),
            "mean_z_sigma": spread(mag_rows, ("mean_z_sigma",)),
            "mean_zhu": spread(mag_rows, ("mean_zhu",)),
            "mean_hinv": spread(mag_rows, ("mean_hinv",)),
            "mean_hinv_buffer": spread(mag_rows, ("mean_hinv_buffer",)),
            "mean_episode_return_rhat": spread(mag_rows, ("mean_episode_return_rhat",)),
            "mean_episode_return_bernstein": spread(mag_rows, ("mean_episode_return_bernstein",)),
            "ratio_bernstein_width": spread(mag_rows, ("ratio_to_mean_abs_rhat", "bernstein_width")),
            "ratio_correction": spread(mag_rows, ("ratio_to_mean_abs_rhat", "correction")),
            "ratio_z_sigma": spread(mag_rows, ("ratio_to_mean_abs_rhat", "z_sigma")),
            "ratio_zhu": spread(mag_rows, ("ratio_to_mean_abs_rhat", "zhu")),
            "ratio_hinv_archive": spread(mag_rows, ("ratio_to_mean_abs_rhat", "hinv_archive")),
            "ratio_hinv_buffer": spread(mag_rows, ("ratio_to_mean_abs_rhat", "hinv_buffer")),
            "hinv_archive_over_buffer": spread(mag_rows, ("ratio_to_mean_abs_rhat", "hinv_archive_over_buffer")),
            "segment_std_rhat": spread(mag_rows, ("segment_std", "rhat")),
            "segment_std_bernstein_width": spread(mag_rows, ("segment_std", "bernstein_width")),
            "segment_std_z_sigma": spread(mag_rows, ("segment_std", "z_sigma")),
            "segment_std_correction": spread(mag_rows, ("segment_std", "correction")),
            "segment_std_zhu": spread(mag_rows, ("segment_std", "zhu")),
        },
        "width_dominates_level": bool(width_ratio is not None and width_ratio >= LEVEL_RATIO),
    }
    ablation = {
        "label": LABEL,
        "scope": "same per-archive segment Spearman as Q1, then the mean over archives and seeds",
        "seeds": seeds,
        "decision_rule": {
            "drop_from_rhat_at_least": TRACK_DROP,
            "drop_definition": "stoc mean Spearman of r-hat minus the ablation",
        },
        "per_seed": abl_rows,
        "over_seeds": {
            key: spread(abl_rows, ("spearman", key))
            for key in METHOD_KEYS + ABLATION_KEYS
        },
        "drop_from_rhat": drops,
        "tracking_breaks": tracking_breaks,
        "replay_check_ok": all(bool(row["replay_check"]["ok"]) for row in abl_rows) if abl_rows else False,
        "max_replay_abs_delta": max((float(row["replay_check"]["max_abs_delta"]) for row in abl_rows), default=None),
        "precompute_fingerprint_matches": [bool(row["precompute_fingerprint_match"]) for row in abl_rows],
    }
    sensitivity = {
        "label": NOT_EVIDENCE,
        "seeds": seeds,
        "lambda_policy": "baseline trace_frac lambda multiplied for the damping sweep; held fixed when q(1-q) is floored",
        "floor_policy": "floor applies only inside H_0; p and the reward head stay as in the replay",
        "per_seed": [
            {
                "seed": row["seed"],
                "variants": {
                    name: {
                        "mean_abs_rhat": payload["mean_abs_rhat"],
                        "mean_abs_correction": payload["mean_abs_correction"],
                        "mean_bernstein_width": payload["mean_bernstein_width"],
                        "mean_z_sigma": payload["mean_z_sigma"],
                        "mean_zhu": payload["mean_zhu"],
                        "mean_hinv": payload["mean_hinv"],
                        "mean_hinv_buffer": payload["mean_hinv_buffer"],
                        "mean_episode_return_rhat": payload["mean_episode_return_rhat"],
                        "mean_episode_return_bernstein": payload["mean_episode_return_bernstein"],
                        "ratio_to_mean_abs_rhat": payload["ratio_to_mean_abs_rhat"],
                        "spearman": payload["spearman"],
                    }
                    for name, payload in row["variants"].items()
                    if name != "baseline"
                },
            }
            for row in sens_rows
        ],
        "over_seeds": {},
    }
    variant_names = []
    if sens_rows:
        variant_names = [name for name in sens_rows[0]["variants"] if name != "baseline"]
    for name in variant_names:
        sensitivity["over_seeds"][name] = {
            "ratio_bernstein_width": _sens_spread(sens_rows, name, ("ratio_to_mean_abs_rhat", "bernstein_width")),
            "ratio_correction": _sens_spread(sens_rows, name, ("ratio_to_mean_abs_rhat", "correction")),
            "ratio_z_sigma": _sens_spread(sens_rows, name, ("ratio_to_mean_abs_rhat", "z_sigma")),
            "ratio_zhu": _sens_spread(sens_rows, name, ("ratio_to_mean_abs_rhat", "zhu")),
            "ratio_hinv_archive": _sens_spread(sens_rows, name, ("ratio_to_mean_abs_rhat", "hinv_archive")),
            "ratio_hinv_buffer": _sens_spread(sens_rows, name, ("ratio_to_mean_abs_rhat", "hinv_buffer")),
            "hinv_archive_over_buffer": _sens_spread(sens_rows, name, ("ratio_to_mean_abs_rhat", "hinv_archive_over_buffer")),
            "mean_episode_return_bernstein": _sens_spread(sens_rows, name, ("mean_episode_return_bernstein",)),
            "spearman": {
                key: _sens_spread(sens_rows, name, ("spearman", key))
                for key in ("rhat",) + ABLATION_KEYS + ("bernstein_cs", "normal_z", "zhu")
            },
        }
    return {
        "saturation": saturation,
        "curvature": curvature,
        "flip_posteriors": flip,
        "term_magnitudes": magnitudes,
        "term_ablation": ablation,
        "sensitivity": sensitivity,
    }


def _sens_spread(rows: list[dict], variant: str, path: tuple[str, ...]) -> dict:
    lifted = []
    for row in rows:
        lifted.append(row["variants"][variant])
    return spread(lifted, path)


def _names(flags: dict) -> str:
    parts = []
    if flags["cs_bound_level"] or flags["cs_bound_tracking"]:
        parts.append("the CS bound")
    if flags["normal_penalty"]:
        parts.append("the normal penalty")
    if flags["correction"]:
        parts.append("the correction")
    if flags["saturation"]:
        parts.append("saturation")
    if flags["rank_deficiency_damped"]:
        parts.append("rank deficiency of the damped Hessian")
    elif flags["rank_deficiency_undamped"]:
        parts.append("rank deficiency of the undamped Hessian")
    if flags["uninformative_p"]:
        parts.append("uninformative flip posteriors")
    if not parts:
        return "none of the named hypotheses"
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def build_lead(reports: dict[str, dict]) -> list[str]:
    mag = reports["term_magnitudes"]["over_seeds"]
    abl = reports["term_ablation"]
    flip = reports["flip_posteriors"]
    flags = {
        "saturation": reports["saturation"]["supported"],
        "rank_deficiency_damped": reports["curvature"]["damped_supported"],
        "rank_deficiency_undamped": reports["curvature"]["undamped_supported"],
        "uninformative_p": flip["uninformative_p"],
        "cs_bound_level": reports["term_magnitudes"]["width_dominates_level"],
        "cs_bound_tracking": "rhat_minus_bernstein" in abl["tracking_breaks"],
        "normal_penalty": "rhat_minus_z_sigma" in abl["tracking_breaks"],
        "correction": "rhat_plus_correction" in abl["tracking_breaks"],
    }
    drops = abl["drop_from_rhat"]
    finite_drops = {key: value for key, value in drops.items() if value is not None}
    if finite_drops:
        worst = max(finite_drops, key=finite_drops.get)
        worst_text = f"The largest drop from r-hat is {fmt(finite_drops[worst])} on {worst}."
    else:
        worst_text = "No ablation drop is defined."
    detect = (
        "The out-of-sample posteriors detect flips."
        if flip["detects_flips"]
        else "The out-of-sample posteriors do not detect flips."
    )
    silent = []
    if not flags["saturation"]:
        silent.append("saturation")
    if not flags["rank_deficiency_damped"] and not flags["rank_deficiency_undamped"]:
        silent.append("rank deficiency")
    elif not flags["rank_deficiency_damped"]:
        silent.append("rank deficiency of the damped Hessian")
    if not flags["uninformative_p"]:
        silent.append("uninformative flip posteriors")
    if not silent:
        silent_text = "Every named hypothesis fires."
    elif len(silent) == 1:
        silent_text = f"{silent[0]} does not fire."
    elif len(silent) == 2:
        silent_text = f"{silent[0]} and {silent[1]} do not fire."
    else:
        silent_text = ", ".join(silent[:-1]) + ", and " + silent[-1] + " do not fire."
    silent_text = silent_text[0].upper() + silent_text[1:]
    sentence_1 = (
        f"Across these Stoc Mistake runs the mean episode return is {fmt(mag['mean_episode_return_bernstein']['mean'])} "
        f"for bernstein_cs and {fmt(mag['mean_episode_return_rhat']['mean'])} for r-hat: "
        f"the mean Bernstein width is {fmt(mag['ratio_bernstein_width']['mean'])} times the mean absolute r-hat, "
        f"and the mean signed correction is {fmt(mag['mean_signed_correction']['mean'])} per step "
        f"against a mean signed r-hat of {fmt(mag['mean_rhat']['mean'])}."
    )
    sentence_2 = (
        f"The Q1 mean Spearman is {fmt(abl['over_seeds']['rhat']['mean'])} for r-hat, "
        f"{fmt(abl['over_seeds']['rhat_plus_correction']['mean'])} for r-hat plus the correction, "
        f"{fmt(abl['over_seeds']['rhat_minus_bernstein']['mean'])} for r-hat minus the Bernstein width, "
        f"{fmt(abl['over_seeds']['rhat_minus_z_sigma']['mean'])} for r-hat minus z times sigma, "
        f"and {fmt(abl['over_seeds']['bernstein_cs']['mean'])} for the full bernstein_cs reward. "
        f"{worst_text}"
    )
    sentence_3 = (
        f"The pre-set flags that fire are {_names(flags)}. {silent_text} {detect} "
        f"Pooled AUROC is {fmt(flip['pooled_auroc'])} and the mean eps-hat is {fmt(flip['over_seeds']['eps_hat']['mean'])} "
        f"against the nominal mistake rate {fmt(flip['true_rate'])}."
    )
    return [sentence_1, sentence_2, sentence_3]


def fmt(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    number = float(value)
    if not math.isfinite(number):
        return "null"
    return json.dumps(number)


def render(reports: dict[str, dict]) -> str:
    return _render(reports)


def _section_numbers(title: str, mapping: dict) -> list[str]:
    """Kept for tests that want a compact dump of a mean/min/max block."""
    lines = [f"## {title}", ""]
    for key, payload in mapping.items():
        if isinstance(payload, dict) and "mean" in payload:
            lines.append(
                f"{key} mean {fmt(payload['mean'])}, min {fmt(payload.get('min'))}, max {fmt(payload.get('max'))}."
            )
        else:
            lines.append(f"{key} {fmt(payload)}.")
    lines.append("")
    return lines


def _render(reports: dict[str, dict]) -> str:
    lead = build_lead(reports)
    mag = reports["term_magnitudes"]["over_seeds"]
    abl = reports["term_ablation"]
    flip = reports["flip_posteriors"]
    curv = reports["curvature"]["over_seeds"]
    sat = reports["saturation"]["over_seeds"]
    detect = "detect" if flip["detects_flips"] else "do not detect"
    paragraphs = [
        "# FLAP replay diagnostic",
        "",
        "Label: EXPLORATORY. Post hoc. This note does not change the P5 verdict, PLAN.md, or REPORT.md.",
        "",
        "## What made FLAP fail",
        "",
        lead[0],
        "",
        lead[1],
        "",
        lead[2],
        "",
        "## 1. Saturation",
        "",
        "q_i is the frozen member's in-sample Bradley-Terry probability of the stored label. That is the weight inside H. "
        f"Mean training accuracy is {fmt(sat['train_accuracy']['mean'])} "
        f"(seed means {fmt(sat['train_accuracy']['min'])} to {fmt(sat['train_accuracy']['max'])}). "
        f"The mean fraction of pairs with q(1-q) below 1e-3 is {fmt(sat['frac_q_var_below_1e-3']['mean'])}, "
        f"and below 1e-2 it is {fmt(sat['frac_q_var_below_1e-2']['mean'])}. "
        f"The mean of the member-wise medians of q_i is {fmt(sat['q50']['mean'])}. "
        f"The saturation flag is {fmt(reports['saturation']['supported'])}.",
        "",
        "## 2. Curvature",
        "",
        f"Last-layer dimension d averages {fmt(curv['d']['mean'])} and the hard-label count n averages {fmt(curv['n_labels']['mean'])}. "
        f"The damping actually used, lambda from the trace-fraction rule, averages {fmt(curv['lambda']['mean'])}. "
        f"Before damping, the mean eigenvalue floor is {fmt(curv['h0_min']['mean'])}, the mean eigenvalue ceiling is {fmt(curv['h0_max']['mean'])}, "
        f"the mean fraction of eigenvalues below 1e-6 times the max is {fmt(curv['h0_frac_below']['mean'])}, "
        f"and the mean condition number is {fmt(curv['h0_condition']['mean'])}. "
        f"After damping those four summaries are {fmt(curv['h_min']['mean'])}, {fmt(curv['h_max']['mean'])}, "
        f"{fmt(curv['h_frac_below']['mean'])}, and {fmt(curv['h_condition']['mean'])}. "
        f"Mean B_max is {fmt(curv['b_max']['mean'])}. "
        f"Undamped rank deficiency is {fmt(reports['curvature']['undamped_supported'])}. "
        f"Damped rank deficiency is {fmt(reports['curvature']['damped_supported'])}.",
        "",
        "## 3. Flip posteriors",
        "",
        "p_i and eps-hat come from the same five-fold refit the replay used. They are shared across the three members. "
        "A true flip is a finite, non-tied pair whose stored label differs from the rational label, which is 1 when r_seg2 is larger than r_seg1. "
        f"Mean eps-hat is {fmt(flip['over_seeds']['eps_hat']['mean'])} against the nominal rate {fmt(flip['true_rate'])}. "
        f"The pooled realized flip rate is {fmt(flip['pooled_realized_flip_rate'])} on {fmt(flip['pooled_n_scored'])} pairs, "
        f"of which {fmt(flip['pooled_n_flips'])} are flips. "
        f"Pooled AUROC of p_i is {fmt(flip['pooled_auroc'])}. "
        f"The mean of the per-seed AUROCs is {fmt(flip['over_seeds']['auroc']['mean'])}. "
        f"The mean of the per-seed p_i quantiles is q10 {fmt(flip['over_seeds']['p_q10']['mean'])}, "
        f"q50 {fmt(flip['over_seeds']['p_q50']['mean'])}, and q90 {fmt(flip['over_seeds']['p_q90']['mean'])}. "
        f"The out-of-sample posteriors {detect} flips.",
        "",
        "## 4. Term magnitudes",
        "",
        "Each mean is the ensemble mean on post-freeze steps, step-weighted inside a run, then averaged across runs. "
        "Ratios use mean absolute r-hat as the denominator. "
        f"Mean absolute r-hat is {fmt(mag['mean_abs_rhat']['mean'])} and mean signed r-hat is {fmt(mag['mean_rhat']['mean'])}. "
        f"Mean absolute correction is {fmt(mag['mean_abs_correction']['mean'])} "
        f"(ratio {fmt(mag['ratio_correction']['mean'])}), and the mean signed correction is {fmt(mag['mean_signed_correction']['mean'])}. "
        f"Mean Bernstein width is {fmt(mag['mean_bernstein_width']['mean'])} (ratio {fmt(mag['ratio_bernstein_width']['mean'])}). "
        f"Mean z times sigma is {fmt(mag['mean_z_sigma']['mean'])} (ratio {fmt(mag['ratio_z_sigma']['mean'])}). "
        f"Mean Zhu penalty is {fmt(mag['mean_zhu']['mean'])} (ratio {fmt(mag['ratio_zhu']['mean'])}). "
        f"Mean archive H-inverse norm of g is {fmt(mag['mean_hinv']['mean'])} "
        f"(ratio {fmt(mag['ratio_hinv_archive']['mean'])}) and the buffer-state mean is {fmt(mag['mean_hinv_buffer']['mean'])} "
        f"(ratio {fmt(mag['ratio_hinv_buffer']['mean'])}). "
        f"Archive over buffer is {fmt(mag['hinv_archive_over_buffer']['mean'])}. "
        f"Mean within-archive standard deviation of segment sums is {fmt(mag['segment_std_rhat']['mean'])} for r-hat, "
        f"{fmt(mag['segment_std_bernstein_width']['mean'])} for the Bernstein width, "
        f"{fmt(mag['segment_std_z_sigma']['mean'])} for z times sigma, "
        f"{fmt(mag['segment_std_correction']['mean'])} for the correction, "
        f"and {fmt(mag['segment_std_zhu']['mean'])} for the Zhu penalty. "
        "A large width with a small segment standard deviation would shift the level and leave the ranking alone. "
        "The segment standard deviation says whether the term can reorder segments.",
        "",
        "## 5. Term ablation",
        "",
        "The Spearman is the replay's segment Spearman on each post-freeze archive, averaged inside the run and then across runs. "
        f"r-hat is {fmt(abl['over_seeds']['rhat']['mean'])}. "
        f"r-hat plus the correction is {fmt(abl['over_seeds']['rhat_plus_correction']['mean'])}. "
        f"r-hat minus the Bernstein width is {fmt(abl['over_seeds']['rhat_minus_bernstein']['mean'])}. "
        f"r-hat minus z times sigma is {fmt(abl['over_seeds']['rhat_minus_z_sigma']['mean'])}. "
        f"Full bernstein_cs is {fmt(abl['over_seeds']['bernstein_cs']['mean'])}, "
        f"normal_z is {fmt(abl['over_seeds']['normal_z']['mean'])}, "
        f"and zhu is {fmt(abl['over_seeds']['zhu']['mean'])}. "
        f"Drops from r-hat are {fmt(abl['drop_from_rhat']['rhat_plus_correction'])}, "
        f"{fmt(abl['drop_from_rhat']['rhat_minus_bernstein'])}, and "
        f"{fmt(abl['drop_from_rhat']['rhat_minus_z_sigma'])}. "
        f"Breaks at the pre-set drop are {json.dumps(abl['tracking_breaks'])}. "
        f"The replay score check passed: {fmt(abl['replay_check_ok'])}, "
        f"with max absolute delta {fmt(abl['max_replay_abs_delta'])}.",
        "",
        "## 6. Sensitivity",
        "",
        NOT_EVIDENCE,
        "",
        "The damping sweep multiplies the baseline lambda by 10, 100, and 1000 and rebuilds H, v, M, and B_max. "
        "The floor sweep replaces q(1-q) inside H_0 by its maximum with 0.01 or 0.05 and keeps the baseline lambda. "
        "Neither sweep is a new sample. The same ten runs are reused, so a change here cannot confirm a fix.",
        "",
    ]
    for name, block in reports["sensitivity"]["over_seeds"].items():
        paragraphs.append(
            f"{name}: Bernstein-width ratio {fmt(block['ratio_bernstein_width']['mean'])}, "
            f"correction ratio {fmt(block['ratio_correction']['mean'])}, "
            f"z-sigma ratio {fmt(block['ratio_z_sigma']['mean'])}, "
            f"Zhu ratio {fmt(block['ratio_zhu']['mean'])}, "
            f"archive over buffer H-inverse norm {fmt(block['hinv_archive_over_buffer']['mean'])}, "
            f"episode return of the rebuilt bernstein_cs {fmt(block['mean_episode_return_bernstein']['mean'])}. "
            f"Spearman r-hat {fmt(block['spearman']['rhat']['mean'])}, "
            f"plus correction {fmt(block['spearman']['rhat_plus_correction']['mean'])}, "
            f"minus Bernstein width {fmt(block['spearman']['rhat_minus_bernstein']['mean'])}, "
            f"minus z sigma {fmt(block['spearman']['rhat_minus_z_sigma']['mean'])}, "
            f"full bernstein_cs {fmt(block['spearman']['bernstein_cs']['mean'])}."
        )
        paragraphs.append("")
    paragraphs.extend(
        [
            "## Ready",
            "",
            "The diagnostic code, the replay-score check, and the six JSON files are the record of this pass. "
            "Import paths are nsd/flap.py and tools/flap_replay.py, unchanged.",
            "",
            "## Not evidence yet",
            "",
            "The sensitivity sweep is not evidence and cannot be confirmed on these runs. "
            "The P5 failure stands. The precompute hash differs on these refits; "
            "the score check against the committed replay is the match that matters for Q1.",
            "",
            "## To claim a finding",
            "",
            "A finding would need a pre-registered intervention on new runs, not another pass over these ten buffers. "
            "The smallest protocol is a fresh Stoc Mistake set that changes one switch, the damping multiplier or the scale of the correction, "
            "with two endpoints: the Q1 Spearman of r-hat plus the correction, and the episode return of bernstein_cs, "
            "at the paper seed count rather than these ten.",
            "",
        ]
    )
    return "\n".join(paragraphs)


def _max_abs_diff(left, right) -> float:
    if left is None and right is None:
        return 0.0
    if left is None or right is None:
        return float("inf")
    return abs(float(left) - float(right))


def compare_replay_archive(got: dict, saved: dict) -> float:
    delta = 0.0
    for key in METHOD_KEYS:
        delta = max(delta, _max_abs_diff(got["spearman"][key], saved["spearman"][key]))
    delta = max(delta, _max_abs_diff(got["mean_abs_correction"], saved["mean_abs_correction"]))
    delta = max(delta, _max_abs_diff(got["mean_bernstein_width"], saved["mean_penalty"]["bernstein_cs"]))
    delta = max(delta, _max_abs_diff(got["mean_zhu"], saved["mean_penalty"]["zhu"]))
    delta = max(
        delta,
        _max_abs_diff(got["mean_episode_return_rhat"], saved["mean_episode_reward"]["rhat"]),
    )
    delta = max(
        delta,
        _max_abs_diff(got["mean_episode_return_bernstein"], saved["mean_episode_reward"]["bernstein_cs"]),
    )
    return float(delta)


def _rebuild_error(state: MemberInfluence, delta, q, p, lam: float) -> float:
    h, v, m = assemble(delta, q, p, lam)
    radius = b_max_of(delta, p, h)
    diffs = [
        float(np.max(np.abs(h - state.H))),
        float(np.max(np.abs(v - state.v))),
        float(np.max(np.abs(m - state.M))),
        abs(float(radius) - float(state.B_max)),
    ]
    return float(max(diffs))


def diagnose_seed(seed: int, exp_root: Path) -> dict:
    family = replay.FAMILIES["stoc_mistake"]
    run_dir = replay.find_run(exp_root, family.experiment, seed)
    if run_dir is None:
        raise FileNotFoundError(f"stoc mistake seed {seed} is missing under {exp_root}")
    assert_diagnostic_path(run_dir)
    ckpt = replay.checkpoint_dir(run_dir)
    pref_path = ckpt / "prefbuf_190000.npz"
    assert_diagnostic_path(pref_path)
    pref = replay.load_method_preferences(pref_path)
    r1, r2 = replay.load_segment_returns(pref_path)
    models = replay.load_ensemble(ckpt)
    print(f"[{seed}] kfold+bound", flush=True)
    posterior, states = replay.fit_bound(models, pref["buffer_seg1"], pref["buffer_seg2"], pref["buffer_label"])
    saved_path = ROOT / "results" / "flap_replay" / "runs" / f"stoc_mistake_seed{seed}.json"
    saved = json.loads(saved_path.read_text())
    fingerprint = replay.precompute_fingerprint(states)
    y, index = hard_label_index(pref["buffer_label"])
    if index.size == 0:
        raise RuntimeError(f"seed {seed} has no hard labels")
    members = []
    by_variant: dict[str, list] = {}
    for member_id, (model, state) in enumerate(zip(models, states)):
        s0, s1, g0, g1 = segment_sums_and_grads(
            model,
            np.asarray(pref["buffer_seg1"])[index],
            np.asarray(pref["buffer_seg2"])[index],
        )
        hard_y = y[index]
        delta = oriented_delta(g0, g1, hard_y)
        q = stored_label_prob(s0, s1, hard_y)
        h0 = gauss_newton(delta, q)
        lam = lambda_from_rule(h0, "trace_frac")
        p = np.asarray(posterior.p, dtype=np.float64).reshape(-1)[index]
        error = _rebuild_error(state, delta, q, p, lam)
        if error > 1e-5:
            raise RuntimeError(f"seed {seed} member {member_id} rebuild differs by {error}")
        block = saturation_block(q, s0, s1, hard_y)
        members.append(
            {
                "member": member_id,
                "d": int(state.H.shape[0]),
                "n": int(q.size),
                "lambda": float(lam),
                "b_max": float(state.B_max),
                "h0": eigenvalue_summary(h0),
                "h": eigenvalue_summary(state.H),
                "rebuild_max_abs": error,
                **block,
            }
        )
        built = variant_states(delta, q, p, lam, state)
        for name, variant in built.items():
            by_variant.setdefault(name, []).append(variant)
    keep, flip = true_flip_mask(pref["buffer_label"], r1, r2)
    p_all = np.asarray(posterior.p, dtype=np.float64).reshape(-1)
    finite_returns = np.isfinite(np.asarray(r1, dtype=np.float64)) & np.isfinite(np.asarray(r2, dtype=np.float64))
    ties = finite_returns & (np.asarray(r1, dtype=np.float64).reshape(-1) == np.asarray(r2, dtype=np.float64).reshape(-1))
    print(f"[{seed}] buffer norms", flush=True)
    rows = buffer_rows(pref["buffer_seg1"], pref["buffer_seg2"], index)
    buffer = mean_hinv(models, by_variant, rows)
    archives = []
    spearman_rows = []
    baseline_archives = []
    deltas = []
    saved_by_step = {int(archive["step"]): archive for archive in saved["archives"]}
    for step, path in replay.archive_paths(ckpt, post_freeze=True):
        assert_diagnostic_path(path)
        print(f"[{seed}] archive {step}", flush=True)
        index_np = replay.load_npz_keys(path, ("sa_flat", "episode_starts", "episode_lengths", "r_flat"))
        sa = np.asarray(index_np["sa_flat"])
        starts = np.asarray(index_np["episode_starts"]).reshape(-1)
        lengths = np.asarray(index_np["episode_lengths"]).reshape(-1)
        truth = np.asarray(index_np["r_flat"], dtype=np.float64).reshape(-1)
        scored = score_matrix(models, by_variant, sa)
        report = archive_report(scored, truth, starts, lengths)
        if step not in saved_by_step:
            raise RuntimeError(f"seed {seed} archive {step} is missing from the committed replay")
        delta = compare_replay_archive(report["baseline"], saved_by_step[step])
        deltas.append(delta)
        archives.append(
            {
                "step": int(step),
                "n_steps": int(sa.shape[0]),
                "n_episodes": int(len(lengths)),
                **{name: report[name] for name in report},
            }
        )
        baseline_archives.append({"step": int(step), "n_steps": int(sa.shape[0]), **report["baseline"]})
        spearman_rows.append({"step": int(step), "spearman": report["baseline"]["spearman"]})
    n_scored = int(np.count_nonzero(keep))
    n_flips = int(np.count_nonzero(flip & keep))
    wrapped = []
    for archive in archives:
        wrapped.append(
            {
                "n_steps": archive["n_steps"],
                **{name: archive[name] for name in by_variant},
            }
        )
    variants = {
        name: seed_variant_summary(wrapped, name, buffer[name])
        for name in by_variant
    }
    return {
        "seed": int(seed),
        "d": int(members[0]["d"]),
        "n_labels": int(members[0]["n"]),
        "eps_hat": float(posterior.eps),
        "p_quantiles": quantile_block(p_all[index]),
        "auroc": auroc(p_all[keep], flip[keep]),
        "n_scored_pairs": n_scored,
        "n_flips": n_flips,
        "n_ties_dropped": int(np.count_nonzero(ties)),
        "n_nonfinite_dropped": int(np.count_nonzero(~finite_returns)),
        "realized_flip_rate": None if n_scored == 0 else float(n_flips / n_scored),
        "p_scored": p_all[keep].tolist(),
        "flip_scored": flip[keep].astype(bool).tolist(),
        "members": members,
        "variants": variants,
        "archives_baseline": baseline_archives,
        "archives_spearman_baseline": spearman_rows,
        "replay_check": {
            "max_abs_delta": float(max(deltas) if deltas else 0.0),
            "n_compared": len(deltas),
            "ok": bool(deltas) and max(deltas) <= REPLAY_ATOL,
        },
        "precompute_fingerprint_match": bool(fingerprint == saved.get("precompute_fingerprint")),
    }


def write_reports(reports: dict[str, dict], out_dir: Path) -> None:
    assert_diagnostic_path(out_dir)
    mapping = {
        "saturation": "saturation.json",
        "curvature": "curvature.json",
        "flip_posteriors": "flip_posteriors.json",
        "term_magnitudes": "term_magnitudes.json",
        "term_ablation": "term_ablation.json",
        "sensitivity": "sensitivity.json",
    }
    for key, name in mapping.items():
        replay.write_json(out_dir / name, reports[key])


def render_dir(out_dir: Path) -> str:
    reports = {}
    for key, name in {
        "saturation": "saturation.json",
        "curvature": "curvature.json",
        "flip_posteriors": "flip_posteriors.json",
        "term_magnitudes": "term_magnitudes.json",
        "term_ablation": "term_ablation.json",
        "sensitivity": "sensitivity.json",
    }.items():
        reports[key] = json.loads((out_dir / name).read_text())
    return _render(reports)


def default_exp() -> Path:
    candidates = [
        ROOT / "BPref" / "exp",
        ROOT.parent / "LIRALab Experiment 1" / "BPref" / "exp",
    ]
    for path in candidates:
        if (path / "walker_walk").is_dir():
            return path
    return candidates[0]


def _shard(seed: int) -> Path:
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    return SHARD_DIR / f"{int(seed)}.json"


def run(exp_root: Path, out_dir: Path, seeds: tuple[int, ...], resume: bool) -> dict[str, dict]:
    assert_diagnostic_path(exp_root)
    assert_diagnostic_path(out_dir)
    limit_threads()
    records = []
    for seed in seeds:
        shard = _shard(seed)
        if resume and shard.is_file():
            print(f"[{seed}] resume shard", flush=True)
            records.append(json.loads(shard.read_text()))
            continue
        record = diagnose_seed(int(seed), exp_root)
        replay.write_json(shard, record)
        records.append(json.loads(shard.read_text()))
        if not record["replay_check"]["ok"]:
            raise RuntimeError(
                f"seed {seed} diverges from the committed replay by {record['replay_check']['max_abs_delta']}"
            )
    reports = collate(records)
    write_reports(reports, out_dir)
    text = _render(reports)
    (out_dir / "DIAGNOSTIC.md").write_text(text)
    return reports


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="FLAP replay diagnostic")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run")
    run_p.add_argument("--exp", type=Path, default=None)
    run_p.add_argument("--out", type=Path, default=ROOT / "results" / "flap_replay" / "diagnostic")
    run_p.add_argument("--seeds", type=int, nargs="*", default=list(replay.STOC_SEEDS))
    run_p.add_argument("--resume", action="store_true")
    render_p = sub.add_parser("render")
    render_p.add_argument("--out", type=Path, default=ROOT / "results" / "flap_replay" / "diagnostic")
    args = parser.parse_args()
    if args.cmd == "render":
        text = render_dir(args.out)
        (args.out / "DIAGNOSTIC.md").write_text(text)
        return
    exp = args.exp if args.exp is not None else default_exp()
    reports = run(exp, args.out, tuple(args.seeds), bool(args.resume))
    print(
        json.dumps(
            {
                "replay_check_ok": reports["term_ablation"]["replay_check_ok"],
                "detects_flips": reports["flip_posteriors"]["detects_flips"],
                "saturation": reports["saturation"]["supported"],
                "damped_rank": reports["curvature"]["damped_supported"],
                "tracking_breaks": reports["term_ablation"]["tracking_breaks"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
