#!/usr/bin/env python3
"""Offline FLAP replay. Imports nsd.flap unchanged. Every record is EXPLORATORY.

Answer rules are results/flap_replay/PLAN.md. This driver does not invent a
second bound. r_flat, r_seg1, and r_seg2 never enter p, H, v, M, or B_max.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

from nsd.flap import (
    ALPHA_DEFAULT,
    FOLD_LR_DEFAULT,
    FOLD_STEPS_DEFAULT,
    Z_DEFAULT,
    bernstein_width,
    ensemble_corrected_reward,
    fit_preference_module,
    forward_reward,
    influence_bundle,
    kfold_flip_posterior,
    last_layer_grad,
    last_linear,
    linear_quantiles,
    quadratic_penalty,
)
from nsd.memorization import build_reward_member

LABEL = "EXPLORATORY"
FREEZE_STEP = 190_000
POST_FREEZE_MIN = 210_000
SEGMENT_LEN = 50
COVERAGE_BAR = 0.95
N_MEMBERS = 3
METHODS = ("rhat", "bernstein_cs", "normal_z", "zhu", "sandwich", "enslcb")
PENALTY_METHODS = ("bernstein_cs", "zhu", "sandwich", "enslcb")
Q1_BEAT_METHODS = ("rhat", "zhu")
STOC_SEEDS = tuple(range(21051, 21061))
Q2_SEEDS = (21053, 21055)
ROOT = Path(__file__).resolve().parents[1]

PHASE2_MARKERS = ("phase2", "PEBBLE_phase2_")


@dataclass(frozen=True)
class Family:
    name: str
    experiment: str
    seeds: tuple[int, ...]
    post_freeze: bool
    q6: bool
    freeze_penalty: bool
    final_return: bool


FAMILIES: dict[str, Family] = {
    "stoc_mistake": Family(
        "stoc_mistake",
        "PEBBLE_nullspace_stoc_mistake_m0.2_fb1000",
        STOC_SEEDS,
        True,
        True,
        True,
        True,
    ),
    "phase1": Family(
        "phase1",
        "PEBBLE_nullspace_phase1_m0.2",
        (12348, 20011, 20012),
        True,
        False,
        False,
        False,
    ),
    "btmatched": Family(
        "btmatched",
        "PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000",
        tuple(range(21061, 21071)),
        True,
        False,
        False,
        False,
    ),
    "beta025": Family(
        "beta025",
        "PEBBLE_nullspace_stoc_beta0.25_fb1000",
        tuple(range(21071, 21081)),
        True,
        False,
        False,
        False,
    ),
    "oracle": Family(
        "oracle",
        "PEBBLE_nullspace_oracle_m0.0",
        (12345, 20001, 20002),
        True,
        False,
        False,
        False,
    ),
    "planb_control": Family(
        "planb_control",
        "PEBBLE_planb_control_m0.2_fb1000",
        tuple(range(21104, 21154)),
        False,
        False,
        True,
        True,
    ),
    "planb_rime": Family(
        "planb_rime",
        "PEBBLE_rime_walker_m0.2_fb1000",
        tuple(range(21154, 21204)),
        False,
        False,
        True,
        True,
    ),
}

STAGE_A = ("stoc_mistake", "phase1")
PLOT_COLORS = {
    "true": "#111111",
    "rhat": "#4C78A8",
    "bernstein_cs": "#F58518",
    "normal_z": "#54A24B",
    "zhu": "#E45756",
    "sandwich": "#72B7B2",
    "enslcb": "#B279A2",
}


def assert_allowed(path: Path) -> None:
    text = str(path)
    lowered = text.lower()
    if "phase2" in lowered or "PEBBLE_phase2_" in text:
        raise RuntimeError(f"refusing a phase-2 path: {path}")


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(key): to_jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        if not math.isfinite(value):
            return None
        return value
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    raise TypeError(f"not JSON-able: {type(obj)}")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2, allow_nan=False) + "\n")


def digest_arrays(parts: list[np.ndarray]) -> str:
    hasher = hashlib.sha256()
    for array in parts:
        block = np.ascontiguousarray(array)
        hasher.update(str(block.shape).encode())
        hasher.update(str(block.dtype).encode())
        hasher.update(block.tobytes())
    return hasher.hexdigest()


def find_run(exp_root: Path, experiment: str, seed: int) -> Path | None:
    """Directory whose name starts with the experiment tag and ends at this seed."""
    prefix = experiment + "_"
    suffix = f"_seed{seed}"
    matches: list[Path] = []
    if not exp_root.is_dir():
        return None
    for dirpath, dirnames, _filenames in os_walk_allowed(exp_root):
        base = Path(dirpath).name
        if base.startswith(prefix) and base.endswith(suffix):
            matches.append(Path(dirpath))
            dirnames[:] = []
    if len(matches) != 1:
        return None
    return matches[0]


def os_walk_allowed(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        kept = []
        for name in dirnames:
            lowered = name.lower()
            if "phase2" in lowered or "PEBBLE_phase2_" in name:
                continue
            kept.append(name)
        dirnames[:] = kept
        yield dirpath, dirnames, filenames


def checkpoint_dir(run_dir: Path) -> Path:
    nested = run_dir / "checkpoints"
    if (nested / "prefbuf_190000.npz").is_file():
        return nested
    if (run_dir / "prefbuf_190000.npz").is_file():
        return run_dir
    return nested


def load_npz_keys(path: Path, keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    assert_allowed(path)
    with np.load(path) as archive:
        missing = [key for key in keys if key not in archive.files]
        if missing:
            raise KeyError(f"{path} missing {missing}")
        return {key: np.array(archive[key]) for key in keys}


def load_method_preferences(path: Path) -> dict[str, np.ndarray]:
    """Stored segments and stored labels. Segment returns are not read."""
    raw = load_npz_keys(path, ("buffer_seg1", "buffer_seg2", "buffer_label"))
    return {
        "buffer_seg1": raw["buffer_seg1"],
        "buffer_seg2": raw["buffer_seg2"],
        "buffer_label": np.asarray(raw["buffer_label"]).reshape(-1),
    }


def load_segment_returns(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Rational-refit inputs only. Not passed to the bound."""
    raw = load_npz_keys(path, ("r_seg1", "r_seg2"))
    return np.asarray(raw["r_seg1"]).reshape(-1), np.asarray(raw["r_seg2"]).reshape(-1)


def rational_labels(r_seg1: np.ndarray, r_seg2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Label 1 iff segment 1 is strictly smaller. Non-finite pairs are dropped.

    This is the rational arm of get_label. The returns are not model inputs.
    """
    left = np.asarray(r_seg1, dtype=np.float64).reshape(-1)
    right = np.asarray(r_seg2, dtype=np.float64).reshape(-1)
    if left.shape != right.shape:
        raise ValueError("r_seg1 and r_seg2 must share a length")
    keep = np.isfinite(left) & np.isfinite(right)
    labels = np.where(left[keep] < right[keep], 1, 0).astype(np.int64)
    return labels, keep


def segment_sums(values: np.ndarray, starts: np.ndarray, lengths: np.ndarray, seg_len: int = SEGMENT_LEN) -> np.ndarray:
    """Non-overlapping windows inside episodes. A short tail is dropped."""
    series = np.asarray(values, dtype=np.float64).reshape(-1)
    chunks = []
    for start, length in zip(np.asarray(starts).reshape(-1), np.asarray(lengths).reshape(-1)):
        begin = int(start)
        count = int(length)
        n_windows = count // int(seg_len)
        if n_windows <= 0:
            continue
        window = series[begin : begin + n_windows * int(seg_len)]
        chunks.append(window.reshape(n_windows, int(seg_len)).sum(axis=1))
    if not chunks:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(chunks)


def episode_returns(values: np.ndarray, starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    series = np.asarray(values, dtype=np.float64).reshape(-1)
    returns = []
    for start, length in zip(np.asarray(starts).reshape(-1), np.asarray(lengths).reshape(-1)):
        begin = int(start)
        count = int(length)
        if count <= 0:
            continue
        returns.append(float(series[begin : begin + count].sum()))
    return np.asarray(returns, dtype=np.float64)


def spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    left = np.asarray(x, dtype=np.float64).reshape(-1)
    right = np.asarray(y, dtype=np.float64).reshape(-1)
    if left.shape != right.shape:
        return None
    mask = np.isfinite(left) & np.isfinite(right)
    left = left[mask]
    right = right[mask]
    if left.size < 3:
        return None
    if np.unique(left).size < 2 or np.unique(right).size < 2:
        return None
    rho = spearmanr(left, right).statistic
    if not np.isfinite(rho):
        return None
    return float(rho)


def mean_finite(values) -> float | None:
    kept = []
    for value in values:
        if value is None:
            continue
        number = float(value)
        if math.isfinite(number):
            kept.append(number)
    if not kept:
        return None
    return float(np.mean(kept))


def architecture_builder(model: nn.Module):
    if not isinstance(model, nn.Sequential):
        raise TypeError(f"reward member must be Sequential, got {type(model).__name__}")
    spec = []
    for child in model.children():
        if isinstance(child, nn.Linear):
            spec.append(("L", int(child.in_features), int(child.out_features), child.bias is not None))
        elif isinstance(child, nn.LeakyReLU):
            spec.append(("R", float(child.negative_slope)))
        elif isinstance(child, nn.Tanh):
            spec.append(("T",))
        else:
            raise TypeError(f"unsupported reward layer {type(child).__name__}")

    def build():
        layers = []
        for item in spec:
            if item[0] == "L":
                layers.append(nn.Linear(item[1], item[2], bias=item[3]))
            elif item[0] == "R":
                layers.append(nn.LeakyReLU(item[1]))
            else:
                layers.append(nn.Tanh())
        return nn.Sequential(*layers)

    return build


def load_ensemble(ckpt: Path) -> list[nn.Module]:
    models = []
    for member in range(N_MEMBERS):
        path = ckpt / f"reward_model_{FREEZE_STEP}_{member}.pt"
        assert_allowed(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        models.append(build_reward_member(state))
    return models


def fit_bound(models, seg1, seg2, labels):
    """K-fold p on stored labels, then each member's influence bundle.

    The bundle is the object precompute_bound reads. M_sandwich stays with it
    so SANDWICH does not repeat the segment pass.
    """
    builder = architecture_builder(models[0])
    posterior = kfold_flip_posterior(
        seg1,
        seg2,
        labels,
        mode="full",
        n_folds=5,
        seed=0,
        build_model=builder,
        steps=FOLD_STEPS_DEFAULT,
        lr=FOLD_LR_DEFAULT,
        update_index=0,
    )
    states = [
        influence_bundle((seg1, seg2), labels, posterior.p, model, damping="trace_frac")
        for model in models
    ]
    return posterior, states


def refit_rational(models, seg1, seg2, r_seg1, r_seg2):
    """Last-layer refit from the saved head. Trunk frozen. Not a reinitialization."""
    labels, keep = rational_labels(r_seg1, r_seg2)
    if int(labels.size) == 0:
        raise ValueError("rational refit has no finite pairs")
    left = np.asarray(seg1)[keep]
    right = np.asarray(seg2)[keep]
    refit = []
    for model in models:
        cloned = copy.deepcopy(model)
        for param in cloned.parameters():
            param.requires_grad_(False)
        linear = last_linear(cloned)
        linear.weight.requires_grad_(True)
        if linear.bias is not None:
            linear.bias.requires_grad_(True)
        fit_preference_module(
            cloned,
            left,
            right,
            labels,
            steps=FOLD_STEPS_DEFAULT,
            lr=FOLD_LR_DEFAULT,
            seed=0,
        )
        cloned.eval()
        refit.append(cloned)
    return refit


def score_rows(models, states, sa: np.ndarray, batch: int = 4096) -> dict[str, np.ndarray]:
    """Per-step rewards, penalties, and the ensemble-mean correction gᵀv.

    One last-layer gradient per member. The formulas are the nsd.flap widths.
    """
    rows = np.asarray(sa)
    n = int(rows.shape[0])
    n_members = len(models)
    rewards = {name: np.empty(n, dtype=np.float64) for name in METHODS}
    penalties = {name: np.empty(n, dtype=np.float64) for name in PENALTY_METHODS}
    correction = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch):
        stop = min(n, start + batch)
        block = rows[start:stop]
        member_reward = []
        sum_bernstein = None
        sum_normal = None
        sum_zhu = None
        sum_sandwich = None
        sum_t = None
        sum_zhu_pen = None
        sum_sand_pen = None
        sum_shift = None
        for model, state in zip(models, states):
            reward = forward_reward(model, block)
            grad = last_layer_grad(model, block)
            member_reward.append(reward)
            shift = grad @ np.asarray(state.v, dtype=np.float64)
            width = bernstein_width(grad, state.H, state.M, state.B_max, ALPHA_DEFAULT)
            normal_pen = Z_DEFAULT * quadratic_penalty(grad, state.M)
            solved = np.linalg.solve(np.asarray(state.H, dtype=np.float64), grad.T).T
            zhu_raw = np.einsum("ij,ij->i", grad, solved)
            zhu_pen = Z_DEFAULT * np.sqrt(np.maximum(zhu_raw, 0.0))
            sand_pen = Z_DEFAULT * quadratic_penalty(grad, state.M_sandwich)
            sum_bernstein = reward + shift - width if sum_bernstein is None else sum_bernstein + reward + shift - width
            sum_normal = reward + shift - normal_pen if sum_normal is None else sum_normal + reward + shift - normal_pen
            sum_zhu = reward - zhu_pen if sum_zhu is None else sum_zhu + reward - zhu_pen
            sum_sandwich = reward - sand_pen if sum_sandwich is None else sum_sandwich + reward - sand_pen
            sum_t = width if sum_t is None else sum_t + width
            sum_zhu_pen = zhu_pen if sum_zhu_pen is None else sum_zhu_pen + zhu_pen
            sum_sand_pen = sand_pen if sum_sand_pen is None else sum_sand_pen + sand_pen
            sum_shift = shift if sum_shift is None else sum_shift + shift
        stacked = np.stack(member_reward, axis=0)
        scale = float(n_members)
        rewards["rhat"][start:stop] = stacked.mean(axis=0)
        rewards["enslcb"][start:stop] = stacked.mean(axis=0) - Z_DEFAULT * stacked.std(axis=0, ddof=0)
        penalties["enslcb"][start:stop] = Z_DEFAULT * stacked.std(axis=0, ddof=0)
        rewards["bernstein_cs"][start:stop] = sum_bernstein / scale
        rewards["normal_z"][start:stop] = sum_normal / scale
        rewards["zhu"][start:stop] = sum_zhu / scale
        rewards["sandwich"][start:stop] = sum_sandwich / scale
        penalties["bernstein_cs"][start:stop] = sum_t / scale
        penalties["zhu"][start:stop] = sum_zhu_pen / scale
        penalties["sandwich"][start:stop] = sum_sand_pen / scale
        correction[start:stop] = sum_shift / scale
    return {"reward": rewards, "penalty": penalties, "correction": correction}


def rbar_rows(models, sa: np.ndarray, batch: int = 4096) -> np.ndarray:
    rows = np.asarray(sa)
    n = int(rows.shape[0])
    total = np.zeros(n, dtype=np.float64)
    for model in models:
        for start in range(0, n, batch):
            stop = min(n, start + batch)
            total[start:stop] += forward_reward(model, rows[start:stop])
    return total / float(len(models))


def coverage_counts(reward: np.ndarray, reference: np.ndarray) -> dict[str, int]:
    pred = np.asarray(reward, dtype=np.float64).reshape(-1)
    base = np.asarray(reference, dtype=np.float64).reshape(-1)
    mask = np.isfinite(pred) & np.isfinite(base)
    n = int(mask.sum())
    n_le = int(np.count_nonzero(pred[mask] <= base[mask]))
    return {"n_le": n_le, "n": n}


def last20_true_return(path: Path) -> float | None:
    """Mean of the last 20 true_episode_reward rows after sorting by step."""
    import csv

    assert_allowed(path)
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "true_episode_reward" not in reader.fieldnames or "step" not in reader.fieldnames:
            return None
        rows = []
        for row in reader:
            try:
                step = float(row["step"])
                value = float(row["true_episode_reward"])
            except (TypeError, ValueError):
                continue
            rows.append((step, value))
    if len(rows) < 20:
        return None
    rows.sort(key=lambda item: item[0])
    tail = [value for _step, value in rows[-20:]]
    if not all(math.isfinite(value) for value in tail):
        finite = [value for value in tail if math.isfinite(value)]
        if len(finite) < 20:
            return None
        return float(np.mean(finite))
    return float(np.mean(tail))


def archive_paths(ckpt: Path, post_freeze: bool) -> list[tuple[int, Path]]:
    found = []
    for path in sorted(ckpt.glob("archive_*.npz")):
        assert_allowed(path)
        stem = path.name[len("archive_") : -len(".npz")]
        if not stem.isdigit():
            continue
        step = int(stem)
        if post_freeze and step < POST_FREEZE_MIN:
            continue
        if not post_freeze and step != FREEZE_STEP:
            continue
        found.append((step, path))
    return found


def precompute_fingerprint(states) -> str:
    parts = []
    for state in states:
        parts.extend([state.H, state.v, state.M, np.asarray([state.B_max], dtype=np.float64)])
    return digest_arrays(parts)


def score_archive(models, states, path: Path, refit, want_coverage: bool) -> dict:
    index = load_npz_keys(path, ("sa_flat", "episode_starts", "episode_lengths", "step", "n_episodes"))
    sa = np.asarray(index["sa_flat"])
    starts = np.asarray(index["episode_starts"]).reshape(-1)
    lengths = np.asarray(index["episode_lengths"]).reshape(-1)
    step = int(np.asarray(index["step"]).reshape(-1)[0])
    if int(lengths.sum()) != int(sa.shape[0]):
        raise ValueError(f"{path} episode lengths do not cover sa_flat")
    scored = score_rows(models, states, sa)
    truth = load_npz_keys(path, ("r_flat",))["r_flat"]
    truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    if truth.shape[0] != sa.shape[0]:
        raise ValueError(f"{path} r_flat length does not match sa_flat")
    true_segments = segment_sums(truth, starts, lengths)
    pred_segments = {
        name: segment_sums(scored["reward"][name], starts, lengths) for name in METHODS
    }
    true_episodes = episode_returns(truth, starts, lengths)
    pred_episodes = {name: episode_returns(scored["reward"][name], starts, lengths) for name in METHODS}
    quantiles = linear_quantiles(scored["penalty"]["bernstein_cs"])
    record = {
        "step": step,
        "sa_fingerprint": digest_arrays([np.asarray(sa)]),
        "n_steps": int(sa.shape[0]),
        "n_episodes": int(len(lengths)),
        "n_segments": int(true_segments.size),
        "spearman": {name: spearman(true_segments, pred_segments[name]) for name in METHODS},
        "mean_episode_reward": {
            "true": mean_finite(true_episodes),
            **{name: mean_finite(pred_episodes[name]) for name in METHODS},
        },
        "penalty_quantiles_bernstein_cs": [float(quantiles[0]), float(quantiles[1]), float(quantiles[2])],
        "mean_abs_correction": float(np.mean(np.abs(scored["correction"]))) if sa.shape[0] else None,
        "mean_signed_correction": float(np.mean(scored["correction"])) if sa.shape[0] else None,
        "mean_penalty": {
            name: float(np.mean(scored["penalty"][name])) if sa.shape[0] else None for name in PENALTY_METHODS
        },
        "scored_from_this_archive_sa_flat": True,
    }
    if want_coverage:
        if refit is None:
            raise RuntimeError("coverage was requested without an r-bar refit")
        reference = rbar_rows(refit, sa)
        record["coverage"] = {
            name: coverage_counts(scored["reward"][name], reference) for name in METHODS if name != "rhat"
        }
        record["coverage"]["rhat"] = coverage_counts(scored["reward"]["rhat"], reference)
    return record


def freeze_penalties(models, states, path: Path) -> dict:
    index = load_npz_keys(path, ("sa_flat", "step"))
    sa = np.asarray(index["sa_flat"])
    scored = score_rows(models, states, sa)
    return {
        "step": int(np.asarray(index["step"]).reshape(-1)[0]),
        "n_steps": int(sa.shape[0]),
        "sa_fingerprint": digest_arrays([sa]),
        "mean_penalty": {
            name: float(np.mean(scored["penalty"][name])) if sa.shape[0] else None for name in PENALTY_METHODS
        },
    }


def run_seed(family: Family, seed: int, exp_root: Path) -> dict:
    started = time.perf_counter()
    payload = {
        "label": LABEL,
        "family": family.name,
        "experiment": family.experiment,
        "seed": int(seed),
        "gap": None,
        "archives": [],
        "freeze": None,
        "final_true_return_last20": None,
        "precompute_fingerprint": None,
    }
    run_dir = find_run(exp_root, family.experiment, seed)
    if run_dir is None:
        payload["gap"] = "run directory missing or not unique"
        payload["seconds"] = time.perf_counter() - started
        return payload
    payload["run_dir"] = str(run_dir)
    ckpt = checkpoint_dir(run_dir)
    payload["checkpoint_dir"] = str(ckpt)
    try:
        pref_path = ckpt / "prefbuf_190000.npz"
        if not pref_path.is_file():
            payload["gap"] = "prefbuf_190000.npz missing"
            payload["seconds"] = time.perf_counter() - started
            return payload
        pref = load_method_preferences(pref_path)
        models = load_ensemble(ckpt)
        print(f"[{family.name} {seed}] kfold+bound", flush=True)
        _posterior, states = fit_bound(
            models, pref["buffer_seg1"], pref["buffer_seg2"], pref["buffer_label"]
        )
        payload["precompute_fingerprint"] = precompute_fingerprint(states)
        payload["n_preference_rows"] = int(pref["buffer_label"].shape[0])
        refit = None
        if family.q6:
            print(f"[{family.name} {seed}] rational refit", flush=True)
            r1, r2 = load_segment_returns(pref_path)
            refit = refit_rational(models, pref["buffer_seg1"], pref["buffer_seg2"], r1, r2)
        if family.freeze_penalty:
            freeze_path = ckpt / "archive_190000.npz"
            if not freeze_path.is_file():
                payload["freeze_gap"] = "archive_190000.npz missing"
            else:
                print(f"[{family.name} {seed}] freeze archive", flush=True)
                payload["freeze"] = freeze_penalties(models, states, freeze_path)
        if family.final_return:
            train_path = run_dir / "train.csv"
            if not train_path.is_file():
                payload["final_return_gap"] = "train.csv missing"
            else:
                payload["final_true_return_last20"] = last20_true_return(train_path)
                if payload["final_true_return_last20"] is None:
                    payload["final_return_gap"] = "last-20 true return undefined"
        if family.post_freeze:
            paths = archive_paths(ckpt, post_freeze=True)
            if not paths:
                payload["gap"] = "no post-freeze archive"
            for step, path in paths:
                print(f"[{family.name} {seed}] archive {step}", flush=True)
                try:
                    record = score_archive(models, states, path, refit, family.q6)
                except Exception as exc:  # noqa: BLE001 — one archive must not drop the run
                    payload["archives"].append({"step": step, "gap": str(exc)})
                    continue
                if int(record["step"]) != int(step):
                    record["gap"] = "filename step disagrees with the step field"
                payload["archives"].append(record)
        elif payload["gap"] is None and payload["freeze"] is None:
            payload["gap"] = payload.get("freeze_gap", "freeze archive missing")
    except Exception as exc:  # noqa: BLE001 — the seed stays in the JSON as a gap
        payload["gap"] = str(exc)
    payload["seconds"] = time.perf_counter() - started
    print(f"[{family.name} {seed}] done in {payload['seconds']:.1f}s gap={payload['gap']}", flush=True)
    return payload


def predicted_pattern(steps, true_ep, flap_ep, rhat_ep) -> dict:
    """Peak-to-last rule from PLAN.md. Earliest archive wins a tie on the peak."""
    rows = []
    for step, true_value, flap_value, rhat_value in zip(steps, true_ep, flap_ep, rhat_ep):
        if None in (true_value, flap_value, rhat_value):
            continue
        if not all(math.isfinite(float(item)) for item in (true_value, flap_value, rhat_value)):
            continue
        rows.append((int(step), float(true_value), float(flap_value), float(rhat_value)))
    rows.sort(key=lambda item: item[0])
    out = {
        "holds": False,
        "n_archives": len(rows),
        "peak_step": None,
        "last_step": None,
        "true_peak": None,
        "true_last": None,
        "flap_peak": None,
        "flap_last": None,
        "rhat_peak": None,
        "rhat_last": None,
    }
    if len(rows) < 2:
        out["reason"] = "fewer than two finite archives"
        return out
    peak_i = 0
    for index, row in enumerate(rows):
        if row[1] > rows[peak_i][1]:
            peak_i = index
    last = rows[-1]
    peak = rows[peak_i]
    out.update(
        {
            "peak_step": peak[0],
            "last_step": last[0],
            "true_peak": peak[1],
            "true_last": last[1],
            "flap_peak": peak[2],
            "flap_last": last[2],
            "rhat_peak": peak[3],
            "rhat_last": last[3],
        }
    )
    holds = (
        peak[0] != last[0]
        and last[1] < peak[1]
        and last[2] < peak[2]
        and last[3] > peak[3]
    )
    out["holds"] = bool(holds)
    out["reason"] = "peak_to_last" if holds else "peak_to_last failed"
    return out


def run_mean_spearman(record: dict, method: str) -> float | None:
    values = []
    for archive in record.get("archives") or []:
        if archive.get("gap"):
            continue
        spearman_block = archive.get("spearman") or {}
        values.append(spearman_block.get(method))
    return mean_finite(values)


def q1_clause(records: list[dict]) -> dict:
    by_seed = {int(record["seed"]): record for record in records}
    per_seed = {}
    missing = []
    for seed in STOC_SEEDS:
        record = by_seed.get(seed)
        if record is None or record.get("gap") and not record.get("archives"):
            missing.append(seed)
            per_seed[str(seed)] = None
            continue
        means = {method: run_mean_spearman(record, method) for method in METHODS}
        per_seed[str(seed)] = means
        if any(means[method] is None for method in ("bernstein_cs",) + Q1_BEAT_METHODS):
            missing.append(seed)
    present = [per_seed[str(seed)] for seed in STOC_SEEDS if seed not in missing and per_seed[str(seed)]]
    means = {
        method: mean_finite([row[method] for row in present]) if present else None for method in METHODS
    }
    beats = {}
    for method in Q1_BEAT_METHODS:
        left = means["bernstein_cs"]
        right = means[method]
        beats[method] = bool(left is not None and right is not None and left > right and not missing)
    clause = bool(beats.get("rhat") and beats.get("zhu") and not missing)
    return {
        "per_seed_mean_spearman": per_seed,
        "stoc_mean_spearman": means,
        "missing_seeds": missing,
        "n_seeds_required": len(STOC_SEEDS),
        "n_seeds_with_run_mean": len(STOC_SEEDS) - len(missing),
        "beats": beats,
        "q1_clause": clause,
    }


def pooled_coverage(records: list[dict], variant: str) -> tuple[float | None, dict]:
    n_le = 0
    n = 0
    per_seed = {}
    for record in records:
        seed_le = 0
        seed_n = 0
        for archive in record.get("archives") or []:
            block = (archive.get("coverage") or {}).get(variant)
            if not block:
                continue
            seed_le += int(block["n_le"])
            seed_n += int(block["n"])
        per_seed[str(record["seed"])] = None if seed_n == 0 else seed_le / seed_n
        n_le += seed_le
        n += seed_n
    pooled = None if n == 0 else n_le / n
    return pooled, per_seed


def q6_block(records: list[dict]) -> dict:
    by_seed = {int(record["seed"]): record for record in records}
    missing = [seed for seed in STOC_SEEDS if seed not in by_seed or not by_seed[seed].get("archives")]
    variants = ("bernstein_cs", "normal_z", "zhu", "sandwich", "enslcb")
    pooled = {}
    per_seed = {}
    eligible = {}
    for variant in variants:
        fraction, seed_fractions = pooled_coverage(records, variant)
        pooled[variant] = fraction
        per_seed[variant] = seed_fractions
        eligible[variant] = bool(
            not missing and fraction is not None and fraction >= COVERAGE_BAR
        )
    return {
        "coverage_bar": COVERAGE_BAR,
        "pooled": pooled,
        "per_seed": per_seed,
        "eligible": eligible,
        "missing_seeds": missing,
    }


def penalty_return_spearman(records: list[dict], method: str) -> dict:
    penalty = []
    outcome = []
    used = []
    gaps = []
    for record in records:
        freeze = record.get("freeze") or {}
        mean_penalty = (freeze.get("mean_penalty") or {}).get(method)
        final = record.get("final_true_return_last20")
        if mean_penalty is None or final is None:
            gaps.append(int(record["seed"]))
            continue
        penalty.append(float(mean_penalty))
        outcome.append(float(final))
        used.append(int(record["seed"]))
    rho = None if len(used) < 3 else spearman(np.asarray(penalty), np.asarray(outcome))
    return {"spearman": rho, "n": len(used), "seeds": used, "gap_seeds": gaps}


def new_state_check(record: dict) -> dict:
    archives = [archive for archive in record.get("archives") or [] if not archive.get("gap")]
    hashes = [archive.get("sa_fingerprint") for archive in archives]
    distinct = len(set(hashes))
    return {
        "precompute_fingerprint": record.get("precompute_fingerprint"),
        "n_archives": len(archives),
        "n_distinct_sa_fingerprints": distinct,
        "penalty_evaluated_on_new_states": bool(
            record.get("precompute_fingerprint") and distinct >= 2 and all(
                archive.get("scored_from_this_archive_sa_flat") for archive in archives
            )
        ),
    }


def load_m2(repo: Path) -> dict:
    path = repo / "results/registry/phase1_sanity_gate_20260930T220746Z.json"
    if not path.is_file():
        return {"gap": "phase1 sanity gate registry missing"}
    extra = json.loads(path.read_text()).get("extra") or {}
    return {
        "source": str(path.relative_to(repo)),
        "collapse_20011_train": extra.get("collapse_20011_train"),
        "collapse_12348_train": extra.get("collapse_12348_train"),
        "collapse_20012_train": extra.get("collapse_20012_train"),
        "gate": extra.get("gate"),
    }


def load_run_dir(path: Path) -> list[dict]:
    records = []
    if not path.is_dir():
        return records
    for file in sorted(path.glob("*.json")):
        records.append(json.loads(file.read_text()))
    return records


def q4_ratios(stoc_records: list[dict], control_records: list[dict]) -> dict:
    def family_mean(records: list[dict], key: str) -> float | None:
        per_run = []
        for record in records:
            archive_means = []
            for archive in record.get("archives") or []:
                if archive.get("gap"):
                    continue
                if key == "correction":
                    archive_means.append(archive.get("mean_abs_correction"))
                else:
                    archive_means.append((archive.get("mean_penalty") or {}).get("bernstein_cs"))
            per_run.append(mean_finite(archive_means))
        return mean_finite(per_run)

    base_corr = family_mean(stoc_records, "correction")
    base_pen = family_mean(stoc_records, "penalty")
    out = {}
    for name, records in control_records.items():
        corr = family_mean(records, "correction")
        pen = family_mean(records, "penalty")
        out[name] = {
            "mean_abs_correction": corr,
            "mean_penalty": pen,
            "ratio_abs_correction": None if not base_corr else (None if corr is None else corr / base_corr),
            "ratio_penalty": None if not base_pen else (None if pen is None else pen / base_pen),
            "n_runs": len(records),
        }
    out["stoc_mistake"] = {"mean_abs_correction": base_corr, "mean_penalty": base_pen, "n_runs": len(stoc_records)}
    return out


def plot_q2(records: dict[int, dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=False)
    fig.suptitle("Post-freeze mean episode reward", fontsize=12)
    for axis, seed in zip(axes, Q2_SEEDS):
        record = records.get(seed)
        axis.set_title(f"seed {seed}")
        axis.set_xlabel("archive step")
        axis.set_ylabel("mean episode reward")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        if record is None:
            axis.text(0.5, 0.5, "missing", transform=axis.transAxes, ha="center")
            continue
        archives = [archive for archive in record.get("archives") or [] if not archive.get("gap")]
        archives.sort(key=lambda archive: int(archive["step"]))
        steps = [int(archive["step"]) for archive in archives]
        series = {"true": [archive["mean_episode_reward"]["true"] for archive in archives]}
        for method in METHODS:
            series[method] = [archive["mean_episode_reward"][method] for archive in archives]
        for name, values in series.items():
            axis.plot(
                steps,
                values,
                color=PLOT_COLORS[name],
                marker="o",
                markersize=3,
                linewidth=1.5,
                label=name,
            )
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def display(value) -> str:
    if isinstance(value, bool) or value is None:
        return json.dumps(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return "null"
        return str(float(format(number, ".6g")))
    return json.dumps(to_jsonable(value))


def render_report(summary: dict) -> str:
    """Prose whose numbers are read from the summary dict. No literals are filled by hand."""
    q1 = summary["q1"]
    means = q1["stoc_mean_spearman"]
    q2 = summary["q2"]
    q6 = summary["q6"]
    lines = [
        "# FLAP offline replay",
        "",
        f"Label: {summary['label']}.",
        "",
        (
            f"The pass rule is {display(summary['pass_rule'])}. "
            f"The Q1 clause is {display(q1['q1_clause'])}. "
            f"The Q2 clause is {display(q2['q2_clause'])}. "
            f"FLAP_B is bernstein_cs. "
            f"Averaged over the Stoc Mistake runs, the mean Spearman is "
            f"{display(means.get('bernstein_cs'))} for bernstein_cs, "
            f"{display(means.get('rhat'))} for rhat, and "
            f"{display(means.get('zhu'))} for zhu. "
            f"The keys are q1.stoc_mean_spearman.bernstein_cs, "
            f"q1.stoc_mean_spearman.rhat, and q1.stoc_mean_spearman.zhu. "
            f"Seeds without a finite run mean: {display(q1['missing_seeds'])}."
        ),
        "",
        (
            f"On seed 21053 the predicted pattern is {display(q2['pattern']['21053']['holds'])} "
            f"(q2.pattern.21053.holds). "
            f"On seed 21055 it is {display(q2['pattern']['21055']['holds'])} "
            f"(q2.pattern.21055.holds). "
            f"The peak and last archive steps are "
            f"{display(q2['pattern']['21053'].get('peak_step'))} to "
            f"{display(q2['pattern']['21053'].get('last_step'))} for 21053 and "
            f"{display(q2['pattern']['21055'].get('peak_step'))} to "
            f"{display(q2['pattern']['21055'].get('last_step'))} for 21055."
        ),
        "",
    ]
    m2 = summary.get("phase1_m2") or {}
    lines.append(
        (
            "Ledger M2, copied from the phase-1 sanity-gate registry into this summary, "
            f"marks the gate {display(m2.get('gate'))}. "
            f"The collapse step on 20011 is {display(m2.get('collapse_20011_train'))}. "
            f"The collapse step on 12348 is {display(m2.get('collapse_12348_train'))}. "
            f"The collapse step on 20012 is {display(m2.get('collapse_20012_train'))}. "
            "Those three seeds are outside the Stoc Mistake average. "
            "12348 is not treated as the collapsed seed of the phase-1 rerun."
        )
    )
    lines.append("")
    cov = q6["pooled"]
    elig = q6["eligible"]
    lines.append(
        (
            f"Q6 is not part of the pass rule. The coverage bar stored with the summary is "
            f"{display(q6['coverage_bar'])}. "
            f"Pooled coverage is {display(cov.get('bernstein_cs'))} for bernstein_cs, "
            f"{display(cov.get('normal_z'))} for normal_z, "
            f"{display(cov.get('zhu'))} for zhu, "
            f"{display(cov.get('sandwich'))} for sandwich, and "
            f"{display(cov.get('enslcb'))} for enslcb. "
            f"Eligibility is {display(elig.get('bernstein_cs'))}, "
            f"{display(elig.get('normal_z'))}, {display(elig.get('zhu'))}, "
            f"{display(elig.get('sandwich'))}, and {display(elig.get('enslcb'))}. "
            "The keys are q6.pooled and q6.eligible."
        )
    )
    lines.append("")
    phase1_means = q1.get("phase1_per_seed_mean_spearman") or {}
    if phase1_means:
        bits = [
            f"seed {seed} bernstein_cs {display((means or {}).get('bernstein_cs'))} (q1.phase1_per_seed_mean_spearman.{seed}.bernstein_cs)"
            for seed, means in phase1_means.items()
        ]
        lines.append("Phase-1 run-mean Spearmans, outside the pass average: " + "; ".join(bits) + ".")
        lines.append("")
    q3 = summary.get("q3") or {}
    if q3:
        stoc_q3 = q3.get("stoc_mistake") or {}
        lines.append(
            (
                "Q3 on the Stoc Mistake freeze archive, Spearman of mean penalty with "
                f"last-20 true return: bernstein_cs {display((stoc_q3.get('bernstein_cs') or {}).get('spearman'))}, "
                f"zhu {display((stoc_q3.get('zhu') or {}).get('spearman'))}, "
                f"sandwich {display((stoc_q3.get('sandwich') or {}).get('spearman'))}, "
                f"enslcb {display((stoc_q3.get('enslcb') or {}).get('spearman'))}. "
                "Keys: q3.stoc_mistake.<method>.spearman."
            )
        )
        lines.append("")
    q4 = summary.get("q4")
    if q4:
        lines.append("Q4 ratios of mean absolute correction and mean bernstein penalty against the Stoc Mistake runs follow.")
        lines.append("")
        for name, block in q4.items():
            if name == "stoc_mistake":
                continue
            lines.append(
                (
                    f"{name}: correction ratio {display(block.get('ratio_abs_correction'))}, "
                    f"penalty ratio {display(block.get('ratio_penalty'))} "
                    f"(q4.{name}.ratio_abs_correction, q4.{name}.ratio_penalty)."
                )
            )
        lines.append("")
    q5 = summary.get("q5") or {}
    if "n_runs_new_states" in q5:
        lines.append(
            (
                f"Q5 marks the penalty as evaluated on new states for "
                f"{display(q5.get('n_runs_new_states'))} of "
                f"{display(q5.get('n_runs'))} scored runs with post-freeze archives "
                f"(q5.n_runs_new_states)."
            )
        )
        lines.append("")
    lines.append(summary["isotropic_caveat"])
    lines.append("")
    lines.append(
        "Amendment 2 has not been scored here. The verdict field is "
        f"{display(summary.get('amendment2_verdict'))}."
    )
    lines.append("")
    if summary["pass_rule"] is False:
        lines.append(
            "The pass rule fails, so this replay stops. Families that were not started: "
            f"{display(summary.get('families_not_started'))}. "
            "P7, P8, and P10 compute does not start."
        )
    else:
        lines.append(
            "The pass rule holds on the Stoc Mistake clause and the Q2 clause. "
            f"Families still missing, if any: {display(summary.get('families_not_started'))}."
        )
    lines.append("")
    lines.append(f"On-disk Stoc Mistake seed count: {display(summary.get('stoc_seed_count_on_disk'))}.")
    lines.append("")
    return "\n".join(lines)


def build_summary(run_dir: Path, repo: Path) -> dict:
    records = load_run_dir(run_dir)
    by_family: dict[str, list[dict]] = {}
    for record in records:
        by_family.setdefault(record["family"], []).append(record)
    stoc = by_family.get("stoc_mistake", [])
    q1 = q1_clause(stoc)
    q2_patterns = {}
    stoc_by_seed = {int(record["seed"]): record for record in stoc}
    for seed in Q2_SEEDS:
        record = stoc_by_seed.get(seed)
        if record is None:
            q2_patterns[str(seed)] = {"holds": False, "reason": "run missing"}
            continue
        archives = [archive for archive in record.get("archives") or [] if not archive.get("gap")]
        q2_patterns[str(seed)] = predicted_pattern(
            [archive["step"] for archive in archives],
            [archive["mean_episode_reward"]["true"] for archive in archives],
            [archive["mean_episode_reward"]["bernstein_cs"] for archive in archives],
            [archive["mean_episode_reward"]["rhat"] for archive in archives],
        )
    q2_clause = bool(q2_patterns["21053"]["holds"] or q2_patterns["21055"]["holds"])
    q6 = q6_block(stoc)
    q1["phase1_per_seed_mean_spearman"] = {
        str(record["seed"]): {method: run_mean_spearman(record, method) for method in METHODS}
        for record in by_family.get("phase1", [])
    }
    q3 = {
        "stoc_mistake": {method: penalty_return_spearman(stoc, method) for method in PENALTY_METHODS}
    }
    for family_name in ("planb_control", "planb_rime"):
        if family_name in by_family:
            q3[family_name] = {
                method: penalty_return_spearman(by_family[family_name], method) for method in PENALTY_METHODS
            }
    controls = {
        name: by_family[name]
        for name in ("btmatched", "beta025", "oracle")
        if name in by_family
    }
    q4 = q4_ratios(stoc, controls) if controls else None
    q5_runs = []
    q5_quantiles = []
    for record in records:
        if record["family"] in ("planb_control", "planb_rime"):
            continue
        if not record.get("archives"):
            continue
        check = new_state_check(record)
        check["family"] = record["family"]
        check["seed"] = record["seed"]
        q5_runs.append(check)
        for archive in record.get("archives") or []:
            if archive.get("gap"):
                continue
            q5_quantiles.append(
                {
                    "family": record["family"],
                    "seed": record["seed"],
                    "step": archive["step"],
                    "quantiles": archive.get("penalty_quantiles_bernstein_cs"),
                }
            )
    started = sorted(by_family)
    not_started = [name for name in FAMILIES if name not in by_family]
    stoc_disk = len({int(record["seed"]) for record in stoc})
    summary = {
        "label": LABEL,
        "pass_rule": bool(q1["q1_clause"] and q2_clause),
        "q1": q1,
        "q2": {"q2_clause": q2_clause, "pattern": q2_patterns},
        "q3": q3,
        "q4": q4,
        "q5": {
            "runs": q5_runs,
            "quantiles": q5_quantiles,
            "n_runs": len(q5_runs),
            "n_runs_new_states": sum(1 for row in q5_runs if row["penalty_evaluated_on_new_states"]),
        },
        "q6": q6,
        "phase1_m2": load_m2(repo),
        "amendment2_verdict": None,
        "isotropic_caveat": (
            "A null on uniform Mistake noise together with a GO on Amendment 2 is a "
            "contradiction to report. A null together with a NO-GO is the expected "
            "regime limit, not a refutation. Amendment 2 has not been scored. "
            "This caveat waits on that verdict."
        ),
        "families_started": started,
        "families_not_started": not_started,
        "stoc_seed_count_on_disk": stoc_disk,
    }
    return summary


def write_question_files(summary: dict, out_dir: Path, run_dir: Path) -> None:
    write_json(out_dir / "q1.json", {"label": LABEL, **summary["q1"]})
    write_json(out_dir / "q2.json", {"label": LABEL, **summary["q2"]})
    write_json(out_dir / "q3.json", {"label": LABEL, **summary["q3"]})
    if summary.get("q4") is not None:
        write_json(out_dir / "q4.json", {"label": LABEL, **summary["q4"]})
    write_json(out_dir / "q5.json", {"label": LABEL, **summary["q5"]})
    write_json(out_dir / "q6.json", {"label": LABEL, **summary["q6"]})
    write_json(out_dir / "summary.json", summary)
    records = load_run_dir(run_dir)
    stoc = {int(record["seed"]): record for record in records if record["family"] == "stoc_mistake"}
    plot_q2(stoc, out_dir / "figures" / "q2_collapse_warning.png")


def library_matches_score_rows() -> None:
    """Called by the unit test. Kept here so the comparison uses this module's scorer."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(2, 1), nn.Tanh())
    seg1 = np.array([[[0.2, -0.1]], [[0.4, 0.3]], [[-0.2, 0.5]]], dtype=np.float32)
    seg2 = np.array([[[-0.3, 0.2]], [[0.1, -0.4]], [[0.6, 0.1]]], dtype=np.float32)
    labels = np.array([0, 1, 0], dtype=np.int64)
    p = np.array([0.2, 0.4, 0.1], dtype=np.float64)
    state = influence_bundle((seg1, seg2), labels, p, model, damping="trace_frac")
    sa = np.array([[0.1, 0.2], [-0.4, 0.3], [0.7, -0.2], [0.0, 0.0]], dtype=np.float32)
    got = score_rows([model], [state], sa, batch=2)
    flap_b = ensemble_corrected_reward([model], [state], sa, comparator="flap", bound="bernstein_cs")
    normal = ensemble_corrected_reward([model], [state], sa, comparator="flap", bound="normal_z")
    zhu = ensemble_corrected_reward([model], [state], sa, comparator="zhu")
    sand = ensemble_corrected_reward([model], [state], sa, comparator="sandwich")
    enslcb = ensemble_corrected_reward([model], [state], sa, comparator="enslcb")
    if not np.allclose(got["reward"]["bernstein_cs"], flap_b, atol=1e-8):
        raise AssertionError("bernstein_cs diverges from ensemble_corrected_reward")
    if not np.allclose(got["reward"]["normal_z"], normal, atol=1e-8):
        raise AssertionError("normal_z diverges from ensemble_corrected_reward")
    if not np.allclose(got["reward"]["zhu"], zhu, atol=1e-8):
        raise AssertionError("zhu diverges from ensemble_corrected_reward")
    if not np.allclose(got["reward"]["sandwich"], sand, atol=1e-8):
        raise AssertionError("sandwich diverges from ensemble_corrected_reward")
    if not np.allclose(got["reward"]["enslcb"], enslcb, atol=1e-8):
        raise AssertionError("enslcb diverges from ensemble_corrected_reward")


def main() -> None:
    parser = argparse.ArgumentParser(description="FLAP offline replay")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run")
    run_p.add_argument("--family", required=True, choices=sorted(FAMILIES))
    run_p.add_argument("--seed", type=int, required=True)
    run_p.add_argument("--out", type=Path, required=True)
    run_p.add_argument("--exp", type=Path, default=ROOT / "BPref" / "exp")
    run_p.add_argument("--threads", type=int, default=4)
    agg = sub.add_parser("aggregate")
    agg.add_argument("--run-dir", type=Path, default=ROOT / "results" / "flap_replay" / "runs")
    agg.add_argument("--out-dir", type=Path, default=ROOT / "results" / "flap_replay")
    report_p = sub.add_parser("report")
    report_p.add_argument("--summary", type=Path, default=ROOT / "results" / "flap_replay" / "summary.json")
    report_p.add_argument("--out", type=Path, default=ROOT / "results" / "flap_replay" / "REPORT.md")
    args = parser.parse_args()
    if args.cmd == "run":
        torch.set_num_threads(max(1, int(args.threads)))
        family = FAMILIES[args.family]
        payload = run_seed(family, args.seed, args.exp)
        write_json(args.out, payload)
        return
    if args.cmd == "aggregate":
        summary = build_summary(args.run_dir, ROOT)
        write_question_files(summary, args.out_dir, args.run_dir)
        print(json.dumps({"pass_rule": summary["pass_rule"], "q1_clause": summary["q1"]["q1_clause"], "q2_clause": summary["q2"]["q2_clause"]}))
        return
    summary = json.loads(args.summary.read_text())
    args.out.write_text(render_report(summary))


if __name__ == "__main__":
    main()
