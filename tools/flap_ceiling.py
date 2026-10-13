#!/usr/bin/env python3
"""Flip-correction ceiling on the Stoc Mistake development runs.

Exploratory. The answer rules are results/flap_replay/diagnostic/CEILING_PLAN.md.
This file imports nsd.flap, tools/flap_replay.py, and tools/flap_diag.py and
does not modify them. It does not write PLAN.md, REPORT.md, DIAGNOSTIC.md, or
CEILING_PLAN.md, and it refuses any phase-2 path.

CPU use is capped at four threads. r_flat is a score. r_seg1 and r_seg2 are
used only to mark flips and to write the corrected label.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nsd.flap import (  # noqa: E402
    FOLD_LR_DEFAULT,
    FOLD_STEPS_DEFAULT,
    fit_preference_module,
    last_linear,
)

LABEL = "EXPLORATORY"
THREADS = 4
VARIANTS = ("rhat", "stored_refit", "corrected_refit")
METRIC_KEYS = ("segment_spearman", "episode_spearman")
WIRING_ATOL = 1e-5
PRIMARY_METRIC = "segment_spearman"
LOCKED_NAMES = ("PLAN.md", "REPORT.md", "DIAGNOSTIC.md", "CEILING_PLAN.md")


def _load(name: str, path: Path):
    existing = sys.modules.get(name)
    if existing is not None and getattr(existing, "__file__", None) == str(path):
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


diag = _load("flap_diag", ROOT / "tools" / "flap_diag.py")
replay = diag.replay


def limit_threads() -> None:
    torch.set_num_threads(THREADS)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def assert_ceiling_path(path: Path) -> None:
    replay.assert_allowed(path)
    name = Path(path).name
    if name in LOCKED_NAMES:
        raise RuntimeError(f"refusing a locked file: {path}")


def num(value) -> str:
    if value is None:
        return "null"
    return json.dumps(value)


def training_labels(stored: np.ndarray, r_seg1: np.ndarray, r_seg2: np.ndarray) -> dict:
    """Stored hard labels, and the same labels with each trained flip corrected.

    A flip is ``true_flip_mask``. Training pairs are stored labels that are
    exactly 0 or 1. A flip outside that set is counted and is not corrected.
    """
    y = np.asarray(stored, dtype=np.float64).reshape(-1)
    left = np.asarray(r_seg1, dtype=np.float64).reshape(-1)
    right = np.asarray(r_seg2, dtype=np.float64).reshape(-1)
    if left.shape != y.shape or right.shape != y.shape:
        raise ValueError("stored labels and segment returns must share a length")
    _keep, flip = diag.true_flip_mask(y, left, right)
    hard = np.flatnonzero((y == 0.0) | (y == 1.0))
    stored_labels = y[hard].astype(np.int64)
    rational = np.where(left < right, 1, 0).astype(np.int64)
    changed = flip[hard]
    corrected = stored_labels.copy()
    corrected[changed] = rational[hard][changed]
    untrained = flip.copy()
    untrained[hard] = False
    if int(changed.sum()) and not np.all(corrected[changed] != stored_labels[changed]):
        raise RuntimeError("a corrected flip did not change its label")
    if np.any(corrected[~changed] != stored_labels[~changed]):
        raise RuntimeError("a non-flip label changed")
    return {
        "index": hard,
        "stored": stored_labels,
        "corrected": corrected,
        "n_pairs": int(y.size),
        "n_hard": int(hard.size),
        "n_flip": int(np.count_nonzero(flip)),
        "n_changed": int(np.count_nonzero(changed)),
        "n_untrained_flips": int(np.count_nonzero(untrained)),
    }


def refit_members(models, seg1: np.ndarray, seg2: np.ndarray, index: np.ndarray, labels: np.ndarray):
    """Last-layer refit from the saved head. Trunk frozen. Not a reinitialization."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    rows = np.asarray(index).reshape(-1)
    if y.size != rows.size:
        raise ValueError("labels and the training index must share a length")
    if y.size == 0:
        raise ValueError("refit has no hard labels")
    left = np.asarray(seg1)[rows]
    right = np.asarray(seg2)[rows]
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
            y,
            steps=FOLD_STEPS_DEFAULT,
            lr=FOLD_LR_DEFAULT,
            seed=0,
        )
        cloned.eval()
        refit.append(cloned)
    return refit


def score_models(models, path: Path) -> dict:
    """Segment and episode Spearman of the ensemble mean against r_flat."""
    assert_ceiling_path(path)
    raw = replay.load_npz_keys(path, ("sa_flat", "episode_starts", "episode_lengths", "step", "r_flat"))
    sa = np.asarray(raw["sa_flat"])
    starts = np.asarray(raw["episode_starts"]).reshape(-1)
    lengths = np.asarray(raw["episode_lengths"]).reshape(-1)
    if int(lengths.sum()) != int(sa.shape[0]):
        raise ValueError(f"{path} episode lengths do not cover sa_flat")
    truth = np.asarray(raw["r_flat"], dtype=np.float64).reshape(-1)
    if truth.shape[0] != sa.shape[0]:
        raise ValueError(f"{path} r_flat length does not match sa_flat")
    predicted = replay.rbar_rows(models, sa)
    true_segments = replay.segment_sums(truth, starts, lengths)
    pred_segments = replay.segment_sums(predicted, starts, lengths)
    true_episodes = replay.episode_returns(truth, starts, lengths)
    pred_episodes = replay.episode_returns(predicted, starts, lengths)
    return {
        "step": int(np.asarray(raw["step"]).reshape(-1)[0]),
        "n_steps": int(sa.shape[0]),
        "n_segments": int(true_segments.size),
        "n_episodes": int(true_episodes.size),
        "segment_spearman": replay.spearman(true_segments, pred_segments),
        "episode_spearman": replay.spearman(true_episodes, pred_episodes),
    }


def _finite(value) -> bool:
    if value is None:
        return False
    return bool(math.isfinite(float(value)))


def run_mean(archives: list[dict], variant: str, key: str) -> float | None:
    values = [row["variants"][variant][key] for row in archives]
    finite = [float(value) for value in values if _finite(value)]
    if not finite:
        return None
    return float(np.mean(np.asarray(finite, dtype=np.float64)))


def strict_mean(values: list[float | None]) -> float | None:
    """Unweighted mean. A missing or non-finite entry makes the mean a gap."""
    if not values or any(not _finite(value) for value in values):
        return None
    return float(np.mean(np.asarray([float(value) for value in values], dtype=np.float64)))


def wiring_check(scored: dict[int, float | None], committed_archives: list[dict]) -> dict:
    missing = []
    deltas = []
    for row in committed_archives:
        step = int(row["step"])
        if step not in scored:
            missing.append(step)
            continue
        got = scored[step]
        expected = (row.get("spearman") or {}).get("rhat")
        if not _finite(got) and not _finite(expected):
            continue
        if not _finite(got) or not _finite(expected):
            deltas.append(float("inf"))
            continue
        deltas.append(abs(float(got) - float(expected)))
    max_delta = float(max(deltas)) if deltas else 0.0
    ok = not missing and math.isfinite(max_delta) and max_delta <= WIRING_ATOL
    return {
        "ok": bool(ok),
        "max_abs_delta": None if not math.isfinite(max_delta) else max_delta,
        "missing_steps": missing,
        "n_compared": int(len(committed_archives) - len(missing)),
    }


def apply_reading(means: dict, gap: bool) -> dict:
    """Locked rule. Equality does not clear. A gap is not an answer."""
    empty = {
        "evaluated": False,
        "answer": None,
        "effect": None,
        "corrected_clears_rhat": None,
    }
    if gap:
        return empty
    rhat = means.get("rhat")
    stored = means.get("stored_refit")
    corrected = means.get("corrected_refit")
    if not _finite(rhat) or not _finite(stored) or not _finite(corrected):
        return empty
    clears = float(corrected) > float(rhat)
    if not clears:
        return {
            "evaluated": True,
            "answer": "no",
            "effect": "ceiling_not_above_rhat",
            "corrected_clears_rhat": False,
        }
    effect = "correction" if float(corrected) > float(stored) else "refit"
    return {
        "evaluated": True,
        "answer": "yes",
        "effect": effect,
        "corrected_clears_rhat": True,
    }


def _variant_row(scored: dict) -> dict:
    return {key: scored[key] for key in METRIC_KEYS}


def _committed_path(seed: int) -> Path:
    path = ROOT / "results" / "flap_replay" / "runs" / f"stoc_mistake_seed{int(seed)}.json"
    assert_ceiling_path(path)
    return path


def score_seed(seed: int, exp_root: Path) -> dict:
    family = replay.FAMILIES["stoc_mistake"]
    if int(seed) not in family.seeds:
        raise ValueError(f"seed {seed} is outside the Stoc Mistake block")
    run_dir = replay.find_run(exp_root, family.experiment, int(seed))
    if run_dir is None:
        raise FileNotFoundError(f"stoc mistake seed {seed} is missing under {exp_root}")
    assert_ceiling_path(run_dir)
    ckpt = replay.checkpoint_dir(run_dir)
    pref_path = ckpt / "prefbuf_190000.npz"
    assert_ceiling_path(pref_path)
    pref = replay.load_method_preferences(pref_path)
    r1, r2 = replay.load_segment_returns(pref_path)
    labels = training_labels(pref["buffer_label"], r1, r2)
    models = replay.load_ensemble(ckpt)
    archives = replay.archive_paths(ckpt, post_freeze=True)
    if not archives:
        raise FileNotFoundError(f"seed {seed} has no post-freeze archive")
    print(f"[{seed}] r-hat on {len(archives)} archives", flush=True)
    rhat_rows = []
    for step, path in archives:
        row = score_models(models, path)
        if int(row["step"]) != int(step):
            raise RuntimeError(f"{path} step {row['step']} does not match its name")
        rhat_rows.append(row)
    committed = json.loads(_committed_path(seed).read_text())
    check = wiring_check(
        {int(row["step"]): row["segment_spearman"] for row in rhat_rows},
        list(committed.get("archives") or []),
    )
    if not check["ok"]:
        raise RuntimeError(f"seed {seed} r-hat diverges from the committed replay: {check}")
    print(
        f"[{seed}] refit stored labels ({labels['n_hard']} pairs, {labels['n_changed']} flips)",
        flush=True,
    )
    stored_models = refit_members(
        models, pref["buffer_seg1"], pref["buffer_seg2"], labels["index"], labels["stored"]
    )
    stored_rows = [score_models(stored_models, path) for _step, path in archives]
    del stored_models
    print(f"[{seed}] refit corrected labels", flush=True)
    corrected_models = refit_members(
        models, pref["buffer_seg1"], pref["buffer_seg2"], labels["index"], labels["corrected"]
    )
    corrected_rows = [score_models(corrected_models, path) for _step, path in archives]
    del corrected_models
    packed = []
    for rhat, stored, corrected in zip(rhat_rows, stored_rows, corrected_rows):
        if int(rhat["step"]) != int(stored["step"]) or int(rhat["step"]) != int(corrected["step"]):
            raise RuntimeError(f"seed {seed} archive steps diverged")
        packed.append(
            {
                "step": int(rhat["step"]),
                "n_steps": int(rhat["n_steps"]),
                "n_segments": int(rhat["n_segments"]),
                "n_episodes": int(rhat["n_episodes"]),
                "variants": {
                    "rhat": _variant_row(rhat),
                    "stored_refit": _variant_row(stored),
                    "corrected_refit": _variant_row(corrected),
                },
            }
        )
    means = {
        variant: {key: run_mean(packed, variant, key) for key in METRIC_KEYS} for variant in VARIANTS
    }
    return {
        "label": LABEL,
        "seed": int(seed),
        "run_dir": str(run_dir),
        "n_pairs": labels["n_pairs"],
        "n_hard": labels["n_hard"],
        "n_flip": labels["n_flip"],
        "n_changed": labels["n_changed"],
        "n_untrained_flips": labels["n_untrained_flips"],
        "n_archives": len(packed),
        "wiring": check,
        "run_mean": means,
        "archives": packed,
    }


def _seed_gap(record: dict) -> bool:
    if int(record["n_untrained_flips"]) != 0:
        return True
    segment = record["run_mean"]
    return any(not _finite(segment[variant][PRIMARY_METRIC]) for variant in VARIANTS)


def aggregate(records: list[dict]) -> dict:
    by_seed = {int(record["seed"]): record for record in records}
    expected = list(replay.STOC_SEEDS)
    missing = [int(seed) for seed in expected if int(seed) not in by_seed]
    present = [by_seed[int(seed)] for seed in expected if int(seed) in by_seed]
    gap_seeds = [int(record["seed"]) for record in present if _seed_gap(record)]
    gap = bool(missing or gap_seeds or len(present) != len(expected))
    segment = {
        variant: strict_mean([record["run_mean"][variant][PRIMARY_METRIC] for record in present])
        if not gap
        else None
        for variant in VARIANTS
    }
    episode_values = {
        variant: [record["run_mean"][variant]["episode_spearman"] for record in present] for variant in VARIANTS
    }
    episode_gap = gap or any(any(not _finite(value) for value in values) for values in episode_values.values())
    episode = {
        variant: None if episode_gap else strict_mean(episode_values[variant]) for variant in VARIANTS
    }
    above_rhat = 0
    above_stored = 0
    for record in present:
        corrected = record["run_mean"]["corrected_refit"][PRIMARY_METRIC]
        rhat = record["run_mean"]["rhat"][PRIMARY_METRIC]
        stored = record["run_mean"]["stored_refit"][PRIMARY_METRIC]
        if _finite(corrected) and _finite(rhat) and float(corrected) > float(rhat):
            above_rhat += 1
        if _finite(corrected) and _finite(stored) and float(corrected) > float(stored):
            above_stored += 1
    reading = apply_reading(segment, gap)
    return {
        "label": LABEL,
        "question": (
            "If every flipped label were corrected, would the reward track true "
            "return better than r-hat on post-freeze states?"
        ),
        "seeds": expected,
        "missing_seeds": missing,
        "gap_seeds": gap_seeds,
        "gap": gap,
        "mean": {"segment": segment, "episode": episode},
        "reading": reading,
        "descriptive": {
            "n_seeds": len(present),
            "n_seeds_corrected_above_rhat": above_rhat,
            "n_seeds_corrected_above_stored": above_stored,
            "n_changed": [int(record["n_changed"]) for record in present],
            "n_hard": [int(record["n_hard"]) for record in present],
            "n_flip": [int(record["n_flip"]) for record in present],
            "wiring_max_abs_delta": [
                record["wiring"]["max_abs_delta"] for record in present
            ],
        },
        "per_seed": {str(int(record["seed"])): _public_seed(record) for record in present},
    }


def _public_seed(record: dict) -> dict:
    return {
        "n_pairs": record["n_pairs"],
        "n_hard": record["n_hard"],
        "n_flip": record["n_flip"],
        "n_changed": record["n_changed"],
        "n_untrained_flips": record["n_untrained_flips"],
        "n_archives": record["n_archives"],
        "wiring_max_abs_delta": record["wiring"]["max_abs_delta"],
        "run_mean": record["run_mean"],
        "archives": record["archives"],
    }


def render(summary: dict) -> str:
    segment = summary["mean"]["segment"]
    episode = summary["mean"]["episode"]
    reading = summary["reading"]
    descriptive = summary["descriptive"]
    lines = [
        "# FLAP ceiling",
        "",
        (
            "Label: EXPLORATORY. Development data only, the ten Stoc Mistake runs. "
            "The P5 failure stands. This note does not change PLAN.md, REPORT.md, or DIAGNOSTIC.md."
        ),
        "",
        (
            "The question is whether correcting every flipped label makes the reward "
            "track true segment return better than r-hat. The metric is the Q1 segment "
            f"Spearman. The reported means are {num(segment['rhat'])} for r-hat, "
            f"{num(segment['stored_refit'])} for the stored-label refit, and "
            f"{num(segment['corrected_refit'])} for the corrected-label refit. "
            "The keys are mean.segment.rhat, mean.segment.stored_refit, and "
            "mean.segment.corrected_refit."
        ),
        "",
    ]
    if not reading["evaluated"]:
        lines.append(
            "The reading is not applied. A seed is missing or has no finite segment "
            f"mean, or a flip was left untrained. Gap seeds: {summary['gap_seeds']}. "
            f"Missing seeds: {summary['missing_seeds']}."
        )
    elif reading["answer"] == "no":
        lines.append(
            "The corrected-label mean is not strictly greater than r-hat. The answer "
            "is no. Correcting every flipped label does not make the reward track true "
            "return better than r-hat, so no flip-correction method can improve Q1 on these runs."
        )
    elif reading["effect"] == "correction":
        lines.append(
            "The corrected-label mean is strictly greater than r-hat and strictly "
            "greater than the stored-label refit. The answer is yes, and the reading "
            "is a correction effect."
        )
    else:
        lines.append(
            "The corrected-label mean is strictly greater than r-hat and is not "
            "strictly greater than the stored-label refit. The answer is yes on the "
            "r-hat comparison, and the reading is a refit effect. The extra last-layer "
            "steps moved the score, and changing the flipped labels did not add a further gain."
        )
    lines.extend(
        [
            "",
            (
                "The stored-label refit is the control for those extra steps. It does "
                f"not enter the yes/no against r-hat. Its mean is {num(segment['stored_refit'])}. "
                f"The reading effect is {json.dumps(reading['effect'])}."
            ),
            "",
            (
                "Corrected run means sit above r-hat on "
                f"{num(descriptive['n_seeds_corrected_above_rhat'])} of the scored seeds, "
                "and above the stored-label refit on "
                f"{num(descriptive['n_seeds_corrected_above_stored'])}. "
                "Those counts are descriptive. The answer uses the cross-seed mean. "
                f"Trained pairs per seed are {json.dumps(descriptive['n_hard'])}. "
                f"Labels changed per seed are {json.dumps(descriptive['n_changed'])}. "
                f"Flips per seed are {json.dumps(descriptive['n_flip'])}."
            ),
            "",
            (
                "Episode Spearman is stored beside the reading and does not change it. "
                f"The episode means are {num(episode['rhat'])} for r-hat, "
                f"{num(episode['stored_refit'])} for the stored-label refit, and "
                f"{num(episode['corrected_refit'])} for the corrected-label refit."
            ),
            "",
            (
                "The r-hat wiring check against the committed replay has max absolute "
                f"deltas {json.dumps(descriptive['wiring_max_abs_delta'])}."
            ),
            "",
            "## Ready",
            "",
            (
                "The ceiling code, the per-seed JSON, and ceiling.json are the record "
                "of this pass. The fitter is nsd.flap.fit_preference_module at "
                "FOLD_STEPS_DEFAULT, FOLD_LR_DEFAULT, and seed 0, starting from the saved last layer."
            ),
            "",
            "## Not evidence yet",
            "",
            (
                "This is the development set the replay already used. The P5 failure "
                "stands. The refit trains the last linear layer for the locked step "
                "count and leaves the trunk frozen, so the answer is about that procedure. "
                "A from-scratch retrain on corrected labels was not run."
            ),
            "",
            "## To claim a finding",
            "",
            (
                "A finding would need a pre-registered correction on new Stoc Mistake "
                "runs, at the paper seed count, with Q1 segment Spearman as the endpoint. "
                "Another pass over these ten buffers cannot confirm it."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _shard(out_dir: Path, seed: int) -> Path:
    directory = out_dir / "ceiling_seeds"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"seed{int(seed)}.json"


def run(exp_root: Path, out_dir: Path, seeds: tuple[int, ...], resume: bool) -> dict:
    assert_ceiling_path(exp_root)
    assert_ceiling_path(out_dir)
    limit_threads()
    records = []
    for seed in seeds:
        path = _shard(out_dir, int(seed))
        assert_ceiling_path(path)
        if resume and path.is_file():
            print(f"[{seed}] resume", flush=True)
            records.append(json.loads(path.read_text()))
            continue
        started = time.perf_counter()
        record = score_seed(int(seed), exp_root)
        record["seconds"] = float(time.perf_counter() - started)
        replay.write_json(path, record)
        records.append(json.loads(path.read_text()))
    if list(seeds) != list(replay.STOC_SEEDS):
        return {"partial": True, "seeds": [int(record["seed"]) for record in records]}
    summary = aggregate(records)
    summary_path = out_dir / "ceiling.json"
    note_path = out_dir / "CEILING.md"
    assert_ceiling_path(summary_path)
    assert_ceiling_path(note_path)
    replay.write_json(summary_path, summary)
    note_path.write_text(render(json.loads(summary_path.read_text())))
    return summary


def main() -> None:
    limit_threads()
    parser = argparse.ArgumentParser(description="FLAP flip-correction ceiling")
    parser.add_argument("--exp-root", type=Path, default=None)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "flap_replay" / "diagnostic",
    )
    parser.add_argument("--seeds", type=int, nargs="*", default=list(replay.STOC_SEEDS))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    exp_root = args.exp_root if args.exp_root is not None else diag.default_exp()
    summary = run(exp_root, args.out_dir, tuple(args.seeds), bool(args.resume))
    reading = summary.get("reading") or {}
    print(
        json.dumps(
            {
                "answer": reading.get("answer"),
                "effect": reading.get("effect"),
                "segment": (summary.get("mean") or {}).get("segment"),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
