#!/usr/bin/env python3
"""Score the phase-2 determinism check against the original Stoc Mistake runs.

The criterion is results/PHASE2_PREREG.md §3, applied separately to each job
under results/PHASE2_PREREG_AMENDMENT1_HISTENV_2026-10-08.md. This is a
pre-specified comparison. It is not a hypothesis test and it has no p-value.

Comparison set: train.csv rows with step <= 500000, sorted by step.
The step sets must be identical. At each step the parsed float64 values of
true_episode_reward must be equal. The absolute tolerance is 0. The first
diverging step is the smallest step present on only one side, or whose
absolute difference is greater than 0.

A rerun whose maximum step is below 490000, or which has fewer than 20
episodes, is incomplete. Incomplete is not reproduced and is not a diverging
step. A job with any incomplete seed is not entered in Amendment 1's table.

E2 is the §4 definition: the mean of true_episode_reward over the last twenty
training episodes after sorting by step, and that mean below 100. E2 is a
descriptive by-product. It does not enter the determinism verdict.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCHEDULE = (
    ROOT
    / "BPref/exp/walker_walk/H1024_L2_lr0.0005"
    / "teacher_b-1_g1_m0.2_s0_e0/label_smooth_0.0/schedule_0"
)
RUN_SUFFIX = (
    "init1000_unsup9000_inter20000_maxfeed1000_seg50_acttanh_"
    "Rlr0.0003_Rbatch100_Rupdate50_en3_sample0_large_batch10"
)
ORIGINAL_TAG = "PEBBLE_nullspace_stoc_mistake_m0.2_fb1000"
SEEDS = (21053, 21055, 21051, 21052)
STEP_LIMIT = 500_000
INCOMPLETE_MAX_STEP = 490_000
MIN_EPISODES = 20
E2_THRESHOLD = 100.0
HASH_RE = re.compile(r"[0-9a-f]{40}")

# Closed phase-2 arms. This scorer must not open them.
FORBIDDEN = (
    "PEBBLE_phase2_control",
    "PEBBLE_phase2_rime",
    "PEBBLE_phase2_oracle",
    "PEBBLE_phase2_btmatched",
)

VARIANTS = (
    {
        "id": "histenv",
        "role": "primary",
        "tag": "PEBBLE_phase2_determinism_histenv_m0.2_fb1000",
        "job_id": "12862554",
        "pythonhashseed": None,
        "label": "historical-environment",
    },
    {
        "id": "hashseed",
        "role": "secondary",
        "tag": "PEBBLE_phase2_determinism_m0.2_fb1000",
        "job_id": "12862555",
        "pythonhashseed": "0",
        "label": "PYTHONHASHSEED=0",
    },
)

REPORT_ROW1 = (
    "The code is equivalent to the Stoc path at this tolerance. "
    "The opened 2/10 versus 0/50 E2 gap is then attributable to the seeds."
)
REPORT_ROW2 = (
    "Attribute that divergence to hash seeding. "
    "Report the first diverging step of each diverging seed on the "
    "PYTHONHASHSEED=0 job."
)
REPORT_ROW3 = (
    "The primary comparison diverged. "
    "Report the first diverging step of each diverging historical seed. "
    "Code equivalence is not established. This is not a rate difference."
)
REPORT_ROW4 = (
    "Report the first diverging step of each diverging seed on each job. "
    "Conclude code or hardware nondeterminism. This is not a rate difference."
)
REPORT_INCOMPLETE = (
    "A job with any incomplete seed is reported as incomplete for that job. "
    "It is not entered in the table as reproduced or diverged."
)

SCORES_PATH = ROOT / "results" / "phase2" / "phase2_determinism_scores.json"
RESULTS_PATH = ROOT / "results" / "PHASE2_DETERMINISM_RESULTS.md"


class DuplicateStepError(ValueError):
    """The locked one-value-per-step comparison is undefined."""


def assert_allowed(path: Path) -> None:
    text = path.as_posix()
    for token in FORBIDDEN:
        if token in text:
            raise RuntimeError(f"refusing phase-2 arm path: {path}")


def run_directory(tag: str, seed: int) -> Path:
    if seed not in SEEDS:
        raise ValueError(f"seed {seed} is outside the determinism set")
    directory = SCHEDULE / f"{tag}_{RUN_SUFFIX}_seed{seed}"
    assert_allowed(directory)
    return directory


def sha256_file(path: Path) -> str:
    assert_allowed(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_step(text: str) -> int:
    value = np.float64(text.strip())
    if not np.isfinite(value):
        raise ValueError(f"non-finite step {text!r}")
    as_int = int(value)
    if np.float64(as_int) != value:
        raise ValueError(f"non-integral step {text!r}")
    return as_int


def parse_reward(text: str) -> np.float64:
    value = np.float64(text.strip())
    return value


def load_train(path: Path) -> tuple[np.ndarray, np.ndarray]:
    assert_allowed(path)
    frame = pd.read_csv(path, usecols=["step", "true_episode_reward"], dtype=str)
    steps = np.array([parse_step(item) for item in frame["step"]], dtype=np.int64)
    rewards = np.array(
        [parse_reward(item) for item in frame["true_episode_reward"]],
        dtype=np.float64,
    )
    return steps, rewards


def load_shipped_commit(path: Path) -> dict[str, Any]:
    assert_allowed(path)
    payload = json.loads(path.read_text())
    raw = payload.get("git_hash")
    if raw is None:
        return {
            "shipped_commit": None,
            "provenance_ok": False,
            "provenance_reason": "git_hash is null",
        }
    if not isinstance(raw, str) or HASH_RE.fullmatch(raw) is None:
        return {
            "shipped_commit": raw if isinstance(raw, str) else None,
            "provenance_ok": False,
            "provenance_reason": "git_hash is not 40 hexadecimal characters",
        }
    return {
        "shipped_commit": raw,
        "provenance_ok": True,
        "provenance_reason": None,
    }


def exact(value: np.float64 | float | None) -> str | None:
    if value is None:
        return None
    number = np.float64(value)
    if not np.isfinite(number):
        return str(number)
    return repr(float(number))


def episode_summary(steps: np.ndarray, rewards: np.ndarray) -> dict[str, Any]:
    n_episodes = int(steps.size)
    max_step = int(steps.max()) if n_episodes else None
    incomplete = n_episodes < MIN_EPISODES or max_step is None or max_step < INCOMPLETE_MAX_STEP
    summary: dict[str, Any] = {
        "n_episodes": n_episodes,
        "max_step": max_step,
        "incomplete": incomplete,
        "final_return": None,
        "e2": None,
        "file_order_final_return": None,
        "file_order_disagrees": None,
    }
    if incomplete:
        return summary
    order = np.argsort(steps, kind="mergesort")
    ordered = pd.Series(np.asarray(rewards, dtype=np.float64)).iloc[order]
    file_order = pd.Series(np.asarray(rewards, dtype=np.float64))
    final_return = float(ordered.iloc[-MIN_EPISODES:].mean())
    file_order_return = float(file_order.iloc[-MIN_EPISODES:].mean())
    if not np.isfinite(final_return):
        summary["incomplete"] = True
        summary["final_return"] = exact(final_return)
        return summary
    summary["final_return"] = exact(final_return)
    summary["e2"] = bool(final_return < E2_THRESHOLD)
    summary["file_order_final_return"] = exact(file_order_return)
    summary["file_order_disagrees"] = bool(file_order_return != final_return)
    return summary


def comparison_subset(
    steps: np.ndarray, rewards: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mask = steps <= STEP_LIMIT
    return steps[mask], rewards[mask]


def reward_by_step(steps: np.ndarray, rewards: np.ndarray) -> dict[int, np.float64]:
    if steps.size == 0:
        return {}
    order = np.argsort(steps, kind="mergesort")
    ordered_steps = steps[order]
    ordered_rewards = rewards[order]
    if int(np.unique(ordered_steps).size) != int(ordered_steps.size):
        duplicated = ordered_steps[:-1][ordered_steps[1:] == ordered_steps[:-1]]
        raise DuplicateStepError(sorted({int(step) for step in duplicated}))
    return {
        int(step): np.float64(reward)
        for step, reward in zip(ordered_steps, ordered_rewards)
    }


def values_equal(left: np.float64, right: np.float64) -> bool:
    """Float64 equality at absolute tolerance 0.

    Finite values are equal exactly when the absolute difference is 0.
    A non-finite value is not equal to anything, including itself, so it
    counts as a diverging step rather than slipping past ``abs(diff) > 0``.
    """
    return bool(left == right)


def first_divergence(
    original_steps: np.ndarray,
    original_rewards: np.ndarray,
    rerun_steps: np.ndarray,
    rerun_rewards: np.ndarray,
) -> dict[str, Any]:
    original = reward_by_step(*comparison_subset(original_steps, original_rewards))
    rerun = reward_by_step(*comparison_subset(rerun_steps, rerun_rewards))
    only_original = sorted(set(original) - set(rerun))
    only_rerun = sorted(set(rerun) - set(original))
    unequal: list[int] = []
    max_abs = 0.0
    saw_nonfinite = False
    for step in sorted(set(original) & set(rerun)):
        left = original[step]
        right = rerun[step]
        if values_equal(left, right):
            continue
        unequal.append(step)
        if np.isfinite(left) and np.isfinite(right):
            max_abs = max(max_abs, float(abs(left - right)))
        else:
            saw_nonfinite = True
    result: dict[str, Any] = {
        "n_comparison_rows_original": len(original),
        "n_comparison_rows_rerun": len(rerun),
        "n_steps_only_original": len(only_original),
        "n_steps_only_rerun": len(only_rerun),
        "n_steps_value_differ": len(unequal),
        "max_abs_diff": None if saw_nonfinite else exact(max_abs),
        "first_diverging_step": None,
        "original_value": None,
        "rerun_value": None,
        "original_present": None,
        "rerun_present": None,
        "reproduced": False,
    }
    candidates = only_original + only_rerun + unequal
    if not candidates:
        result["reproduced"] = True
        return result
    step = min(candidates)
    result["first_diverging_step"] = step
    result["original_present"] = step in original
    result["rerun_present"] = step in rerun
    if step in original:
        result["original_value"] = exact(original[step])
    if step in rerun:
        result["rerun_value"] = exact(rerun[step])
    return result


def _as_float64(series: pd.Series) -> np.ndarray | None:
    try:
        return np.array([np.float64(str(item).strip()) for item in series], dtype=np.float64)
    except (ValueError, TypeError):
        return None


def _column_equal(left: pd.Series, right: pd.Series) -> bool:
    left_num = _as_float64(left)
    right_num = _as_float64(right)
    if left_num is not None and right_num is not None:
        return bool(np.array_equal(left_num, right_num))
    return bool(left.astype(str).equals(right.astype(str)))


def differing_columns(original: Path, rerun: Path) -> list[str]:
    """Columns that differ after sorting both files by step.

    This is a recorded check. It is not the locked criterion, and a difference
    here does not change a reproduced or diverged verdict.
    """
    assert_allowed(original)
    assert_allowed(rerun)
    left = pd.read_csv(original, dtype=str)
    right = pd.read_csv(rerun, dtype=str)
    if list(left.columns) != list(right.columns):
        return ["<column set>"]
    if "step" not in left.columns:
        return ["<step>"]
    left = left.assign(_step=left["step"].map(parse_step)).sort_values(
        "_step", kind="mergesort"
    )
    right = right.assign(_step=right["step"].map(parse_step)).sort_values(
        "_step", kind="mergesort"
    )
    if not np.array_equal(left["_step"].to_numpy(), right["_step"].to_numpy()):
        return ["<step alignment>"]
    differ = []
    for column in left.columns:
        if column == "_step":
            continue
        if not _column_equal(left[column], right[column]):
            differ.append(column)
    return differ


def registered_grid(steps: np.ndarray) -> bool:
    expected = np.arange(2000, STEP_LIMIT, 1000, dtype=np.int64)
    compared, _ = comparison_subset(steps, np.zeros(steps.size, dtype=np.float64))
    order = np.argsort(compared, kind="mergesort")
    return bool(np.array_equal(compared[order], expected))


def seed_verdict(incomplete: bool, comparison: dict[str, Any]) -> str:
    if incomplete:
        return "incomplete"
    if comparison["reproduced"]:
        return "reproduced"
    return "diverged"


def job_status(verdicts: list[str]) -> str:
    if any(item == "incomplete" for item in verdicts):
        return "incomplete"
    if any(item == "diverged" for item in verdicts):
        return "diverged"
    if verdicts and all(item == "reproduced" for item in verdicts):
        return "reproduced"
    raise ValueError(f"unscorable verdicts: {verdicts}")


def interpretation(historical: str, hashseed: str) -> dict[str, Any]:
    """Amendment 1 report table. Incomplete jobs are not entered."""
    if historical == "incomplete" or hashseed == "incomplete":
        return {
            "entered_in_table": False,
            "table_rows": [],
            "sentences": [REPORT_INCOMPLETE],
        }
    if historical == "reproduced" and hashseed == "reproduced":
        return {"entered_in_table": True, "table_rows": [1], "sentences": [REPORT_ROW1]}
    if historical == "reproduced" and hashseed == "diverged":
        return {
            "entered_in_table": True,
            "table_rows": [1, 2],
            "sentences": [REPORT_ROW1, REPORT_ROW2],
        }
    if historical == "diverged" and hashseed == "reproduced":
        return {"entered_in_table": True, "table_rows": [3], "sentences": [REPORT_ROW3]}
    if historical == "diverged" and hashseed == "diverged":
        return {"entered_in_table": True, "table_rows": [4], "sentences": [REPORT_ROW4]}
    raise ValueError(f"unscorable job pair: {historical}, {hashseed}")


def _value_phrase(present: bool | None, value: str | None, side: str) -> str:
    if not present:
        return f"the {side} has no row at that step"
    return f"the {side} true_episode_reward is {value}"


def divergence_sentence(seed: int, row: dict[str, Any]) -> str:
    comparison = row["comparison"]
    step = comparison["first_diverging_step"]
    original = _value_phrase(
        comparison["original_present"], comparison["original_value"], "original"
    )
    rerun = _value_phrase(
        comparison["rerun_present"], comparison["rerun_value"], "rerun"
    )
    return (
        f"Seed {seed} diverged. The first diverging step is {step}; "
        f"{original}; {rerun}."
    )


def score() -> dict[str, Any]:
    opened: list[str] = []
    originals: dict[int, dict[str, Any]] = {}
    for seed in SEEDS:
        directory = run_directory(ORIGINAL_TAG, seed)
        train_path = directory / "train.csv"
        steps, rewards = load_train(train_path)
        opened.append(train_path.relative_to(ROOT).as_posix())
        summary = episode_summary(steps, rewards)
        originals[seed] = {
            "seed": seed,
            "tag": ORIGINAL_TAG,
            "train_csv": train_path.relative_to(ROOT).as_posix(),
            "train_sha256": sha256_file(train_path),
            "registered_grid": registered_grid(steps),
            "summary": summary,
            "steps": steps,
            "rewards": rewards,
        }

    variant_rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        per_seed = []
        for seed in SEEDS:
            directory = run_directory(variant["tag"], seed)
            train_path = directory / "train.csv"
            versions_path = directory / "versions.json"
            steps, rewards = load_train(train_path)
            shipped = load_shipped_commit(versions_path)
            opened.extend(
                [
                    train_path.relative_to(ROOT).as_posix(),
                    versions_path.relative_to(ROOT).as_posix(),
                ]
            )
            summary = episode_summary(steps, rewards)
            original = originals[seed]
            comparison = first_divergence(
                original["steps"], original["rewards"], steps, rewards
            )
            verdict = seed_verdict(summary["incomplete"], comparison)
            original_e2 = original["summary"]["e2"]
            rerun_e2 = summary["e2"]
            columns = differing_columns(ROOT / original["train_csv"], train_path)
            per_seed.append(
                {
                    "seed": seed,
                    "verdict": verdict,
                    "tag": variant["tag"],
                    "job_id": variant["job_id"],
                    "train_csv": train_path.relative_to(ROOT).as_posix(),
                    "versions_json": versions_path.relative_to(ROOT).as_posix(),
                    "train_sha256": sha256_file(train_path),
                    "versions_sha256": sha256_file(versions_path),
                    "shipped_commit": shipped["shipped_commit"],
                    "provenance_ok": shipped["provenance_ok"],
                    "provenance_reason": shipped["provenance_reason"],
                    "summary": summary,
                    "comparison": comparison,
                    "columns_differing_from_original": columns,
                    "e2_matches_original": (
                        None
                        if original_e2 is None or rerun_e2 is None
                        else bool(original_e2 == rerun_e2)
                    ),
                }
            )
        variant_rows.append(
            {
                "id": variant["id"],
                "role": variant["role"],
                "label": variant["label"],
                "tag": variant["tag"],
                "job_id": variant["job_id"],
                "pythonhashseed": variant["pythonhashseed"],
                "status": job_status([row["verdict"] for row in per_seed]),
                "seeds": per_seed,
            }
        )

    by_id = {row["id"]: row for row in variant_rows}
    reading = interpretation(by_id["histenv"]["status"], by_id["hashseed"]["status"])
    original_public = []
    for seed in SEEDS:
        item = originals[seed]
        original_public.append(
            {
                "seed": seed,
                "tag": item["tag"],
                "train_csv": item["train_csv"],
                "train_sha256": item["train_sha256"],
                "registered_grid": item["registered_grid"],
                "summary": item["summary"],
            }
        )
    payload = {
        "criterion": {
            "source": "results/PHASE2_PREREG.md §3",
            "amendment": "results/PHASE2_PREREG_AMENDMENT1_HISTENV_2026-10-08.md",
            "step_limit": STEP_LIMIT,
            "absolute_tolerance": 0,
            "incomplete_max_step_below": INCOMPLETE_MAX_STEP,
            "min_episodes": MIN_EPISODES,
            "e2_threshold_below": E2_THRESHOLD,
        },
        "copy": {
            "script": "tools/phase2_determinism_copy.sh",
            "script_commit": "c00c4c6",
            "date": "2026-10-13",
            "n_files_reported_by_script": 16,
        },
        "originals": original_public,
        "variants": variant_rows,
        "interpretation": reading,
        "opened_paths": opened,
    }
    payload["audit_note"] = audit_note(payload)
    return payload


def _seed_clause(row: dict[str, Any]) -> str:
    seed = row["seed"]
    verdict = row["verdict"]
    commit = row["shipped_commit"]
    if verdict == "reproduced":
        return f"seed {seed} reproduced (SHIPPED_COMMIT {commit})"
    if verdict == "incomplete":
        summary = row["summary"]
        return (
            f"seed {seed} is incomplete "
            f"(n_episodes={summary['n_episodes']}, max_step={summary['max_step']}; "
            f"SHIPPED_COMMIT {commit})"
        )
    return divergence_sentence(seed, row) + f" SHIPPED_COMMIT {commit}."


def audit_note(payload: dict[str, Any]) -> str:
    by_id = {row["id"]: row for row in payload["variants"]}
    historical = by_id["histenv"]
    hashseed = by_id["hashseed"]
    hist_bits = "; ".join(_seed_clause(row) for row in historical["seeds"])
    hash_bits = "; ".join(_seed_clause(row) for row in hashseed["seeds"])
    sentences = " ".join(payload["interpretation"]["sentences"])
    return (
        "Dated note, 2026-10-13. Item 3 was scored from the phase-2 determinism "
        "reruns copied that day by tools/phase2_determinism_copy.sh at c00c4c6 "
        "(16 files; jobs 12862554 and 12862555). The comparison is "
        "results/PHASE2_DETERMINISM_RESULTS.md, produced by "
        "tools/score_phase2_determinism.py. "
        f"Historical-environment job 12862554: {hist_bits}. "
        f"PYTHONHASHSEED=0 job 12862555: {hash_bits}. "
        f"{sentences} "
        "The audit's post-hoc Fisher figures stay post-hoc. This rerun does not "
        "replace them with a rate test."
    )


def _fmt_e2(summary: dict[str, Any]) -> str:
    if summary["incomplete"]:
        return (
            f"incomplete (n_episodes={summary['n_episodes']}, "
            f"max_step={summary['max_step']}), so E2 is undefined"
        )
    label = "E2" if summary["e2"] else "not E2"
    return f"final return {summary['final_return']}, {label}"


def render_markdown(payload: dict[str, Any]) -> str:
    by_id = {row["id"]: row for row in payload["variants"]}
    lines = [
        "# Phase-2 determinism results",
        "",
        "Scored on 2026-10-13 under `results/PHASE2_PREREG.md` §3 and "
        "`results/PHASE2_PREREG_AMENDMENT1_HISTENV_2026-10-08.md`. "
        "The historical-environment job is the primary comparison. "
        "The `PYTHONHASHSEED=0` job is secondary. "
        "This is a pre-specified comparison. It has no p-value.",
        "",
        "Josh ran `tools/phase2_determinism_copy.sh` at `c00c4c6` on 2026-10-13. "
        "The script printed that it copied and verified 16 phase-2 determinism files. "
        "Primary job 12862554 is tag `PEBBLE_phase2_determinism_histenv_m0.2_fb1000` "
        "and does not export `PYTHONHASHSEED`. "
        "Secondary job 12862555 is tag `PEBBLE_phase2_determinism_m0.2_fb1000` "
        "and exports `PYTHONHASHSEED=0`. "
        "Seeds, in array order, are 21053, 21055, 21051, and 21052. "
        "The originals are the already-opened Stoc Mistake runs "
        "`PEBBLE_nullspace_stoc_mistake_m0.2_fb1000` for those seeds. "
        "The five phase-2 arms stayed closed.",
        "",
        "Every number below is written by `tools/score_phase2_determinism.py` "
        "from the `train.csv` comparison and from each rerun `versions.json`. "
        "The machine-readable record is `results/phase2/phase2_determinism_scores.json`.",
        "",
        "## Criterion",
        "",
        "For each seed, sort the original `train.csv` and the rerun `train.csv` "
        "by `step`. The comparison set is every row with `step` <= 500000. "
        "The step sets must be identical. At each step, the parsed float64 values "
        "of `true_episode_reward` must be equal. The absolute tolerance is 0. "
        "The first diverging step is the smallest step that is present on only "
        "one side, or whose absolute difference is greater than 0. "
        "A rerun whose maximum `step` is below 490000, or which has fewer than "
        "20 episodes, is incomplete. Incomplete is not reproduced and is not a "
        "diverging step.",
        "",
        "## Per seed",
        "",
    ]
    for variant in payload["variants"]:
        lines.append(f"### {variant['label']} ({variant['role']}, job {variant['job_id']})")
        lines.append("")
        lines.append(
            f"Job status: {variant['status']}. Tag `{variant['tag']}`."
        )
        lines.append("")
        for row in variant["seeds"]:
            commit = row["shipped_commit"]
            provenance = (
                "The `git_hash` field is 40 hexadecimal characters."
                if row["provenance_ok"]
                else f"Provenance: {row['provenance_reason']}."
            )
            if row["verdict"] == "reproduced":
                body = (
                    f"Seed {row['seed']} reproduced. "
                    f"The comparison sets each have "
                    f"{row['comparison']['n_comparison_rows_original']} rows "
                    f"and the parsed float64 rewards are equal at every shared step. "
                    f"SHIPPED_COMMIT `{commit}`. {provenance}"
                )
            elif row["verdict"] == "incomplete":
                summary = row["summary"]
                body = (
                    f"Seed {row['seed']} is incomplete: "
                    f"n_episodes={summary['n_episodes']}, max_step={summary['max_step']}. "
                    f"Incomplete is not reproduced and is not a diverging step. "
                    f"SHIPPED_COMMIT `{commit}`. {provenance}"
                )
            else:
                comparison = row["comparison"]
                body = (
                    f"Seed {row['seed']} diverged. "
                    f"The first diverging step is {comparison['first_diverging_step']}. "
                    f"Original value: {comparison['original_value'] if comparison['original_present'] else 'absent'}. "
                    f"Rerun value: {comparison['rerun_value'] if comparison['rerun_present'] else 'absent'}. "
                    f"Steps only on the original: {comparison['n_steps_only_original']}. "
                    f"Steps only on the rerun: {comparison['n_steps_only_rerun']}. "
                    f"Shared steps whose float64 rewards differ: "
                    f"{comparison['n_steps_value_differ']}. "
                    f"SHIPPED_COMMIT `{commit}`. {provenance}"
                )
            lines.append(body)
            lines.append("")
    lines.extend(
        [
            "## Amendment 1 report",
            "",
        ]
    )
    reading = payload["interpretation"]
    if reading["entered_in_table"]:
        rows = ", ".join(str(item) for item in reading["table_rows"])
        lines.append(f"Table rows applied: {rows}.")
        lines.append("")
    for sentence in reading["sentences"]:
        lines.append(sentence)
        lines.append("")
    lines.extend(["## E2, descriptive", ""])
    lines.append(
        "E2 is the mean of `true_episode_reward` over the last twenty training "
        "episodes after sorting by `step`, and that mean is below 100. "
        "Each rerun is reported against its original only. "
        "This section does not change the determinism verdict and it is not a rate test."
    )
    lines.append("")
    originals = {item["seed"]: item for item in payload["originals"]}
    for seed in SEEDS:
        original = originals[seed]["summary"]
        parts = [f"Seed {seed}. Original: {_fmt_e2(original)}."]
        for variant in payload["variants"]:
            row = next(item for item in variant["seeds"] if item["seed"] == seed)
            match = row["e2_matches_original"]
            if match is None:
                relation = "The E2 label cannot be compared because a side is incomplete."
            elif match:
                relation = "The E2 label matches the original."
            else:
                relation = "The E2 label differs from the original."
            parts.append(
                f"{variant['label']}: {_fmt_e2(row['summary'])}. {relation}"
            )
        lines.append(" ".join(parts))
        lines.append("")
    file_order_flags = []
    for item in payload["originals"]:
        file_order_flags.append(item["summary"]["file_order_disagrees"])
    for variant in payload["variants"]:
        for row in variant["seeds"]:
            file_order_flags.append(row["summary"]["file_order_disagrees"])
    comparable = [flag for flag in file_order_flags if flag is not None]
    if comparable and not any(comparable):
        lines.append(
            "On every complete series scored here, the last-twenty mean in file "
            "order equals the last-twenty mean after sorting by step."
        )
        lines.append("")
    elif any(comparable):
        lines.append(
            "At least one complete series has a last-twenty mean in file order "
            "that differs from the mean after sorting by step. "
            "The E2 label above uses the step-sorted mean."
        )
        lines.append("")
    grid_ok = all(item["registered_grid"] for item in payload["originals"])
    if grid_ok:
        lines.append(
            "Each original comparison set is 498 rows at steps 2000, 3000, ..., 499000, "
            "the grid stated in §3."
        )
    else:
        failed = [
            str(item["seed"])
            for item in payload["originals"]
            if not item["registered_grid"]
        ]
        lines.append(
            "The original comparison set departs from the §3 grid "
            "(steps 2000, 3000, ..., 499000) on seeds " + ", ".join(failed) + ". "
            "The verdict above still compares each rerun with its own original."
        )
    lines.append("")
    column_sets = [
        tuple(row["columns_differing_from_original"])
        for variant in payload["variants"]
        for row in variant["seeds"]
    ]
    if column_sets and all(item == ("duration",) for item in column_sets):
        lines.append(
            "After sorting each pair on step, `duration` is the only column "
            "whose parsed values differ. The locked comparison does not use "
            "`duration`."
        )
    else:
        rendered = []
        for variant in payload["variants"]:
            for row in variant["seeds"]:
                names = ", ".join(row["columns_differing_from_original"]) or "none"
                rendered.append(f"{variant['id']} seed {row['seed']}: {names}")
        lines.append(
            "Columns that differ after sorting on step, which is a check "
            "outside the locked criterion: " + "; ".join(rendered) + "."
        )
    lines.append("")
    lines.extend(
        [
            "## Ready / Not evidence yet / To claim",
            "",
            "**Ready:** the locked comparison of these four seeds on both determinism "
            "jobs, the SHIPPED_COMMIT of each rerun, and the Amendment 1 report "
            "sentence selected by that comparison.",
            "",
            "**Not evidence yet:** a collapse-rate difference. The audit's Fisher "
            "figures stay post-hoc. The five phase-2 arms are still closed, and "
            "this file does not score them.",
            "",
            "**To claim a finding:** a rate claim still needs the pre-specified, "
            "independently seeded replication in item 4 of "
            "`results/review/PROTOCOL_AUDIT_STOC_VS_PLANB.md`. "
            "The determinism report above is the resolution of item 3 only.",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(payload: dict[str, Any]) -> None:
    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORES_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    RESULTS_PATH.write_text(render_markdown(payload))


def main() -> int:
    payload = score()
    write_outputs(payload)
    for variant in payload["variants"]:
        for row in variant["seeds"]:
            extra = ""
            if row["verdict"] == "diverged":
                extra = f" step={row['comparison']['first_diverging_step']}"
            print(
                f"{variant['id']} seed {row['seed']} {row['verdict']}{extra} "
                f"SHIPPED_COMMIT={row['shipped_commit']}"
            )
    print("INTERPRETATION:", " ".join(payload["interpretation"]["sentences"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
