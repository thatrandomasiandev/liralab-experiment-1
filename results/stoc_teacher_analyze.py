#!/usr/bin/env python3
"""F-STOC analysis. Rules are the committed prereg and the 2026-09-28 amendment.

Where they differ, the amendment governs. The primary contrast is A80 versus M.
The collapse rule is the roll-20 rule, not E2. No base-rate, held-out, Plan B,
Phase 1, oracle, or planted run is opened.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from nsd.stats import fisher_exact, newcombe_diff_interval, wilson_interval

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "BPref" / "exp"
STAGE_A = ROOT / "results" / "gauge" / "test1p_stage_a.json"
STAGE_B = ROOT / "results" / "gauge" / "test1p_stage_b_scores.json"
MEASURED = ROOT / "results" / "stoc_teacher_measured.json"
RESULTS_MD = ROOT / "results" / "STOC_TEACHER_RESULTS.md"
FIG_DIR = ROOT / "results" / "figures"

# Amendment, "Arms (revised)": seeds and roles.
ARMS = ("M", "A80", "S_match")
SEEDS = {
    "M": list(range(21051, 21061)),
    "A80": list(range(21061, 21071)),
    "S_match": list(range(21071, 21081)),
}
EXPERIMENT = {
    "M": "PEBBLE_nullspace_stoc_mistake_m0.2_fb1000",
    "A80": "PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000",
    "S_match": "PEBBLE_nullspace_stoc_beta0.25_fb1000",
}
# Hydra path encodes teacher_beta and teacher_eps_mistake. For A80 the job
# passes teacher_beta=-1 and teacher_eps_mistake=0; bt_matched then bisects β_t.
PATH_BETA = {"M": -1.0, "A80": -1.0, "S_match": 0.25}
PATH_EPS = {"M": 0.2, "A80": 0.0, "S_match": 0.0}
SHARED_TOKENS = (
    "init1000_unsup9000_inter20000_maxfeed1000_seg50_acttanh_"
    "Rlr0.0003_Rbatch100_Rupdate50_en3_sample0_large_batch10"
)
SCHEDULE_ROOTS = {
    "M": EXP
    / "walker_walk/H1024_L2_lr0.0005/teacher_b-1_g1_m0.2_s0_e0/label_smooth_0.0/schedule_0",
    "A80": EXP
    / "walker_walk/H1024_L2_lr0.0005/teacher_b-1_g1_m0.0_s0_e0/label_smooth_0.0/schedule_0",
    "S_match": EXP
    / "walker_walk/H1024_L2_lr0.0005/teacher_b0.25_g1_m0.0_s0_e0/label_smooth_0.0/schedule_0",
}
TEACHER_RE = re.compile(
    r"teacher_b(?P<beta>-?[0-9.]+)_g(?P<gamma>[0-9.]+)_m(?P<eps>[0-9.]+)"
    r"_s(?P<skip>[0-9.]+)_e(?P<equal>[0-9.]+)"
)
SEED_RE = re.compile(r"_seed(\d+)$")
FORBIDDEN = ("baserate", "heldout", "planb", "PEBBLE_rime", "phase1", "oracle", "planted")

QUOTE_COLLAPSE = (
    "Failure = first env step ≥ 150000 where the rolling mean over the last "
    "20 training episodes of true episode return (train.csv true_episode_reward; "
    "fallback causal_window.csv true_return) is < 100."
)
QUOTE_PASS = (
    "Primary PASS: p̂_S > p̂_M and one-sided Fisher p < 0.05. "
    "Primary FAIL: p̂_S ≤ p̂_M, or one-sided p ≥ 0.05."
)
QUOTE_AMEND_CONTRAST = (
    "Primary contrast: collapse rate(A80) vs rate(M), n=10 each."
)
QUOTE_AMEND_PASS = (
    "PASS / FAIL: as parent (point estimate A80 > M and one-sided Fisher p < 0.05 "
    "→ PASS; else FAIL; underpowered null stated honestly)."
)
QUOTE_ACC = (
    "If |teacher_acc_cum(M) − teacher_acc_cum(A80)| > 0.02 at end of labeling "
    "(or final logged cum), the primary comparison is reported as "
    "“accuracy not matched” with the observed gap."
)
QUOTE_DOSE = (
    "Dropped from this batch: parent S_high (fixed β=0.5). Dose check moves to a "
    "possible later arm: bt_matched with target_acc=0.90 (new seeds; not part of this array)."
)
QUOTE_POOL = (
    "Optional pooled M ∪ base-rate S1 — secondary only (different seeds; parent note stands)."
)

OPENED: list[str] = []
_ROLL = None
_COLLAPSE = None


def _forbid(path: Path) -> None:
    text = str(path)
    for part in FORBIDDEN:
        if part in text:
            raise RuntimeError(f"refusing forbidden path {path}")


def _open_text(path: Path) -> str:
    _forbid(path)
    OPENED.append(str(path.relative_to(ROOT)))
    return path.read_text()


def _read_csv(path: Path) -> pd.DataFrame:
    _forbid(path)
    OPENED.append(str(path.relative_to(ROOT)))
    return pd.read_csv(path)


def _collapse_fns():
    global _ROLL, _COLLAPSE
    if _ROLL is None:
        path = ROOT / "results" / "probe_nullspace_drift.py"
        spec = importlib.util.spec_from_file_location("probe_nullspace_drift", path)
        if spec is None or spec.loader is None:
            raise RuntimeError("cannot load collapse helpers")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _ROLL = module.add_roll20_true
        _COLLAPSE = module.collapse_step_from_train
    return _ROLL, _COLLAPSE


def collapse_step(frame: pd.DataFrame, value_col: str) -> float | None:
    """Full-run roll-20 rule. Rows are sorted by step. Not truncated at 260000."""
    add_roll20_true, collapse_step_from_train = _collapse_fns()
    rows = frame.loc[:, ["step", value_col]].copy()
    rows = rows.rename(columns={value_col: "true_return"})
    rows = rows.sort_values(["step"], kind="mergesort").reset_index(drop=True)
    return collapse_step_from_train(add_roll20_true(rows))


def e1_truncated(frame: pd.DataFrame) -> float | None:
    """Stage B's E1 window. Used only in the synthetic contrast, not as the endpoint."""
    rows = frame.loc[frame["step"] <= 260000, ["step", "true_episode_reward"]].copy()
    return collapse_step(rows, "true_episode_reward")


def e2_last20(frame: pd.DataFrame) -> dict:
    """Same definition Stage B scored: mean of the last twenty episodes < 100."""
    ordered = frame.sort_values(["step"], kind="mergesort")
    n = int(len(ordered))
    max_step = float(ordered["step"].max()) if n else float("nan")
    if n < 20 or not math.isfinite(max_step) or max_step < 490000:
        return {
            "incomplete": True,
            "n_episodes": n,
            "max_step": max_step,
            "last20_mean": None,
            "e2": None,
        }
    tail = ordered["true_episode_reward"].iloc[-20:]
    file_tail = frame["true_episode_reward"].iloc[-20:]
    mean = float(tail.mean())
    file_mean = float(file_tail.mean())
    return {
        "incomplete": False,
        "n_episodes": n,
        "max_step": max_step,
        "last20_mean": mean,
        "file_order_last20_mean": file_mean,
        "file_order_disagrees": file_mean != mean,
        "e2": bool(mean < 100.0),
        "final_episode_return": float(ordered["true_episode_reward"].iloc[-1]),
    }


def _series(low_after: int | None, high_before: int | None) -> pd.DataFrame:
    steps = [10000 * i for i in range(1, 51)]
    values = []
    for step in steps:
        if low_after is not None and step > low_after:
            values.append(40.0)
        elif high_before is not None and step < high_before:
            values.append(40.0)
        elif low_after is None and high_before is None:
            values.append(40.0)
        else:
            values.append(250.0)
    return pd.DataFrame({"step": steps, "true_episode_reward": values})


def synthetic_gate() -> dict:
    """Fire on a planted series. Stay silent on a constant series. No run files."""
    planted = _series(None, None)
    constant = pd.DataFrame(
        {"step": [10000 * i for i in range(1, 51)], "true_episode_reward": [250.0] * 50}
    )
    early = _series(None, 150000)
    late = _series(260000, None)
    planted_step = collapse_step(planted, "true_episode_reward")
    constant_step = collapse_step(constant, "true_episode_reward")
    early_step = collapse_step(early, "true_episode_reward")
    late_step = collapse_step(late, "true_episode_reward")
    late_e1 = e1_truncated(late)
    planted_e2 = e2_last20(planted)
    constant_e2 = e2_last20(constant)
    fired = planted_step is not None and planted_e2["e2"] is True
    silent = constant_step is None and constant_e2["e2"] is False
    # The full-run rule must see a collapse that starts only after 260000.
    # E1, which stops at 260000, must not. Early lows that are gone by 150000 must not fire.
    distinguishes = late_step is not None and late_e1 is None and early_step is None
    if not fired or not silent or not distinguishes:
        raise RuntimeError("collapse self-test failed; refusing to open run files")
    return {
        "quote": QUOTE_COLLAPSE,
        "planted_collapse_step": planted_step,
        "planted_e2": planted_e2["e2"],
        "planted_last20": planted_e2["last20_mean"],
        "constant_collapse_step": constant_step,
        "constant_e2": constant_e2["e2"],
        "constant_last20": constant_e2["last20_mean"],
        "early_low_collapse_step": early_step,
        "late_low_collapse_step": late_step,
        "late_low_e1_truncated_at_260000": late_e1,
        "fired": fired,
        "silent": silent,
        "full_run_differs_from_e1_truncation": distinguishes,
    }


def _binom(k: int, n: int, p: Fraction) -> Fraction:
    return Fraction(math.comb(n, k)) * (p ** k) * ((1 - p) ** (n - k))


def exact_power() -> dict:
    """Exact power of the pre-registered test at n = 10 per arm.

    Reject iff k_A80 > k_M and one-sided Fisher p < 0.05 on
    [[k_A80, 10 - k_A80], [k_M, 10 - k_M]], alternative greater.
    Power is the sum of the independent binomial probabilities on that set.
    """
    region = []
    for k_a in range(11):
        for k_m in range(11):
            if k_a <= k_m:
                continue
            table = np.array([[k_a, 10 - k_a], [k_m, 10 - k_m]])
            _odds, p_value = fisher_exact(table, alternative="greater")
            if p_value < 0.05:
                region.append({"k_a80": k_a, "k_m": k_m, "p": p_value})
    gaps = [row["k_a80"] - row["k_m"] for row in region]

    def power_at(p_a: Fraction, p_m: Fraction) -> Fraction:
        total = Fraction(0)
        for row in region:
            total += _binom(row["k_a80"], 10, p_a) * _binom(row["k_m"], 10, p_m)
        return total

    grid = [
        ("1/1", "0/1", Fraction(1), Fraction(0)),
        ("4/5", "1/5", Fraction(4, 5), Fraction(1, 5)),
        ("3/5", "1/5", Fraction(3, 5), Fraction(1, 5)),
        ("1/2", "1/10", Fraction(1, 2), Fraction(1, 10)),
        ("2/5", "1/10", Fraction(2, 5), Fraction(1, 10)),
        ("1/5", "1/5", Fraction(1, 5), Fraction(1, 5)),
        ("1/2", "1/2", Fraction(1, 2), Fraction(1, 2)),
        ("1/10", "1/10", Fraction(1, 10), Fraction(1, 10)),
    ]
    powers = []
    for label_a, label_m, p_a, p_m in grid:
        value = power_at(p_a, p_m)
        powers.append(
            {
                "p_a80": label_a,
                "p_m": label_m,
                "power_fraction": f"{value.numerator}/{value.denominator}",
                "power_float": float(value),
            }
        )
    return {
        "formula": (
            "Reject iff k_A80 > k_M and scipy.stats.fisher_exact "
            "alternative=greater p < 0.05. "
            "Power = sum over that (k_A80, k_M) of "
            "Bin(k_A80; 10, p_A80) Bin(k_M; 10, p_M), independent arms, exact rational arithmetic."
        ),
        "assumptions": (
            "Independent Binomial(n=10) collapses. No accuracy-mismatch penalty. "
            "The point-estimate clause is k_A80 > k_M because both arms have n=10."
        ),
        "n_rejecting_tables": len(region),
        "min_count_gap": min(gaps) if gaps else None,
        "rejecting_tables": region,
        "grid": powers,
    }


def predata() -> dict:
    synthetic = synthetic_gate()
    power = exact_power()
    return {"synthetic": synthetic, "power": power}


def _arm_for_seed(seed: int) -> str | None:
    for arm, seeds in SEEDS.items():
        if seed in seeds:
            return arm
    return None


def _parse_float(text: str) -> float:
    return float(text)


def discover() -> list[dict]:
    found = []
    skipped_names = []
    for arm, root in SCHEDULE_ROOTS.items():
        if not root.is_dir():
            found.append({"arm_expected_root": arm, "missing_root": str(root)})
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            name = child.name
            if not name.startswith("PEBBLE_nullspace_stoc_"):
                skipped_names.append(name)
                continue
            seed_m = SEED_RE.search(name)
            seed = int(seed_m.group(1)) if seed_m else None
            if seed is None or not (21051 <= seed <= 21080):
                skipped_names.append(name)
                continue
            found.append({"path": child, "dirname": name, "seed": seed, "listed_under": arm})
    return found, skipped_names


def _versions(run: Path) -> dict:
    path = run / "versions.json"
    if not path.is_file():
        return {"missing": True}
    payload = json.loads(_open_text(path))
    return payload


def _reached_500k(run: Path) -> dict:
    files = []
    for member in range(3):
        name = f"reward_model_500000_{member}.pt"
        loc = run / name
        if not loc.is_file():
            loc = run / "checkpoints" / name
        files.append({"name": name, "present": loc.is_file(), "path": str(loc)})
    return {"members_present": all(item["present"] for item in files), "files": files}


def integrity_one(entry: dict) -> dict:
    run: Path = entry["path"]
    seed = int(entry["seed"])
    arm = _arm_for_seed(seed)
    text = str(run)
    teacher = TEACHER_RE.search(text)
    deviations = []
    if arm is None:
        deviations.append("seed outside 21051-21080")
    exp = EXPERIMENT.get(arm) if arm else None
    if exp is None or not entry["dirname"].startswith(exp + "_"):
        deviations.append(
            f"dirname {entry['dirname']} does not start with {exp}"
        )
    if teacher is None:
        deviations.append("teacher_b/g/m/s/e not in path")
        beta = eps = gamma = skip = equal = None
    else:
        beta = _parse_float(teacher.group("beta"))
        gamma = _parse_float(teacher.group("gamma"))
        eps = _parse_float(teacher.group("eps"))
        skip = _parse_float(teacher.group("skip"))
        equal = _parse_float(teacher.group("equal"))
        if arm and beta != PATH_BETA[arm]:
            deviations.append(f"path beta {beta} != {PATH_BETA[arm]}")
        if arm and eps != PATH_EPS[arm]:
            deviations.append(f"path eps {eps} != {PATH_EPS[arm]}")
        if gamma != 1.0 or skip != 0.0 or equal != 0.0:
            deviations.append(f"gamma/skip/equal = {gamma}/{skip}/{equal}")
    if SHARED_TOKENS not in entry["dirname"]:
        deviations.append("shared hydra tokens differ from the job")
    if "H1024_L2_lr0.0005" not in text:
        deviations.append("hidden size / lr path differs")
    if entry["listed_under"] != arm:
        deviations.append(
            f"directory sits under the {entry['listed_under']} schedule root, seed block is {arm}"
        )
    config = run / ".hydra" / "config.yaml"
    config_present = config.is_file()
    if not config_present:
        deviations.append("per-run .hydra/config.yaml absent")
    versions = _versions(run)
    if versions.get("missing"):
        deviations.append("versions.json absent")
    else:
        if int(versions.get("seed", -1)) != seed:
            deviations.append(
                f"versions.json seed {versions.get('seed')} != directory seed {seed}"
            )
        if versions.get("deterministic_cfg") is not True:
            deviations.append(f"deterministic_cfg={versions.get('deterministic_cfg')}")
        if versions.get("cubLAS_workspace") != ":4096:8":
            deviations.append(f"cubLAS_workspace={versions.get('cubLAS_workspace')}")
        if versions.get("git_hash") is None:
            deviations.append("versions.json git_hash is null")
        # teacher_mode, beta, eps, target_acc are not fields of versions.json.
        for key in ("teacher_mode", "teacher_beta", "teacher_eps_mistake", "target_acc"):
            if key not in versions:
                deviations.append(f"versions.json has no {key}")
    final = _reached_500k(run)
    if not final["members_present"]:
        deviations.append("reward_model_500000_{0,1,2}.pt not all present")
    return {
        "arm": arm,
        "seed": seed,
        "dirname": entry["dirname"],
        "path_beta": beta,
        "path_eps": eps,
        "path_gamma": gamma,
        "path_skip": skip,
        "path_equal": equal,
        "config_yaml_present": config_present,
        "versions_seed": versions.get("seed"),
        "deterministic_cfg": versions.get("deterministic_cfg"),
        "reached_500k_checkpoint": final["members_present"],
        "deviations": deviations,
    }


def _header(path: Path) -> list[str]:
    _forbid(path)
    OPENED.append(str(path.relative_to(ROOT)) + "#header")
    with path.open() as handle:
        line = handle.readline().strip()
    return line.split(",")


def load_returns(run: Path) -> tuple[pd.DataFrame, str]:
    train = run / "train.csv"
    if train.is_file() and train.stat().st_size > 0:
        frame = _read_csv(train)
        if "step" in frame.columns and "true_episode_reward" in frame.columns:
            return frame, "train.csv:true_episode_reward"
    causal = run / "causal_window.csv"
    if causal.is_file() and causal.stat().st_size > 0:
        frame = _read_csv(causal)
        if "step" in frame.columns and "true_return" in frame.columns:
            renamed = frame.rename(columns={"true_return": "true_episode_reward"})
            return renamed, "causal_window.csv:true_return"
    raise RuntimeError(f"{run} has neither train.csv true_episode_reward nor causal fallback")


def _acc_rows(frame: pd.DataFrame) -> dict:
    if "teacher_acc_cum" not in frame.columns:
        return {"missing_column": True}
    finite = frame[np.isfinite(frame["teacher_acc_cum"].to_numpy(dtype=float))]
    if finite.empty:
        return {"missing_column": False, "n_finite": 0}
    final = finite.iloc[-1]
    if "total_feedback" in frame.columns:
        peak = float(frame["total_feedback"].max())
        hit = frame[frame["total_feedback"] == peak]
        end_row = hit.iloc[0]
        end_defined = True
    else:
        end_row = final
        peak = None
        end_defined = False
    nontie = None
    if {"teacher_n_batch", "teacher_ties"}.issubset(frame.columns):
        nontie = float((frame["teacher_n_batch"] - frame["teacher_ties"]).sum())
    beta = frame["teacher_beta_t"] if "teacher_beta_t" in frame.columns else None
    beta_finite = None
    n_finite_beta = None
    n_unique_beta = None
    beta_min = None
    beta_max = None
    if beta is not None:
        values = beta.to_numpy(dtype=float)
        mask = np.isfinite(values)
        n_finite_beta = int(mask.sum())
        if n_finite_beta:
            finite_beta = values[mask]
            beta_min = float(finite_beta.min())
            beta_max = float(finite_beta.max())
            n_unique_beta = int(np.unique(finite_beta).size)
        beta_finite = n_finite_beta == len(values)
    return {
        "missing_column": False,
        "n_rows": int(len(frame)),
        "n_finite": int(len(finite)),
        "final_step": float(final["step"]),
        "final_cum": float(final["teacher_acc_cum"]),
        "end_labeling_defined": end_defined,
        "end_labeling_step": float(end_row["step"]),
        "end_labeling_cum": float(end_row["teacher_acc_cum"]),
        "end_labeling_feedback": None if peak is None else float(peak),
        "nontie_sum": nontie,
        "beta_n_finite": n_finite_beta,
        "beta_all_finite": beta_finite,
        "beta_n_unique": n_unique_beta,
        "beta_min": beta_min,
        "beta_max": beta_max,
        "curve_step": [float(v) for v in finite["step"].tolist()],
        "curve_cum": [float(v) for v in finite["teacher_acc_cum"].tolist()],
    }


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _weighted(rows: list[dict], key: str) -> float | None:
    num = 0.0
    den = 0.0
    for row in rows:
        weight = row.get("nontie_sum")
        value = row.get(key)
        if weight is None or value is None or not math.isfinite(weight) or weight <= 0:
            return None
        num += weight * float(value)
        den += weight
    if den <= 0:
        return None
    return num / den


def accuracy_label(gap: float | None) -> str:
    """Amendment: gap > 0.02 is “accuracy not matched”; gap ≤ 0.02 is matched.

    A missing gap cannot show ≤ 0.02, so it is reported as not matched.
    """
    if gap is None or not math.isfinite(gap) or gap > 0.02:
        return "accuracy not matched"
    return "matched"


def fisher_contrast(k_a80: int, k_m: int, n: int = 10) -> dict:
    table = np.array([[k_a80, n - k_a80], [k_m, n - k_m]], dtype=int)
    odds_g, p_g = fisher_exact(table, alternative="greater")
    odds_2, p_2 = fisher_exact(table, alternative="two-sided")
    p_a, lo_a, hi_a = wilson_interval(k_a80, n)
    p_m, lo_m, hi_m = wilson_interval(k_m, n)
    diff, dlo, dhi = newcombe_diff_interval(k_a80, n, k_m, n)
    point_higher = p_a > p_m
    passed = bool(point_higher and p_g < 0.05)
    return {
        "table_rows": "A80, M",
        "table_cols": "collapse, not",
        "table": table.tolist(),
        "k_a80": k_a80,
        "k_m": k_m,
        "n": n,
        "p_a80": p_a,
        "wilson_a80": [lo_a, hi_a],
        "p_m": p_m,
        "wilson_m": [lo_m, hi_m],
        "diff_a80_minus_m": diff,
        "newcombe": [dlo, dhi],
        "odds_greater": odds_g,
        "p_greater": p_g,
        "odds_two_sided": odds_2,
        "p_two_sided": p_2,
        "point_higher": point_higher,
        "verdict": "PASS" if passed else "FAIL",
        "underpowered_null": bool(point_higher and p_g >= 0.05),
    }


def _quantile(values: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q))


def stage_b_stoc() -> dict[tuple[str, int], dict]:
    payload = json.loads(_open_text(STAGE_B))
    out = {}
    for event in payload["events"]:
        experiment = str(event["experiment"])
        if not experiment.startswith("PEBBLE_nullspace_stoc_"):
            continue
        out[(experiment, int(event["seed"]))] = event
    return out


def stage_a_stoc() -> list[dict]:
    payload = json.loads(_open_text(STAGE_A))
    return [
        run
        for run in payload["runs"]
        if str(run["experiment"]).startswith("PEBBLE_nullspace_stoc_")
    ]


def _chi_block(run: dict) -> dict:
    primary = run["curves"]["primary"]
    return {
        "seed": int(run["seed"]),
        "experiment": run["experiment"],
        "incomplete": bool(run["incomplete"]),
        "chi_tau": run["chi_tau"],
        "chi_mag": run["chi_mag"],
        "primary_tau": {key: primary["tau"][key] for key in ("0.5", "1", "2", "4")},
        "primary_mag": {key: primary["mag"][key] for key in ("0.5", "1", "2", "4")},
        "tau_matches_multiple_1": run["chi_tau"] == primary["tau"]["1"],
        "mag_matches_multiple_1": run["chi_mag"] == primary["mag"]["1"],
    }


def memorization_one(run: Path, arm: str, seed: int) -> dict:
    from nsd.memorization import analyze_checkpoint

    checkpoint_dir = run / "checkpoints"
    try:
        result = analyze_checkpoint(checkpoint_dir, role=arm, seed=seed, bias=None)
    except Exception as exc:  # noqa: BLE001 — report the failure, do not invent the fraction
        return {"seed": seed, "arm": arm, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "seed": seed,
        "arm": arm,
        "n_nontied": result.n_nontied,
        "n_ties": result.n_ties,
        "n_flipped": result.n_flipped,
        "n_reproduced": result.n_reproduced,
        "reproduction_fraction": result.reproduction_fraction,
        "realized_accuracy": result.realized_accuracy,
        "error": None,
    }


def _fmt(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return "nonfinite"
        return repr(float(value))
    return str(value)


def _write_figures(payload: dict) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    colors = {"M": "#1f3a5f", "A80": "#b45309", "S_match": "#0f6e56"}
    labels = {"M": "M Mistake ε=0.2", "A80": "A80 bt_matched 0.80", "S_match": "S_match β=0.25"}

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for arm in ARMS:
        curves = [row["accuracy"] for row in payload["runs"] if row["arm"] == arm]
        if not curves or any(item.get("missing_column") for item in curves):
            continue
        steps = curves[0]["curve_step"]
        if any(item["curve_step"] != steps for item in curves):
            for item in curves:
                ax.plot(item["curve_step"], item["curve_cum"], color=colors[arm], alpha=0.35, lw=1)
            continue
        stack = np.vstack([item["curve_cum"] for item in curves])
        mean = stack.mean(axis=0)
        for item in curves:
            ax.plot(item["curve_step"], item["curve_cum"], color=colors[arm], alpha=0.25, lw=1)
        ax.plot(steps, mean, color=colors[arm], lw=2.0, label=labels[arm])
    ax.set_xlabel("env step")
    ax.set_ylabel("teacher_acc_cum")
    ax.set_ylim(0.5, 1.0)
    ax.legend(frameon=False)
    ax.set_title("Realized cumulative teacher accuracy")
    fig.tight_layout()
    path = FIG_DIR / "stoc_teacher_accuracy.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(str(path.relative_to(ROOT)))

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0), sharex=True)
    multiples = ["0.5", "1", "2", "4"]
    x = np.arange(len(multiples))
    for ax, field, title in (
        (axes[0], "primary_tau", "sealed χ_τ"),
        (axes[1], "primary_mag", "sealed χ_mag"),
    ):
        for arm in ARMS:
            rows = [row["chi"] for row in payload["runs"] if row["arm"] == arm and row.get("chi")]
            if not rows:
                continue
            stack = np.vstack([[row[field][m] for m in multiples] for row in rows])
            mean = stack.mean(axis=0)
            std = stack.std(axis=0, ddof=1)
            ax.plot(x, mean, color=colors[arm], lw=2.0, label=labels[arm])
            ax.fill_between(x, mean - std, mean + std, color=colors[arm], alpha=0.15)
        ax.set_xticks(x, multiples)
        ax.set_xlabel("ε multiple")
        ax.set_title(title)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = FIG_DIR / "stoc_teacher_chi_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(str(path.relative_to(ROOT)))

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for index, arm in enumerate(ARMS):
        values = [
            row["e2"]["last20_mean"]
            for row in payload["runs"]
            if row["arm"] == arm and row["e2"].get("last20_mean") is not None
        ]
        ax.scatter(
            np.full(len(values), index) + (np.linspace(-0.12, 0.12, len(values)) if values else 0),
            values,
            color=colors[arm],
            s=28,
            zorder=3,
        )
    ax.axhline(100.0, color="#666666", lw=0.8, ls="--")
    ax.set_xticks(range(3), [labels[arm] for arm in ARMS], fontsize=8)
    ax.set_ylabel("last-twenty true episode return")
    ax.set_title("Final-return distribution (last twenty episodes)")
    fig.tight_layout()
    path = FIG_DIR / "stoc_teacher_final_returns.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(str(path.relative_to(ROOT)))
    return written


def render_markdown(payload: dict) -> str:
    primary = payload["primary"]
    acc = payload["accuracy"]
    lines = [
        "# F-STOC results",
        "",
        f"**Verdict: {primary['verdict']}.**",
        "",
        "Prediction, amendment: `rate(A80) > rate(M)`. "
        f"The point estimate is {_fmt(primary['p_a80'])} versus {_fmt(primary['p_m'])}. "
        f"One-sided Fisher p is {_fmt(primary['p_greater'])}. "
        f"The verdict is {primary['verdict']}.",
        "",
        f"Amendment, where it replaces the parent: \"{QUOTE_AMEND_CONTRAST}\" "
        f"Parent pass rule, with that substitution: \"{QUOTE_PASS}\" "
        f"Amendment: \"{QUOTE_AMEND_PASS}\"",
        "",
        "The parent primary arm was fixed-β Stoc (`S_match`, seeds 21061–21070). "
        "The amendment reassigns those seeds to A80 and moves fixed β=0.25 to seeds "
        "21071–21080 as a secondary arm. The amendment governs.",
        "",
        f"Accuracy check: {acc['label']}. Gap (final logged cum, unweighted arm means) "
        f"= {_fmt(acc['gap_final_unweighted'])}.",
        "",
        "## Integrity",
        "",
        "Governing sentence, parent: \"All arms: Walker-walk PEBBLE, `max_feedback=1000`, "
        "`num_train_steps=500000`, `dump_nullspace=true`, `deterministic=true`.\" "
        "Amendment adds `log_teacher_acc=true` and the revised teacher modes.",
        "",
        f"Runs found: {payload['integrity']['n_found']}. "
        f"Seed block complete: {payload['integrity']['seed_block_complete']}. "
        f"Checkpoint `reward_model_500000_{{0,1,2}}.pt` present for every run: "
        f"{payload['integrity']['all_reached_500k']}.",
        "",
        "The loop in `BPref/train_PEBBLE.py` is `while self.step < self.cfg.num_train_steps`, "
        "and the reward model is saved at `self.step` after the loop. A file named "
        "`reward_model_500000_0.pt` is the record that the counter reached 500000. "
        "The last logged training episode is earlier when the episode boundary is not "
        "the final step. Those maxima are in the per-run table.",
        "",
        "Per-run Hydra `config.yaml` is not in the copied tree (`.hydra/` absent). "
        "`versions.json` records `seed`, `deterministic_cfg`, and `cubLAS_workspace`. "
        "It does not record `teacher_mode`, `teacher_beta`, `teacher_eps_mistake`, or "
        "`target_acc`. β and ε below are parsed from the Hydra run directory, which "
        "`BPref/config/train_PEBBLE.yaml` builds as "
        "`teacher_b${teacher_beta}_g${teacher_gamma}_m${teacher_eps_mistake}_s${teacher_eps_skip}_e${teacher_eps_equal}`. "
        "`teacher_mode` and `target_acc` are not in that path. The experiment directory "
        "name is the `experiment=` override. For A80 that name contains `btmatched_acc0.8`. "
        "Runtime corroboration is `teacher_beta_t` in `reward_update_metrics.csv`: "
        "Mistake leaves it unset (NaN; the default branch does not assign it), "
        "fixed Stoc sets it to `teacher_beta`, and `bt_matched` sets the bisected β_t.",
        "",
        "| Seed | Arm | Path β | Path ε | versions seed | max train step | n episodes | 500k checkpoint | deviations |",
        "|---:|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in payload["runs"]:
        info = row["integrity"]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["seed"]),
                    row["arm"],
                    _fmt(info["path_beta"]),
                    _fmt(info["path_eps"]),
                    _fmt(info["versions_seed"]),
                    _fmt(row["e2"]["max_step"]),
                    _fmt(row["e2"]["n_episodes"]),
                    _fmt(info["reached_500k_checkpoint"]),
                    str(len(info["deviations"])),
                ]
            )
            + " |"
        )
    lines.extend(["", "Deviation strings (every run that has one):", ""])
    any_dev = False
    for row in payload["runs"]:
        if row["integrity"]["deviations"]:
            any_dev = True
            lines.append(
                f"- Seed {row['seed']}: " + "; ".join(row["integrity"]["deviations"])
            )
    if not any_dev:
        lines.append("- None beyond the shared absences already stated.")
    lines.extend(
        [
            "",
            f"Directories in the three schedule roots whose names are not these 30 Stoc runs "
            f"were not opened. Count of such directory names: "
            f"{payload['integrity']['n_skipped_dirnames']}.",
            "",
            f"Train-csv source for every run: {payload['return_source_set']}. "
            f"Step deltas (unique across runs): {payload['step_deltas']}.",
            "",
            "## Accuracy check",
            "",
            f"Amendment: \"{QUOTE_ACC}\" "
            "\"If the gap is ≤ 0.02, treat accuracy as matched for the primary claim.\"",
            "",
            "The arm number is not defined as a single formula. Two summaries are computed "
            "from `reward_update_metrics.csv` column `teacher_acc_cum`: the unweighted mean "
            "of the per-run values, and the nontie-weighted mean using "
            "`sum(teacher_n_batch - teacher_ties)` as the weight. End of labeling is the "
            "first row whose `total_feedback` equals that column's maximum. Final logged "
            "cum is the last finite `teacher_acc_cum`. The comparison is labeled "
            "\"accuracy not matched\" if any of those four gaps is greater than 0.02, "
            "or if a gap cannot be computed. That is the reading on which a structure-only "
            "claim is harder. The threshold itself is the amendment's: greater than 0.02, "
            "so a gap of 0.02 exactly would be matched.",
            "",
            f"Label: **{acc['label']}**.",
            "",
            "| Arm | Final cum mean | End-of-labeling cum mean | Nontie-weighted final |",
            "|---|---:|---:|---:|",
        ]
    )
    for arm in ARMS:
        block = acc["arms"][arm]
        lines.append(
            f"| {arm} | {_fmt(block['final_unweighted'])} | "
            f"{_fmt(block['end_unweighted'])} | {_fmt(block['final_weighted'])} |"
        )
    lines.extend(
        [
            "",
            f"Gap final unweighted |M − A80| = {_fmt(acc['gap_final_unweighted'])}. "
            f"Gap end-of-labeling unweighted = {_fmt(acc['gap_end_unweighted'])}. "
            f"Gap final weighted = {_fmt(acc['gap_final_weighted'])}. "
            f"Gap end weighted = {_fmt(acc['gap_end_weighted'])}.",
            "",
            "| Seed | Arm | Final cum | End-of-labeling cum | End step | Feedback at end | β_t finite | β_t unique | β_t min | β_t max |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["runs"]:
        item = row["accuracy"]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["seed"]),
                    row["arm"],
                    _fmt(item.get("final_cum")),
                    _fmt(item.get("end_labeling_cum")),
                    _fmt(item.get("end_labeling_step")),
                    _fmt(item.get("end_labeling_feedback")),
                    _fmt(item.get("beta_n_finite")),
                    _fmt(item.get("beta_n_unique")),
                    _fmt(item.get("beta_min")),
                    _fmt(item.get("beta_max")),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            f"β_t corroboration flags: {payload['beta_flags']}.",
            "",
            "Figure: `results/figures/stoc_teacher_accuracy.png`. "
            "The thick line is the unweighted mean of `teacher_acc_cum` on a shared step grid. "
            "No step was interpolated.",
            "",
            "## Primary",
            "",
            f"Collapse rule, parent and amendment (same sentence): \"{QUOTE_COLLAPSE}\" "
            "A seed is a failure if that event occurs within the 500k run; else success.",
            "",
            "Before any run file was read, the same function was applied to constructed series. "
            f"Planted true return 40 at steps 10000, 20000, …, 500000 fires at step "
            f"{_fmt(payload['predata']['synthetic']['planted_collapse_step'])}. "
            f"Constant true return 250 stays silent "
            f"(collapse step {_fmt(payload['predata']['synthetic']['constant_collapse_step'])}). "
            f"Lows only before step 150000 stay silent "
            f"({_fmt(payload['predata']['synthetic']['early_low_collapse_step'])}). "
            f"Lows only after step 260000 fire the full-run rule at "
            f"{_fmt(payload['predata']['synthetic']['late_low_collapse_step'])} "
            f"and do not fire the Stage B E1 truncation at 260000 "
            f"({_fmt(payload['predata']['synthetic']['late_low_e1_truncated_at_260000'])}). "
            "The endpoint is the full-run rule. E2 is not substituted.",
            "",
            "Rows are sorted by `step` before the rolling mean. "
            f"File order disagreed with step order on {payload['n_file_order_disagreements']} runs.",
            "",
            "| Arm | Collapses | n | Rate | Wilson lo | Wilson hi |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in ARMS:
        block = payload["arm_collapse"][arm]
        lines.append(
            f"| {arm} | {block['k']} | {block['n']} | {_fmt(block['p'])} | "
            f"{_fmt(block['lo'])} | {_fmt(block['hi'])} |"
        )
    lines.extend(
        [
            "",
            f"2×2 table, rows (A80, M), columns (collapse, not collapse): {primary['table']}.",
            "",
            f"Difference p̂_A80 − p̂_M = {_fmt(primary['diff_a80_minus_m'])}. "
            f"Newcombe method-10 95% interval "
            f"[{_fmt(primary['newcombe'][0])}, {_fmt(primary['newcombe'][1])}]. "
            "Parent: \"Difference p̂_S − p̂_M with Wilson or Newcombe CI (report both point and CI).\" "
            "The interval reported is Newcombe 1998 method 10, which is built from the two Wilson intervals. "
            "The pass rule does not use this interval.",
            "",
            f"One-sided Fisher (alternative: A80 odds of collapse greater than M) "
            f"p = {_fmt(primary['p_greater'])}, odds ratio {_fmt(primary['odds_greater'])}. "
            f"Two-sided p = {_fmt(primary['p_two_sided'])}, odds ratio {_fmt(primary['odds_two_sided'])}. "
            "Both calls go through `nsd.stats.fisher_exact`.",
            "",
            f"Point estimate higher: {primary['point_higher']}. "
            f"Underpowered-null flag (higher point estimate and one-sided p ≥ 0.05): "
            f"{primary['underpowered_null']}. "
            "Parent: \"Underpowered null (small n): state underpowered; do not flip claim.\"",
            "",
            "| Seed | Arm | Collapse step | E2 | Last-twenty mean | Final episode return |",
            "|---:|---|---:|---|---:|---:|",
        ]
    )
    for row in payload["runs"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["seed"]),
                    row["arm"],
                    _fmt(row["collapse_step"]),
                    _fmt(row["e2"]["e2"]),
                    _fmt(row["e2"]["last20_mean"]),
                    _fmt(row["e2"].get("final_episode_return")),
                ]
            )
            + " |"
        )
    sec = payload["secondary"]
    lines.extend(
        [
            "",
            "## Secondary",
            "",
            "No PASS/FAIL is attached to this section. Amendment: \"Secondary (report only).\"",
            "",
            "### Fixed β = 0.25",
            "",
            "Amendment: \"Fixed Stoc β=0.25 collapse rate vs M / A80 (structure+amount confound; not primary).\" "
            f"S_match collapses {sec['s_match_k']} / {sec['s_match_n']}, "
            f"rate {_fmt(sec['s_match_p'])}, Wilson "
            f"[{_fmt(sec['s_match_lo'])}, {_fmt(sec['s_match_hi'])}].",
            "",
            "### Dose check",
            "",
            f"Amendment, which drops the parent's S_high arm: \"{QUOTE_DOSE}\" "
            "The dose check is not estimated. There is no `target_acc=0.90` arm in this array. "
            "A80 versus S_match is not used as a substitute dose contrast.",
            "",
            "### Final-return distributions",
            "",
            "The distribution is the ten last-twenty means. "
            "Median is `numpy.quantile` at 0.5 (linear, averaging the two central order statistics at n=10). "
            "E2 is the indicator that this mean is below 100. "
            "Figure: `results/figures/stoc_teacher_final_returns.png`.",
            "",
            "| Arm | min | q25 | median | q75 | max | E2 count |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in ARMS:
        block = sec["returns"][arm]
        lines.append(
            f"| {arm} | {_fmt(block['min'])} | {_fmt(block['q25'])} | {_fmt(block['median'])} | "
            f"{_fmt(block['q75'])} | {_fmt(block['max'])} | {block['e2_count']} |"
        )
    lines.extend(
        [
            "",
            "### E2 rate",
            "",
            "E2, as Stage B used it: \"The mean true return of the last twenty training episodes "
            "of the run is below 100.\" Column `train.csv` `true_episode_reward`, step order.",
            "",
            "| Arm | E2 | n | Rate | Wilson lo | Wilson hi |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in ARMS:
        block = sec["e2"][arm]
        lines.append(
            f"| {arm} | {block['k']} | {block['n']} | {_fmt(block['p'])} | "
            f"{_fmt(block['lo'])} | {_fmt(block['hi'])} |"
        )
    lines.extend(
        [
            "",
            "### Realized-accuracy curves",
            "",
            "Plotted from `teacher_acc_cum` against `step` in `reward_update_metrics.csv`. "
            "See the accuracy section for the end-of-run numbers.",
            "",
            "### Flipped-label reproduction",
            "",
            "Computed by `nsd.memorization.analyze_checkpoint` on `checkpoints/prefbuf_190000.npz`, "
            "`archive_190000.npz`, `archive_150000.npz`, and `reward_model_190000_{0,1,2}.pt`. "
            "The fraction is the one in `results/GAUGE_MEMORIZATION_RESULTS.md`: flipped pairs "
            "whose predicted label equals the stored label, undefined below 10 flipped pairs. "
            "The Phase 1 reading that compares seeds 12348, 20011, and 20012 is not applied.",
            "",
            "| Seed | Arm | n flipped | n reproduced | Fraction | Buffer realized accuracy |",
            "|---:|---|---:|---:|---:|---:|",
        ]
    )
    for row in payload["runs"]:
        item = row["memorization"]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["seed"]),
                    row["arm"],
                    _fmt(item.get("n_flipped")),
                    _fmt(item.get("n_reproduced")),
                    _fmt(item.get("reproduction_fraction")),
                    _fmt(item.get("realized_accuracy")),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "### χ from sealed Stage A",
            "",
            f"Source: `{STAGE_A.relative_to(ROOT)}`, commit a3ee87e. "
            "Only experiments whose names start with `PEBBLE_nullspace_stoc_` are reported. "
            "Stage A stores χ_τ and χ_mag and a curve over ε multiples 0.5, 1, 2, and 4. "
            "It does not store χ against environment step. The curve below is that sealed grid, "
            "mean ± sample standard deviation across the ten seeds (`ddof=1`). "
            "Figure: `results/figures/stoc_teacher_chi_curves.png`.",
            "",
            f"χ_τ equals the primary curve at multiple 1 on every Stoc run: "
            f"{payload['chi']['all_tau_match_1']}. "
            f"χ_mag equals the primary curve at multiple 1 on every Stoc run: "
            f"{payload['chi']['all_mag_match_1']}.",
            "",
            "| Arm | mean χ_τ | sd χ_τ | mean χ_mag | sd χ_mag |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for arm in ARMS:
        block = payload["chi"]["arms"][arm]
        lines.append(
            f"| {arm} | {_fmt(block['mean_tau'])} | {_fmt(block['sd_tau'])} | "
            f"{_fmt(block['mean_mag'])} | {_fmt(block['sd_mag'])} |"
        )
    lines.extend(
        [
            "",
            "| Seed | χ_τ | χ_mag | τ at 0.5 | τ at 1 | τ at 2 | τ at 4 |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["runs"]:
        chi = row["chi"]
        lines.append(
            f"| {row['seed']} | {_fmt(chi['chi_tau'])} | {_fmt(chi['chi_mag'])} | "
            f"{_fmt(chi['primary_tau']['0.5'])} | {_fmt(chi['primary_tau']['1'])} | "
            f"{_fmt(chi['primary_tau']['2'])} | {_fmt(chi['primary_tau']['4'])} |"
        )
    lines.extend(
        [
            "",
            "### κ trajectories",
            "",
            "Parent: \"κ trajectories per arm (`dump_nullspace=true`): mean ± seed band of "
            "`kappa_mean` vs step; no claim that κ separates teachers.\" "
            f"`kappa_mean` is not a column of train.csv, causal_window.csv, or "
            f"reward_update_metrics.csv ({payload['kappa_headers']}). "
            "Archives are on disk. This analysis does not fit a new κ series.",
            "",
            "### Collapse timing relative to the last feedback step",
            "",
            "Not a pass rule. For each collapsed seed, the collapse step is compared with "
            "the end-of-labeling step defined above (first row at maximum `total_feedback`). "
            f"Collapsed seeds: {sec['collapse_timing']}.",
            "",
            "### Pooled Mistake ∪ S1",
            "",
            f"Amendment: \"{QUOTE_POOL}\" "
            "This comparison is not run. S1 is still blind. No base-rate file was opened.",
            "",
            "## Disclosure",
            "",
            "Gauge Test 1P Stage B (commit c25f5d3, `results/GAUGE_TEST1P_RESULTS.md` and "
            "`results/gauge/test1p_stage_b_scores.json`) already opened `train.csv` for all "
            "three Stoc pools and reported E2 and some E1 values. The F-STOC rules were locked "
            "on 2026-09-28, before that: prereg `835d62f` and amendment `d539557`. "
            "F-STOC's rules, arms, endpoint, and test were fixed before any Stoc outcome was "
            "opened, and nothing in Stage B was used to choose the arms, the endpoint, the "
            "accuracy tolerance, or the test.",
            "",
            "## Stage B consistency",
            "",
            "Quantities Stage B also reported, recomputed here and compared with exact "
            "equality (`==`) to `results/gauge/test1p_stage_b_scores.json` events for "
            "experiments starting with `PEBBLE_nullspace_stoc_`: E2 per run, and the "
            "last-twenty mean.",
            "",
            f"Runs compared: {payload['stage_b']['n_compared']}. "
            f"E2 mismatches: {payload['stage_b']['n_e2_mismatch']}. "
            f"Last-twenty mismatches: {payload['stage_b']['n_last20_mismatch']}. "
            f"Agreement: {payload['stage_b']['agree']}.",
            "",
        ]
    )
    if payload["stage_b"]["mismatches"]:
        lines.append("Mismatches:")
        lines.append("")
        for item in payload["stage_b"]["mismatches"]:
            lines.append(f"- {item}")
    else:
        lines.append("No mismatch.")
    lines.extend(
        [
            "",
            "## Replication",
            "",
            payload["replication_note"],
            "",
            "## Limitations",
            "",
            "One task (Walker-walk), one algorithm (PEBBLE / SAC), scripted teachers, "
            "n = 10 per arm. The primary verdict is about this contrast only. "
            "It is not a held-out Fork A result and not a Phase 1 κ result. "
            "Ground-truth environment reward is used for the collapse label and for the "
            "teacher's rational label. The learner trains on the learned reward.",
            "",
            "Exact power of the pre-registered test. "
            f"{payload['predata']['power']['formula']} "
            f"{payload['predata']['power']['assumptions']} "
            f"Rejecting tables: {payload['predata']['power']['n_rejecting_tables']}. "
            f"Smallest collapse-count gap inside that set: "
            f"{payload['predata']['power']['min_count_gap']}.",
            "",
            "| p_A80 | p_M | Power (exact fraction) | Power (float) |",
            "|---|---|---|---:|",
        ]
    )
    for row in payload["predata"]["power"]["grid"]:
        lines.append(
            f"| {row['p_a80']} | {row['p_m']} | {row['power_fraction']} | {_fmt(row['power_float'])} |"
        )
    lines.extend(
        [
            "",
            "These powers are PROJECTED from that formula, not measured frequencies. "
            "Equal rates are the exact size of the test at that rate. "
            "A count gap below the minimum in the rejecting set cannot reach p < 0.05, "
            "whatever the true rates are. The parent says an underpowered null is stated "
            "and is not flipped into a PASS.",
            "",
            "Per-run `config.yaml` was not copied, so `teacher_mode` and `target_acc` are "
            "not confirmed from a config file sitting next to the run. The accuracy check "
            "uses the logged cumulative accuracy the amendment named.",
            "",
            "Numbers in this file are written by `results/stoc_teacher_analyze.py` from "
            "`results/stoc_teacher_measured.json`.",
            "",
        ]
    )
    return "\n".join(lines)


def _arm_rate(flags: list[bool]) -> dict:
    k = int(sum(bool(v) for v in flags))
    n = len(flags)
    p, lo, hi = wilson_interval(k, n)
    return {"k": k, "n": n, "p": p, "lo": lo, "hi": hi}


def _sd(values: list[float]) -> float:
    return float(np.std(np.asarray(values, dtype=float), ddof=1))


def analyze() -> dict:
    pre = predata()
    print("SYNTHETIC", json.dumps(pre["synthetic"], default=_fmt))
    print("POWER_MIN_GAP", pre["power"]["min_count_gap"], "N_TABLES", pre["power"]["n_rejecting_tables"])

    entries, skipped = discover()
    run_entries = [item for item in entries if "path" in item]
    integrity = [integrity_one(item) for item in run_entries]
    by_seed = {row["seed"]: row for row in integrity}

    runs = []
    deltas = set()
    sources = set()
    for item in sorted(run_entries, key=lambda row: row["seed"]):
        seed = int(item["seed"])
        arm = _arm_for_seed(seed)
        frame, source = load_returns(item["path"])
        sources.add(source)
        steps = frame["step"].to_numpy()
        if len(steps) >= 2:
            deltas.update(np.unique(np.diff(steps.astype(float))).tolist())
        collapse = collapse_step(frame, "true_episode_reward")
        e2 = e2_last20(frame)
        reward_path = item["path"] / "reward_update_metrics.csv"
        if reward_path.is_file():
            reward = _read_csv(reward_path)
            acc = _acc_rows(reward)
        else:
            acc = {"missing_column": True, "absent_file": True}
        header_note = {
            "train": _header(item["path"] / "train.csv"),
            "causal": _header(item["path"] / "causal_window.csv")
            if (item["path"] / "causal_window.csv").is_file()
            else [],
            "reward": list(reward.columns) if reward_path.is_file() else [],
        }
        runs.append(
            {
                "seed": seed,
                "arm": arm,
                "experiment": EXPERIMENT[arm],
                "integrity": by_seed[seed],
                "return_source": source,
                "collapse_step": collapse,
                "collapsed": collapse is not None,
                "e2": e2,
                "accuracy": acc,
                "headers": header_note,
                "memorization": None,
                "chi": None,
            }
        )

    # Stage B comparison after E2 exists, and only for Stoc experiment names.
    stage_b = stage_b_stoc()
    mismatches = []
    n_compared = 0
    for row in runs:
        key = (row["experiment"], row["seed"])
        event = stage_b.get(key)
        if event is None:
            mismatches.append(f"missing stage B event {key}")
            continue
        n_compared += 1
        detail = event["e2_detail"]
        if detail.get("e2") != row["e2"]["e2"]:
            mismatches.append(
                f"E2 {key}: this {_fmt(row['e2']['e2'])} stage B {_fmt(detail.get('e2'))}"
            )
        if detail.get("last20_mean") != row["e2"]["last20_mean"]:
            mismatches.append(
                "last20 "
                f"{key}: this { _fmt(row['e2']['last20_mean']) } "
                f"stage B { _fmt(detail.get('last20_mean')) }"
            )
    stage_b_report = {
        "n_compared": n_compared,
        "n_e2_mismatch": sum(1 for item in mismatches if item.startswith("E2")),
        "n_last20_mismatch": sum(1 for item in mismatches if item.startswith("last20")),
        "mismatches": mismatches,
        "agree": len(mismatches) == 0 and n_compared == 30,
    }
    if not stage_b_report["agree"]:
        print("STAGE_B_MISMATCH", json.dumps(stage_b_report, indent=2))
        raise RuntimeError("Stage B E2 / last-twenty mismatch; not writing the verdict")

    chi_by_seed = {}
    for run in stage_a_stoc():
        block = _chi_block(run)
        chi_by_seed[int(run["seed"])] = block
    for row in runs:
        row["chi"] = chi_by_seed.get(row["seed"])

    for row in runs:
        row["memorization"] = memorization_one(
            next(item["path"] for item in run_entries if item["seed"] == row["seed"]),
            row["arm"],
            row["seed"],
        )

    def rows_of(arm: str) -> list[dict]:
        return [row for row in runs if row["arm"] == arm]

    arm_collapse = {}
    for arm in ARMS:
        arm_collapse[arm] = _arm_rate([row["collapsed"] for row in rows_of(arm)])

    primary = fisher_contrast(arm_collapse["A80"]["k"], arm_collapse["M"]["k"])
    primary["wilson_a80"] = [arm_collapse["A80"]["lo"], arm_collapse["A80"]["hi"]]
    primary["wilson_m"] = [arm_collapse["M"]["lo"], arm_collapse["M"]["hi"]]

    acc_arms = {}
    for arm in ARMS:
        block_rows = [row["accuracy"] for row in rows_of(arm)]
        acc_arms[arm] = {
            "final_unweighted": _mean([row["final_cum"] for row in block_rows]),
            "end_unweighted": _mean([row["end_labeling_cum"] for row in block_rows]),
            "final_weighted": _weighted(block_rows, "final_cum"),
            "end_weighted": _weighted(block_rows, "end_labeling_cum"),
        }

    def gap(a: str, b: str, key: str) -> float | None:
        left = acc_arms[a][key]
        right = acc_arms[b][key]
        if left is None or right is None:
            return None
        return abs(left - right)

    gaps = {
        "gap_final_unweighted": gap("M", "A80", "final_unweighted"),
        "gap_end_unweighted": gap("M", "A80", "end_unweighted"),
        "gap_final_weighted": gap("M", "A80", "final_weighted"),
        "gap_end_weighted": gap("M", "A80", "end_weighted"),
    }
    labels = [accuracy_label(value) for value in gaps.values()]
    acc_label = "accuracy not matched" if "accuracy not matched" in labels else "matched"
    accuracy = {"label": acc_label, "arms": acc_arms, **gaps}

    beta_flags = []
    for row in runs:
        item = row["accuracy"]
        if row["arm"] == "M" and item.get("beta_n_finite") not in (0, None):
            beta_flags.append(f"{row['seed']} Mistake has finite beta_t")
        if row["arm"] == "A80":
            if not item.get("beta_n_finite"):
                beta_flags.append(f"{row['seed']} A80 has no finite beta_t")
            elif item.get("beta_n_unique") == 1:
                beta_flags.append(f"{row['seed']} A80 beta_t is constant")
        if row["arm"] == "S_match":
            if item.get("beta_min") != 0.25 or item.get("beta_max") != 0.25:
                beta_flags.append(
                    f"{row['seed']} S_match beta_t range {_fmt(item.get('beta_min'))} {_fmt(item.get('beta_max'))}"
                )
    if not beta_flags:
        beta_flags.append(
            "M beta_t all non-finite; A80 beta_t finite and not constant; S_match beta_t identically 0.25"
        )

    e2_arms = {}
    returns = {}
    for arm in ARMS:
        block = rows_of(arm)
        e2_arms[arm] = _arm_rate(
            [bool(row["e2"]["e2"]) for row in block if row["e2"].get("e2") is not None]
        )
        values = [row["e2"]["last20_mean"] for row in block]
        returns[arm] = {
            "min": float(min(values)),
            "q25": _quantile(values, 0.25),
            "median": _quantile(values, 0.5),
            "q75": _quantile(values, 0.75),
            "max": float(max(values)),
            "e2_count": e2_arms[arm]["k"],
            "values": values,
        }

    timing = []
    for row in runs:
        if row["collapse_step"] is None:
            continue
        end_step = row["accuracy"].get("end_labeling_step")
        timing.append(
            {
                "seed": row["seed"],
                "arm": row["arm"],
                "collapse_step": row["collapse_step"],
                "end_labeling_step": end_step,
                "at_or_after_end_of_labeling": (
                    None if end_step is None else bool(row["collapse_step"] >= end_step)
                ),
            }
        )

    chi_arms = {}
    for arm in ARMS:
        taus = [row["chi"]["chi_tau"] for row in rows_of(arm)]
        mags = [row["chi"]["chi_mag"] for row in rows_of(arm)]
        chi_arms[arm] = {
            "mean_tau": _mean(taus),
            "sd_tau": _sd(taus),
            "mean_mag": _mean(mags),
            "sd_mag": _sd(mags),
        }
    chi = {
        "arms": chi_arms,
        "all_tau_match_1": all(row["chi"]["tau_matches_multiple_1"] for row in runs),
        "all_mag_match_1": all(row["chi"]["mag_matches_multiple_1"] for row in runs),
        "n": len(runs),
    }

    headers = runs[0]["headers"]
    kappa_headers = {
        "train_has_kappa_mean": "kappa_mean" in headers["train"],
        "causal_has_kappa_mean": "kappa_mean" in headers["causal"],
        "reward_has_kappa_mean": "kappa_mean" in headers["reward"],
    }

    seeds_found = sorted(row["seed"] for row in runs)
    payload = {
        "predata": pre,
        "integrity": {
            "n_found": len(runs),
            "seed_block_complete": seeds_found == list(range(21051, 21081)),
            "all_reached_500k": all(row["integrity"]["reached_500k_checkpoint"] for row in runs),
            "n_skipped_dirnames": len(skipped),
            "config_yaml_present_count": sum(
                1 for row in runs if row["integrity"]["config_yaml_present"]
            ),
        },
        "return_source_set": sorted(sources),
        "step_deltas": sorted(deltas),
        "n_file_order_disagreements": sum(
            1 for row in runs if row["e2"].get("file_order_disagrees")
        ),
        "runs": runs,
        "arm_collapse": arm_collapse,
        "primary": primary,
        "accuracy": accuracy,
        "beta_flags": beta_flags,
        "secondary": {
            "s_match_k": arm_collapse["S_match"]["k"],
            "s_match_n": arm_collapse["S_match"]["n"],
            "s_match_p": arm_collapse["S_match"]["p"],
            "s_match_lo": arm_collapse["S_match"]["lo"],
            "s_match_hi": arm_collapse["S_match"]["hi"],
            "returns": returns,
            "e2": e2_arms,
            "collapse_timing": timing,
        },
        "stage_b": stage_b_report,
        "chi": chi,
        "kappa_headers": kappa_headers,
        "replication_note": (
            "Independent replication is recorded in "
            "`results/review/STOC_TEACHER_REPLICA_PROVENANCE.md`."
        ),
        "opened": OPENED,
    }
    return payload


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main() -> None:
    import sys

    if "--predata" in sys.argv:
        print(json.dumps(_clean(predata()), indent=2))
        return
    payload = analyze()
    figures = _write_figures(payload)
    payload["figures"] = figures
    # Drop bulky per-row headers from the published JSON after the kappa check.
    for row in payload["runs"]:
        row.pop("headers", None)
        row["integrity"].pop("dirname", None)
    cleaned = _clean(payload)
    MEASURED.write_text(json.dumps(cleaned, indent=2) + "\n")
    RESULTS_MD.write_text(render_markdown(cleaned))
    print("VERDICT", cleaned["primary"]["verdict"])
    print("ACCURACY", cleaned["accuracy"]["label"], cleaned["accuracy"]["gap_final_unweighted"])
    print("STAGE_B", cleaned["stage_b"]["agree"])
    print("WROTE", MEASURED)
    print("WROTE", RESULTS_MD)


if __name__ == "__main__":
    main()
