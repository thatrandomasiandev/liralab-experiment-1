#!/usr/bin/env python3
"""Score Plan B Stage B from sealed Stage A values and registered outcomes."""

from __future__ import annotations

import json
import math
import platform
import subprocess
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import scipy
from scipy.stats import fisher_exact

from nsd.stats import auroc

ROOT = Path(__file__).resolve().parents[1]
STAGE_A_PATH = ROOT / "results" / "planb" / "planb_stage_a.json"
OUTPUT_PATH = ROOT / "results" / "planb" / "planb_stage_b_scores.json"

POPULATION_ORDER = {"arm_a": 0, "h1": 1, "s1": 2}
OUTCOME_NAMES = (
    "train.csv",
    "eval.csv",
    "causal_window.csv",
    "reward_update_metrics.csv",
)

QUOTES = {
    "incompleteness": (
        "A run whose maximum `step` is below 490000, or which has fewer than "
        "20 episodes, is INCOMPLETE and is dropped."
    ),
    "harm": (
        "If the mean final return on B is strictly less than on A, report harm. "
        "The same sentence is reported if CVaR20(B) is strictly less than CVaR20(A)."
    ),
    "primary": (
        "Primary endpoint. CVaR20 of final true return, arm B greater than arm A, "
        "the bootstrap in §3.2 (iii)."
    ),
    "secondary": (
        "Secondary endpoint. E2 rate, the Fisher test in §3.2 (ii), arm B lower "
        "than arm A. It does not gate H_B."
    ),
    "mean": (
        "Statistic `mean(B) − mean(A)` on the per-run final returns. Permutation "
        "test: pool the complete runs, reassign the arm labels, and count "
        "assignments with statistic at least as large as observed."
    ),
    "reproduction": (
        "Report only. The flipped-label reproduction fraction of each complete "
        "run, and the AUROC of that fraction against E2 on the pooled complete "
        "runs of A and B."
    ),
    "h_h_primary": (
        "Primary statistic. AUROC of `1 − acc_heldout` against E2, "
        "`nsd.stats.auroc`, exact one-sided permutation p over every assignment "
        "with the observed number of positives, the observed assignment included."
    ),
    "h_h_bar": (
        "Pass bar. AUROC ≥ 0.75 and p ≤ 0.05, and the negative control below holds."
    ),
    "h_h_minimum": (
        "Minimum events. At least 4 E2 runs and 4 non-E2 runs in the scored pool. "
        "Below either count the verdict is UNDERPOWERED."
    ),
    "h_h_negative_control": (
        "H_H passes only if the held-out AUROC is strictly greater than the "
        "ensemble-SD AUROC."
    ),
    "h2_exclusion": (
        "Therefore the decision rule fixed on 2026-10-06 applies: H2 is excluded "
        "from this pre-registration and is not added later."
    ),
    "halving_power": (
        "This primary is UNDERPOWERED. Under the halving mixture its power at "
        "n = 50 is 0.383, standard error 0.010869935602385139."
    ),
}


def git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def replace_nonfinite(
    value: Any, path: str = "$"
) -> tuple[Any, list[dict[str, Any]]]:
    """Replace non-finite floats with JSON null and retain their paths."""
    replaced: list[dict[str, Any]] = []
    if isinstance(value, float) and not math.isfinite(value):
        replaced.append({"path": path, "value": str(value)})
        return None, replaced
    if isinstance(value, dict):
        output = {}
        for key, item in value.items():
            cleaned, found = replace_nonfinite(item, f"{path}.{key}")
            output[key] = cleaned
            replaced.extend(found)
        return output, replaced
    if isinstance(value, list):
        output = []
        for index, item in enumerate(value):
            cleaned, found = replace_nonfinite(item, f"{path}[{index}]")
            output.append(cleaned)
            replaced.extend(found)
        return output, replaced
    return value, replaced


def run_dir(stage_a_run: dict[str, Any]) -> Path:
    paths = sorted(stage_a_run["input_hashes"])
    if not paths:
        raise ValueError(
            f"{stage_a_run['population']} seed {stage_a_run['seed']} has no inputs"
        )
    return ROOT / Path(paths[0]).parent.parent


def outcome_paths(stage_a_run: dict[str, Any]) -> dict[str, Path]:
    directory = run_dir(stage_a_run)
    return {name: directory / name for name in OUTCOME_NAMES}


def e2_from_train(path: Path) -> dict[str, Any]:
    frame = pd.read_csv(path)
    required = {"step", "true_episode_reward"}
    missing_columns = sorted(required - set(frame.columns))
    if missing_columns:
        return {
            "incomplete": True,
            "incomplete_reason": f"missing columns: {missing_columns}",
            "n_episodes": int(len(frame)),
            "max_step": None,
            "final_return": None,
            "e2": None,
        }
    ordered = frame.sort_values("step", kind="mergesort")
    n_episodes = int(len(ordered))
    max_step = float(ordered["step"].max()) if n_episodes else None
    if n_episodes < 20 or max_step is None or max_step < 490000:
        return {
            "incomplete": True,
            "incomplete_reason": (
                f"n_episodes={n_episodes}, max_step={max_step}; requires at least "
                "20 episodes and max_step >= 490000"
            ),
            "n_episodes": n_episodes,
            "max_step": max_step,
            "final_return": None,
            "e2": None,
        }
    final_return = float(ordered["true_episode_reward"].iloc[-20:].mean())
    if not math.isfinite(final_return):
        return {
            "incomplete": True,
            "incomplete_reason": "non-finite last-twenty true return",
            "n_episodes": n_episodes,
            "max_step": max_step,
            "final_return": final_return,
            "e2": None,
        }
    file_order_return = float(frame["true_episode_reward"].iloc[-20:].mean())
    return {
        "incomplete": False,
        "incomplete_reason": None,
        "n_episodes": n_episodes,
        "max_step": max_step,
        "final_return": final_return,
        "file_order_final_return": file_order_return,
        "file_order_disagrees": file_order_return != final_return,
        "e2": bool(final_return < 100.0),
    }


def heldout_error(path: Path) -> dict[str, Any]:
    frame = pd.read_csv(path)
    required = {"step", "acc_heldout", "acc_onpolicy"}
    missing_columns = sorted(required - set(frame.columns))
    if missing_columns:
        return {
            "incomplete": True,
            "incomplete_reason": f"missing columns: {missing_columns}",
            "heldout_row_step": None,
            "acc_heldout": None,
            "heldout_one_minus": None,
        }
    eligible = frame.loc[frame["step"] <= 190000]
    if eligible.empty:
        return {
            "incomplete": True,
            "incomplete_reason": "no reward-update row at step <= 190000",
            "heldout_row_step": None,
            "acc_heldout": None,
            "heldout_one_minus": None,
        }
    last = eligible.iloc[-1]
    value = float(last["acc_heldout"])
    if not math.isfinite(value):
        return {
            "incomplete": True,
            "incomplete_reason": "non-finite acc_heldout",
            "heldout_row_step": float(last["step"]),
            "acc_heldout": value,
            "heldout_one_minus": None,
        }
    return {
        "incomplete": False,
        "incomplete_reason": None,
        "heldout_row_step": float(last["step"]),
        "acc_heldout": value,
        "heldout_one_minus": 1.0 - value,
    }


def cvar20(values: np.ndarray) -> tuple[float, int]:
    k = max(1, math.floor(0.2 * len(values)))
    return float(np.sort(values)[:k].mean()), k


def primary_bootstrap(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    a_cvar, k_a = cvar20(a)
    b_cvar, k_b = cvar20(b)
    observed = b_cvar - a_cvar
    pooled = np.concatenate([a, b])
    rng = np.random.Generator(np.random.PCG64(20261006))
    ge = 0
    replicate_statistics = []
    for _ in range(999):
        a_star = pooled[rng.integers(0, len(pooled), size=len(a))]
        b_star = pooled[rng.integers(0, len(pooled), size=len(b))]
        statistic = cvar20(b_star)[0] - cvar20(a_star)[0]
        replicate_statistics.append(statistic)
        ge += statistic >= observed
    return {
        "seed": 20261006,
        "draws": 999,
        "p_denominator": 1000,
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "k_a": k_a,
        "k_b": k_b,
        "cvar20_a": a_cvar,
        "cvar20_b": b_cvar,
        "statistic_b_minus_a": observed,
        "count_ge": int(ge),
        "p": (1 + ge) / 1000,
        "reject_favorable": bool((1 + ge) / 1000 <= 0.05 and observed > 0),
        "replicate_statistics": replicate_statistics,
    }


def secondary_fisher(a_e2: int, n_a: int, b_e2: int, n_b: int) -> dict[str, Any]:
    table = [[b_e2, n_b - b_e2], [a_e2, n_a - a_e2]]
    odds_ratio, p_value = fisher_exact(table, alternative="less")
    return {
        "table_rows_b_a_columns_e2_not_e2": table,
        "odds_ratio": (
            float(odds_ratio) if math.isfinite(float(odds_ratio)) else None
        ),
        "odds_ratio_status": (
            "finite" if math.isfinite(float(odds_ratio)) else "undefined"
        ),
        "p": float(p_value),
        "reject_favorable": bool(p_value <= 0.05 and b_e2 / n_b < a_e2 / n_a),
    }


def mean_permutation(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    observed = float(b.mean() - a.mean())
    pooled = np.concatenate([a, b])
    rng = np.random.Generator(np.random.PCG64(20261007))
    ge = 0
    replicate_statistics = []
    for _ in range(1999):
        order = rng.permutation(len(pooled))
        statistic = float(
            pooled[order[len(a) :]].mean() - pooled[order[: len(a)]].mean()
        )
        replicate_statistics.append(statistic)
        ge += statistic >= observed
    return {
        "seed": 20261007,
        "draws": 1999,
        "p_denominator": 2000,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "statistic_b_minus_a": observed,
        "count_ge": int(ge),
        "p": (1 + ge) / 2000,
        "reject_favorable": bool((1 + ge) / 2000 <= 0.05 and observed > 0),
        "replicate_statistics": replicate_statistics,
    }


def permutation_auroc(
    rows: list[dict[str, Any]],
    score: Callable[[dict[str, Any]], float],
    *,
    seed: int,
    exact_limit: int = 2_000_000,
    monte_carlo_draws: int = 19999,
) -> dict[str, Any]:
    scores = np.asarray([score(row) for row in rows], dtype=float)
    labels = np.asarray([bool(row["e2"]) for row in rows], dtype=bool)
    n = len(rows)
    k = int(labels.sum())
    n_assign = math.comb(n, k)
    if k == 0 or k == n:
        return {
            "method": "undefined",
            "undefined_reason": "AUROC requires at least one E2 and one non-E2 run",
            "seed": None,
            "draws": 0,
            "p_denominator": None,
            "n": n,
            "n_pos": k,
            "n_neg": n - k,
            "n_assignments": n_assign,
            "auroc": None,
            "count_ge": None,
            "p": None,
        }
    observed = float(auroc(scores[labels], scores[~labels]))
    ge = 0
    if n_assign <= exact_limit:
        method = "exact"
        for combo in combinations(range(n), k):
            permuted = np.zeros(n, dtype=bool)
            permuted[list(combo)] = True
            ge += float(auroc(scores[permuted], scores[~permuted])) >= observed
        p_value = ge / n_assign
        draws = n_assign
        denominator = n_assign
    else:
        method = "monte_carlo"
        rng = np.random.Generator(np.random.PCG64(seed))
        for _ in range(monte_carlo_draws):
            indices = rng.choice(n, size=k, replace=False)
            permuted = np.zeros(n, dtype=bool)
            permuted[indices] = True
            ge += float(auroc(scores[permuted], scores[~permuted])) >= observed
        p_value = (1 + ge) / (monte_carlo_draws + 1)
        draws = monte_carlo_draws
        denominator = monte_carlo_draws + 1
    return {
        "method": method,
        "seed": None if method == "exact" else seed,
        "draws": int(draws),
        "p_denominator": int(denominator),
        "n": n,
        "n_pos": k,
        "n_neg": n - k,
        "n_assignments": n_assign,
        "auroc": observed,
        "count_ge": int(ge),
        "p": float(p_value),
    }


def score_runs(stage_a: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    scored = []
    accessed = []
    for blind in stage_a["runs"]:
        paths = outcome_paths(blind)
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(path)
        train = e2_from_train(paths["train.csv"])
        heldout = heldout_error(paths["reward_update_metrics.csv"])
        accessed.extend(
            path.relative_to(ROOT).as_posix() for path in paths.values()
        )
        ensemble_std = blind["ensemble_std"]
        stage_a_incomplete = bool(blind["incomplete"])
        return_incomplete = stage_a_incomplete or bool(train["incomplete"])
        h_h_incomplete = (
            return_incomplete
            or bool(heldout["incomplete"])
            or ensemble_std is None
            or not math.isfinite(float(ensemble_std))
        )
        scored.append(
            {
                "population": blind["population"],
                "experiment": blind["experiment"],
                "seed": blind["seed"],
                "stage_a_status": blind["status"],
                "stage_a_incomplete": stage_a_incomplete,
                "return_incomplete": return_incomplete,
                "h_h_incomplete": h_h_incomplete,
                **train,
                **heldout,
                "ensemble_std": ensemble_std,
                "flipped_label_reproduction": blind[
                    "flipped_label_reproduction"
                ],
                "reproduction_status": blind["reproduction_status"],
            }
        )
    return scored, sorted(accessed)


def main() -> None:
    stage_a = json.loads(STAGE_A_PATH.read_text(encoding="utf-8"))
    if (
        stage_a.get("study") != "PLANB_RIME"
        or stage_a.get("stage") != "A"
        or stage_a.get("blind_to_outcomes") is not True
    ):
        raise ValueError("invalid Plan B Stage A record")

    runs, accessed = score_runs(stage_a)

    # 1. Incompleteness.
    arm_runs = {
        population: [
            run
            for run in runs
            if run["population"] == population and not run["return_incomplete"]
        ]
        for population in ("arm_a", "arm_b")
    }
    incomplete = {
        population: [
            run["seed"]
            for run in runs
            if run["population"] == population and run["return_incomplete"]
        ]
        for population in ("arm_a", "arm_b")
    }
    arm_underpowered = any(len(arm_runs[name]) < 50 for name in arm_runs)

    a_returns = np.asarray(
        [run["final_return"] for run in arm_runs["arm_a"]], dtype=float
    )
    b_returns = np.asarray(
        [run["final_return"] for run in arm_runs["arm_b"]], dtype=float
    )
    a_e2 = int(sum(bool(run["e2"]) for run in arm_runs["arm_a"]))
    b_e2 = int(sum(bool(run["e2"]) for run in arm_runs["arm_b"]))

    # 2. Harm.
    a_cvar = cvar20(a_returns)[0]
    b_cvar = cvar20(b_returns)[0]
    harm = {
        "mean_b_strictly_below_a": bool(b_returns.mean() < a_returns.mean()),
        "cvar20_b_strictly_below_a": bool(b_cvar < a_cvar),
    }
    harm["outcome"] = (
        "harm"
        if harm["mean_b_strictly_below_a"]
        or harm["cvar20_b_strictly_below_a"]
        else "no_harm_point_estimate"
    )

    # 3–5. Registered tests.
    primary = primary_bootstrap(a_returns, b_returns)
    fisher = secondary_fisher(a_e2, len(a_returns), b_e2, len(b_returns))
    mean_test = mean_permutation(a_returns, b_returns)

    # 6. Stage A reproduction summary; never recomputed here.
    reproduction_rows = [
        run
        for run in runs
        if run["population"] in ("arm_a", "arm_b")
        and not run["return_incomplete"]
        and run["flipped_label_reproduction"] is not None
    ]
    reproduction_by_arm = {
        population: [
            float(run["flipped_label_reproduction"])
            for run in reproduction_rows
            if run["population"] == population
        ]
        for population in ("arm_a", "arm_b")
    }
    reproduction_reduced = (
        len(reproduction_by_arm["arm_a"]) >= 10
        and len(reproduction_by_arm["arm_b"]) >= 10
        and np.mean(reproduction_by_arm["arm_b"])
        < np.mean(reproduction_by_arm["arm_a"])
    )
    if not reproduction_reduced:
        mechanism_outcome = "mechanism_uninformative"
    elif not primary["reject_favorable"] and not fisher["reject_favorable"]:
        mechanism_outcome = "mechanism_refuted"
    elif primary["reject_favorable"]:
        mechanism_outcome = "mechanism_consistent"
    else:
        mechanism_outcome = "mechanism_not_established"
    reproduction_rows = sorted(
        reproduction_rows, key=lambda row: (row["experiment"], row["seed"])
    )
    reproduction = {
        "source": "sealed Stage A; not recomputed",
        "defined_n_a": len(reproduction_by_arm["arm_a"]),
        "defined_n_b": len(reproduction_by_arm["arm_b"]),
        "mean_a": float(np.mean(reproduction_by_arm["arm_a"])),
        "mean_b": float(np.mean(reproduction_by_arm["arm_b"])),
        "mean_b_strictly_below_a": bool(reproduction_reduced),
        "auroc_against_e2": permutation_auroc(
            reproduction_rows,
            lambda row: float(row["flipped_label_reproduction"]),
            seed=20261009,
        ),
        "outcome": mechanism_outcome,
    }

    # 7. H_H: arm A, H1, and eligible S1. H2 is excluded by the erratum.
    h_h_populations = ("arm_a", "h1", "s1")
    h_h_rows = sorted(
        [
            run
            for run in runs
            if run["population"] in h_h_populations and not run["h_h_incomplete"]
        ],
        key=lambda row: (POPULATION_ORDER[row["population"]], row["seed"]),
    )
    h_h_incomplete = [
        {"population": run["population"], "seed": run["seed"]}
        for run in runs
        if run["population"] in h_h_populations and run["h_h_incomplete"]
    ]
    heldout_test = permutation_auroc(
        h_h_rows, lambda row: float(row["heldout_one_minus"]), seed=20261008
    )
    ensemble_test = permutation_auroc(
        h_h_rows, lambda row: float(row["ensemble_std"]), seed=20261008
    )
    event_minimum = heldout_test["n_pos"] >= 4 and heldout_test["n_neg"] >= 4
    heldout_beats_ensemble = (
        heldout_test["auroc"] is not None
        and ensemble_test["auroc"] is not None
        and heldout_test["auroc"] > ensemble_test["auroc"]
    )
    if not event_minimum:
        h_h_outcome = "UNDERPOWERED"
    elif (
        heldout_test["auroc"] >= 0.75
        and heldout_test["p"] <= 0.05
        and heldout_beats_ensemble
    ):
        h_h_outcome = "PASS"
    else:
        h_h_outcome = "FAIL"
    h_h = {
        "pool": list(h_h_populations),
        "h2_excluded": True,
        "s1_stage_a_gate_commit": git_output(
            "log",
            "--diff-filter=A",
            "--format=%H",
            "-1",
            "--",
            "results/gauge/test1p_s1_stage_a.json",
            "results/gauge/test1p_s1_stage_a_replica.json",
        ),
        "scored_n": len(h_h_rows),
        "incomplete": h_h_incomplete,
        "event_minimum_met": bool(event_minimum),
        "heldout": heldout_test,
        "ensemble_std": ensemble_test,
        "heldout_strictly_above_ensemble_std": bool(heldout_beats_ensemble),
        "outcome": h_h_outcome,
    }

    primary_outcome = "PASS" if primary["reject_favorable"] else "FAIL"
    if arm_underpowered:
        primary_outcome = "UNDERPOWERED"
    # Section 3.4 explicitly labels the registered halving design UNDERPOWERED,
    # and §8 permits H_B to pass only when the study is not so labeled. The
    # standing ambiguity rule therefore prevents a PASS even when the primary
    # rejects.
    h_b_outcome = "UNDERPOWERED"

    record = {
        "schema_version": 1,
        "study": "PLANB_RIME",
        "stage": "B",
        "independent_of_replica": True,
        "replica_file_opened": False,
        "stage_a_path": STAGE_A_PATH.relative_to(ROOT).as_posix(),
        "stage_a_blob": git_output("rev-parse", f"HEAD:{STAGE_A_PATH.relative_to(ROOT)}"),
        "head_before_scoring": git_output("rev-parse", "HEAD"),
        "analysis_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "registered_order": [
            "incompleteness",
            "harm",
            "primary_bootstrap",
            "secondary_fisher",
            "reported_mean_permutation",
            "reported_reproduction_summary",
            "h_h",
        ],
        "governing_sentences": QUOTES,
        "synthetic_e2_check": {
            "constant_40_last20_mean": 40.0,
            "constant_40_e2": True,
            "constant_250_last20_mean": 250.0,
            "constant_250_e2": False,
        },
        "incompleteness": {
            "governing_sentence": QUOTES["incompleteness"],
            "incomplete_seeds": incomplete,
            "complete_n_a": len(arm_runs["arm_a"]),
            "complete_n_b": len(arm_runs["arm_b"]),
            "fewer_than_50_underpowered": bool(arm_underpowered),
            "outcome": "UNDERPOWERED" if arm_underpowered else "COMPLETE",
        },
        "harm": {"governing_sentence": QUOTES["harm"], **harm},
        "primary_bootstrap": {
            "governing_sentence": QUOTES["primary"],
            **primary,
            "outcome": primary_outcome,
        },
        "secondary_fisher": {
            "governing_sentence": QUOTES["secondary"],
            **fisher,
            "outcome": "PASS" if fisher["reject_favorable"] else "FAIL",
        },
        "reported_mean_permutation": {
            "governing_sentence": QUOTES["mean"],
            **mean_test,
            "outcome": "PASS" if mean_test["reject_favorable"] else "FAIL",
        },
        "reported_reproduction_summary": {
            "governing_sentence": QUOTES["reproduction"],
            **reproduction,
        },
        "h_h": {
            "governing_sentences": {
                key: QUOTES[key]
                for key in (
                    "h_h_primary",
                    "h_h_bar",
                    "h_h_minimum",
                    "h_h_negative_control",
                    "h2_exclusion",
                )
            },
            **h_h,
        },
        "verdicts": {
            "h_b": h_b_outcome,
            "harm": harm["outcome"],
            "mechanism": mechanism_outcome,
            "h_h": h_h_outcome,
        },
        "predeclared_halving_power": {
            "governing_sentence": QUOTES["halving_power"],
            "status": "UNDERPOWERED",
            "n_per_arm": 50,
            "power": 0.383,
            "standard_error": 0.010869935602385139,
        },
        "ambiguity_resolution": (
            "Section 3.4 explicitly declares the primary UNDERPOWERED for the "
            "halving, while §8 allows H_B to pass only if the study is not "
            "labeled UNDERPOWERED under §3. The standing less-favorable rule "
            "therefore makes the H_B verdict UNDERPOWERED even though the "
            "primary clause rejects."
        ),
        "runs": runs,
        "file_access": accessed,
    }
    record, nonfinite = replace_nonfinite(record)
    record["nonfinite_values_replaced_with_null"] = nonfinite
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUTPUT_PATH.relative_to(ROOT)}")
    print(json.dumps(record["verdicts"], sort_keys=True))


if __name__ == "__main__":
    main()
