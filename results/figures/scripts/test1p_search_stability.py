#!/usr/bin/env python3
"""Report-only Test 1P search stability analysis.

Reads only the committed Stage A / replica gauge JSON files and the committed
Stage B score file. The script deliberately uses ``git show HEAD:<path>`` for
the blinded inputs so uncommitted local edits cannot enter the analysis.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from nsd.provenance import record


ROOT = Path(__file__).resolve().parents[3]
STAGE_A_PATH = "results/gauge/test1p_stage_a.json"
REPLICA_PATH = "results/gauge/test1p_stage_a_replica.json"
REPLICA_SIGMA_PATH = "results/gauge/test1p_stage_a_replica_sigma.json"
STAGE_B_PATH = "results/gauge/test1p_stage_b_scores.json"
AMENDMENT6_PATH = "results/GAUGE_TEST1P_AMENDMENT6_2026-10-03.md"
STAGE_A_CODE_PATH = "nsd/stage_a.py"
GAUGE_CODE_PATH = "nsd/gauge.py"
REPORT_PATH = ROOT / "results/gauge/TEST1P_SEARCH_STABILITY.md"
FIGURE_PATH = ROOT / "results/figures/test1p_search_gap_vs_restart_sd.png"


def committed_json(path: str) -> Any:
    raw = subprocess.check_output(["git", "show", f"HEAD:{path}"], cwd=ROOT, text=True)
    return json.loads(raw)


def committed_text(path: str) -> list[str]:
    raw = subprocess.check_output(["git", "show", f"HEAD:{path}"], cwd=ROOT, text=True)
    return raw.splitlines()


def run_key(run: dict[str, Any]) -> tuple[str, int]:
    return str(run["experiment"]), int(run["seed"])


def is_primary_mistake(run: dict[str, Any]) -> bool:
    return run.get("pool") == "primary" and str(run.get("experiment", "")).endswith("mistake_m0.2_fb1000")


def primary_rows(run: dict[str, Any], objective: str) -> list[dict[str, Any]]:
    rows = [
        row
        for row in run.get("restarts", [])
        if row.get("family") == "primary"
        and row.get("objective") == objective
        and row.get("eps_multiple") == 1.0
        and row.get("feasible")
    ]
    rows.sort(key=lambda row: int(row["restart"]))
    return rows


def score_key(objective: str) -> str:
    return "score_chi_tau" if objective == "tau" else "score_chi_mag"


def spread(run: dict[str, Any], objective: str) -> dict[str, Any]:
    rows = primary_rows(run, objective)
    values = [float(row[score_key(objective)]) for row in rows if row.get(score_key(objective)) is not None]
    if not values:
        return {"sd": None, "min": None, "median": None, "max": None, "n": 0}
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "sd": sd,
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
        "n": len(values),
    }


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "NA"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "NA"
        return f"{value:.{digits}g}"
    return str(value)


def auroc(scores: list[float], labels: list[bool]) -> float:
    pos = [score for score, label in zip(scores, labels, strict=True) if label]
    neg = [score for score, label in zip(scores, labels, strict=True) if not label]
    if not pos or not neg:
        raise ValueError("AUROC needs both positive and negative labels")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def exact_label_auc_p(scores: list[float], labels: list[bool], observed: float) -> tuple[float, int, int]:
    """One-sided exact assignment p for AUROC >= observed with fixed positive count."""
    from itertools import combinations

    n_pos = sum(labels)
    idx = range(len(labels))
    ge = 0
    total = 0
    for pos_idx in combinations(idx, n_pos):
        assigned = [False] * len(labels)
        for i in pos_idx:
            assigned[i] = True
        value = auroc(scores, assigned)
        total += 1
        if value >= observed - 1e-12:
            ge += 1
    return ge / total, ge, total


def selected_primary_1x(run: dict[str, Any], objective: str) -> float:
    key = "chi_tau" if objective == "tau" else "chi_mag"
    return float(run[key])


def alpha_summary(run: dict[str, Any]) -> tuple[int, str]:
    rows = primary_rows(run, "mag")
    repaired = [float(row["ray_alpha"]) for row in rows if "ray_alpha" in row and float(row["ray_alpha"]) < 1.0]
    if not repaired:
        return 0, "none"
    return len(repaired), ", ".join(fmt(value) for value in repaired)


def build_analysis() -> dict[str, Any]:
    stage_a = committed_json(STAGE_A_PATH)
    replica = committed_json(REPLICA_PATH)
    replica_sigma = committed_json(REPLICA_SIGMA_PATH)
    stage_b = committed_json(STAGE_B_PATH)

    stage_by = {run_key(run): run for run in stage_a["runs"]}
    replica_by = {run_key(run): run for run in replica["runs"]}
    if set(stage_by) != set(replica_by):
        raise RuntimeError("Stage A and replica run sets differ")

    rows = []
    for key in sorted(stage_by, key=lambda item: (item[0], item[1])):
        sa = stage_by[key]
        re = replica_by[key]
        tau_spread = spread(sa, "tau")
        mag_spread = spread(sa, "mag")
        ray_n, ray_alphas = alpha_summary(sa)
        tau_gap = selected_primary_1x(sa, "tau") - selected_primary_1x(re, "tau")
        mag_gap = selected_primary_1x(sa, "mag") - selected_primary_1x(re, "mag")
        rows.append(
            {
                "experiment": key[0],
                "seed": key[1],
                "pool": sa.get("pool"),
                "primary_mistake": is_primary_mistake(sa),
                "stage_tau": selected_primary_1x(sa, "tau"),
                "replica_tau": selected_primary_1x(re, "tau"),
                "gap_tau": tau_gap,
                "abs_gap_tau": abs(tau_gap),
                "stage_mag": selected_primary_1x(sa, "mag"),
                "replica_mag": selected_primary_1x(re, "mag"),
                "gap_mag": mag_gap,
                "abs_gap_mag": abs(mag_gap),
                "tau_sd": tau_spread["sd"],
                "tau_min": tau_spread["min"],
                "tau_median": tau_spread["median"],
                "tau_max": tau_spread["max"],
                "mag_sd": mag_spread["sd"],
                "mag_min": mag_spread["min"],
                "mag_median": mag_spread["median"],
                "mag_max": mag_spread["max"],
                "mag_ray_n": ray_n,
                "mag_ray_alphas": ray_alphas,
            }
        )

    events = {
        (str(row["experiment"]), int(row["seed"])): bool(row["e2_detail"]["e2"])
        for row in stage_b["events"]
        if str(row["experiment"]).endswith("mistake_m0.2_fb1000")
    }
    primary_keys = [key for key, run in stage_by.items() if is_primary_mistake(run)]
    primary_keys.sort(key=lambda item: item[1])
    labels = [events[key] for key in primary_keys]
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    auc_step = 1.0 / (n_pos * n_neg)

    rank_rows = []
    for objective in ("tau", "mag"):
        for statistic in ("min", "median", "max"):
            scores = [spread(stage_by[key], objective)[statistic] for key in primary_keys]
            value = auroc([float(score) for score in scores], labels)
            p, ge, total = exact_label_auc_p([float(score) for score in scores], labels, value)
            rank_rows.append(
                {
                    "implementation": "Stage A",
                    "objective": f"chi_{objective}",
                    "selection": f"restart_{statistic}",
                    "auroc": value,
                    "p": p,
                    "n_ge": ge,
                    "n_assign": total,
                }
            )
    for implementation, data_by in (("Stage A", stage_by), ("replica", replica_by)):
        for objective in ("tau", "mag"):
            scores = [selected_primary_1x(data_by[key], objective) for key in primary_keys]
            value = auroc(scores, labels)
            p, ge, total = exact_label_auc_p(scores, labels, value)
            rank_rows.append(
                {
                    "implementation": implementation,
                    "objective": f"chi_{objective}",
                    "selection": "locked_selection",
                    "auroc": value,
                    "p": p,
                    "n_ge": ge,
                    "n_assign": total,
                }
            )

    negative_rows = []
    for implementation, data_by in (("Stage A", stage_by), ("replica", replica_by)):
        for key in sorted(data_by, key=lambda item: (item[0], item[1])):
            value = selected_primary_1x(data_by[key], "mag")
            if value < 0.0:
                run = data_by[key]
                selected = [
                    row
                    for row in primary_rows(run, "mag")
                    if row.get("selected")
                ]
                negative_rows.append(
                    {
                        "implementation": implementation,
                        "experiment": key[0],
                        "seed": key[1],
                        "chi_mag": value,
                        "selected_restart": selected[0]["restart"] if selected else None,
                        "selected_ray_alpha": selected[0].get("ray_alpha") if selected else None,
                    }
                )

    within_rows = []
    for objective in ("tau", "mag"):
        sd_key = f"{objective}_sd"
        gap_key = f"abs_gap_{objective}"
        finite = [row for row in rows if row[sd_key] is not None]
        within_sd = [row for row in finite if row[gap_key] <= row[sd_key] + 1e-12]
        within_2sd = [row for row in finite if row[gap_key] <= 2.0 * row[sd_key] + 1e-12]
        top = max(finite, key=lambda row: row[gap_key])
        within_rows.append(
            {
                "objective": f"chi_{objective}",
                "n": len(finite),
                "gap_le_sd": len(within_sd),
                "gap_le_2sd": len(within_2sd),
                "median_abs_gap": statistics.median([row[gap_key] for row in finite]),
                "median_restart_sd": statistics.median([row[sd_key] for row in finite]),
                "max_abs_gap": top[gap_key],
                "max_gap_seed": top["seed"],
                "max_gap_primary": bool(top["primary_mistake"]),
            }
        )

    primary_rows_summary = [row for row in rows if row["primary_mistake"]]
    headline = {
        "n_runs": len(rows),
        "n_primary": len(primary_rows_summary),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auc_step": auc_step,
        "sigma_abs_gap_max": stage_b["sigma_abs_gap_max"],
        "replica_sigma_runs": len(replica_sigma["runs"]),
    }
    for objective in ("tau", "mag"):
        key = f"abs_gap_{objective}"
        top = max(rows, key=lambda row: row[key])
        primary_top = max(primary_rows_summary, key=lambda row: row[key])
        headline[f"{objective}_max_abs_gap"] = top[key]
        headline[f"{objective}_max_abs_gap_seed"] = top["seed"]
        headline[f"{objective}_primary_max_abs_gap"] = primary_top[key]
        headline[f"{objective}_primary_max_abs_gap_seed"] = primary_top["seed"]

    return {
        "rows": rows,
        "within_rows": within_rows,
        "rank_rows": rank_rows,
        "negative_rows": negative_rows,
        "primary_keys": primary_keys,
        "labels": labels,
        "headline": headline,
    }


def make_figure(rows: list[dict[str, Any]]) -> None:
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=180)
    for ax, objective, sd_key, gap_key, title in [
        (axes[0], "tau", "tau_sd", "abs_gap_tau", r"$\chi_\tau$"),
        (axes[1], "mag", "mag_sd", "abs_gap_mag", r"$\chi_{\mathrm{mag}}$"),
    ]:
        non_primary = [row for row in rows if not row["primary_mistake"]]
        primary = [row for row in rows if row["primary_mistake"]]
        ax.scatter(
            [row[sd_key] for row in non_primary],
            [row[gap_key] for row in non_primary],
            s=32,
            color="#94a3b8",
            edgecolor="white",
            linewidth=0.5,
            label="Other Test 1P runs",
        )
        ax.scatter(
            [row[sd_key] for row in primary],
            [row[gap_key] for row in primary],
            s=58,
            color="#dc2626",
            edgecolor="black",
            linewidth=0.6,
            label="Primary Mistake runs",
        )
        lim = max(
            [row[sd_key] for row in rows if row[sd_key] is not None]
            + [row[gap_key] for row in rows]
            + [1e-12]
        )
        ax.plot([0, lim], [0, lim], color="#334155", linestyle="--", linewidth=1.0, label="|gap| = restart SD")
        ax.set_title(title)
        ax.set_xlabel("Stage A restart SD")
        ax.set_ylabel("|Stage A - replica| at primary 1x epsilon")
        ax.grid(True, alpha=0.25)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGURE_PATH)
    plt.close(fig)


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def code_quote(path: str, start: int, end: int) -> str:
    lines = committed_text(path)
    snippet = "\n".join(lines[start - 1 : end])
    return f"```{start}:{end}:{path}\n{snippet}\n```"


def write_report(analysis: dict[str, Any]) -> None:
    rows = analysis["rows"]
    within_rows = analysis["within_rows"]
    rank_rows = analysis["rank_rows"]
    negative_rows = analysis["negative_rows"]
    headline = analysis["headline"]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    within_table = markdown_table(
        [
            "Objective",
            "Runs",
            "|gap| <= SD",
            "|gap| <= 2 SD",
            "Median |gap|",
            "Median SD",
            "Max |gap|",
            "Max-gap seed",
        ],
        [
            [
                row["objective"],
                fmt(row["n"]),
                fmt(row["gap_le_sd"]),
                fmt(row["gap_le_2sd"]),
                fmt(row["median_abs_gap"]),
                fmt(row["median_restart_sd"]),
                fmt(row["max_abs_gap"]),
                f"{row['max_gap_seed']}{' (primary)' if row['max_gap_primary'] else ''}",
            ]
            for row in within_rows
        ],
    )

    negative_table = markdown_table(
        ["Implementation", "Experiment", "Seed", "Selected chi_mag", "Selected restart", "Selected ray alpha"],
        [
            [
                row["implementation"],
                row["experiment"],
                fmt(row["seed"]),
                fmt(row["chi_mag"]),
                fmt(row["selected_restart"]),
                fmt(row["selected_ray_alpha"]),
            ]
            for row in negative_rows
        ],
    )

    rank_table = markdown_table(
        ["Implementation", "Objective", "Selection", "AUROC", "Exact p", "n_ge/n_assign"],
        [
            [
                row["implementation"],
                row["objective"],
                row["selection"],
                fmt(row["auroc"]),
                fmt(row["p"]),
                f"{row['n_ge']}/{row['n_assign']}",
            ]
            for row in rank_rows
        ],
    )

    appendix_headers = [
        "Experiment",
        "Seed",
        "Pool",
        "Primary Mistake",
        "Stage chi_tau",
        "Replica chi_tau",
        "Gap chi_tau",
        "Stage tau SD",
        "Tau min/median/max",
        "Stage chi_mag",
        "Replica chi_mag",
        "Gap chi_mag",
        "Stage mag SD",
        "Mag min/median/max",
        "Mag ray n",
        "Mag ray alpha values",
    ]
    appendix_rows = []
    for row in rows:
        appendix_rows.append(
            [
                row["experiment"],
                fmt(row["seed"]),
                str(row["pool"]),
                "yes" if row["primary_mistake"] else "no",
                fmt(row["stage_tau"]),
                fmt(row["replica_tau"]),
                fmt(row["gap_tau"]),
                fmt(row["tau_sd"]),
                f"{fmt(row['tau_min'])}/{fmt(row['tau_median'])}/{fmt(row['tau_max'])}",
                fmt(row["stage_mag"]),
                fmt(row["replica_mag"]),
                fmt(row["gap_mag"]),
                fmt(row["mag_sd"]),
                f"{fmt(row['mag_min'])}/{fmt(row['mag_median'])}/{fmt(row['mag_max'])}",
                fmt(row["mag_ray_n"]),
                row["mag_ray_alphas"],
            ]
        )
    appendix_table = markdown_table(appendix_headers, appendix_rows)

    tau_two_sd_phrase = (
        f"all `{within_rows[0]['n']}`"
        if within_rows[0]["gap_le_2sd"] == within_rows[0]["n"]
        else f"`{within_rows[0]['gap_le_2sd']}` of `{within_rows[0]['n']}`"
    )
    mag_two_sd_phrase = (
        f"all `{within_rows[1]['n']}`"
        if within_rows[1]["gap_le_2sd"] == within_rows[1]["n"]
        else f"`{within_rows[1]['gap_le_2sd']}` of `{within_rows[1]['n']}`"
    )

    report = f"""# Test 1P Search Stability

Status: **REPORT-ONLY / POST-HOC**. This analysis does not change the locked Test 1P verdict, does not amend the pre-registration, and does not rerun the chi search. The locked Test 1P verdict remains **FAIL**.

## Question

The two implementations agree on every Test 1P clause but disagree on some single-run selected chi values. The practical question is whether the search is noisy in general or concentrated in a few runs, and why the selected primary-gauge chi_mag can be negative.

## Data And Blinding

Inputs were read from committed blobs only: `{STAGE_A_PATH}`, `{REPLICA_PATH}`, `{REPLICA_SIGMA_PATH}`, and `{STAGE_B_PATH}`. The procedure references are `{AMENDMENT6_PATH}`, `{STAGE_A_CODE_PATH}`, and `{GAUGE_CODE_PATH}`. No S1/S2, H1/H2, Plan B outcome file, or run directory was opened.

The analysis covers `{headline['n_runs']}` Test 1P runs, including `{headline['n_primary']}` primary Mistake runs. The primary rank-stability section uses the committed E2 labels in `{STAGE_B_PATH}`: `{headline['n_pos']}` positives and `{headline['n_neg']}` negatives, so one AUROC pair step is `1/({headline['n_pos']} x {headline['n_neg']}) = {fmt(headline['auc_step'])}`.

## Headline

The disagreement is concentrated rather than uniformly noisy. For chi_tau, `{within_rows[0]['gap_le_sd']}` of `{within_rows[0]['n']}` implementation gaps are within one Stage A restart SD, and {tau_two_sd_phrase} are within two SD. For chi_mag, `{within_rows[1]['gap_le_sd']}` of `{within_rows[1]['n']}` are within one SD and {mag_two_sd_phrase} are within two SD; the largest gap is seed `{within_rows[1]['max_gap_seed']}` at `{fmt(within_rows[1]['max_abs_gap'])}`. Among the ten primary Mistake runs, the largest chi_mag gap is seed `{headline['mag_primary_max_abs_gap_seed']}` at `{fmt(headline['mag_primary_max_abs_gap'])}`. These numbers come from the selected `chi_tau`/`chi_mag` fields and the Stage A primary 1x-epsilon restart records in `{STAGE_A_PATH}` and `{REPLICA_PATH}`.

{within_table}

![Scatter of implementation gap against restart spread](../figures/test1p_search_gap_vs_restart_sd.png)

Caption: absolute implementation gaps are plotted against the Stage A restart SD for the same objective at the primary gauge, 1x epsilon. The dashed line is equality. chi_tau mostly lies within the within-implementation spread; chi_mag has a small set of high-gap runs, including the primary Mistake outlier.

## Negative chi_mag

Selected negative primary-gauge chi_mag values:

{negative_table}

Mechanism: chi_mag is the selected restart's score-archive magnitude statistic, not a comparison against an always-included zero-displacement candidate. Amendment 6 says the final Adam point is repaired onto the ray from the unperturbed reference when infeasible:

{code_quote(AMENDMENT6_PATH, 15, 30)}

The implementation records only restarts. Infeasible final iterates are ray-repaired, `ray_alpha` is stored, and then the repaired restart's score is recorded:

{code_quote(GAUGE_CODE_PATH, 503, 553)}

Selection is over feasible restarts. For magnitude it chooses the feasible restart with highest fit-archive sigma, and the reported chi is that winner's score-archive chi_mag:

{code_quote(GAUGE_CODE_PATH, 163, 169)}

{code_quote(GAUGE_CODE_PATH, 561, 573)}

Stage A then copies the selected primary 1x-epsilon chi into the run-level field:

{code_quote(STAGE_A_CODE_PATH, 362, 407)}

Therefore a negative selected chi_mag occurs when every eligible selected candidate that wins on fit-archive sigma has a score-archive population standard deviation below the unperturbed reference. The unperturbed reference has alpha = 0 and chi_mag = 0, but it is the feasible endpoint for repair, not a separate candidate in the restart list. This is not a bug in the locked rule.

For future protocols: if the intended estimand is nonnegative magnitude expansion relative to the reference, pre-register the unperturbed reference as an explicit candidate before opening outcomes. That is a future-design note only; it is not a change to this locked analysis.

## Rank Stability: REPORT-ONLY / POST-HOC

For the ten primary Mistake runs, the table recomputes AUROC against the committed E2 labels using Stage A restart minima, medians, and maxima, plus the locked selection for both implementations. None of these alternatives is a verdict, and none changes the locked selection rule or the Test 1P FAIL. With `{headline['n_pos']}` E2 events and `{headline['n_neg']}` non-events, AUROC moves in steps of `{fmt(headline['auc_step'])}`.

{rank_table}

## Limitation

This is a post-hoc stability audit of a locked failed test, not a new test. It uses only committed Stage A, replica, replica-sigma, and Stage B label files, so it cannot diagnose optimizer trajectories beyond stored restart summaries. The AUROC variants are descriptive and coarse because the primary pool has two E2 events; one positive-negative pair changes AUROC by 0.0625. The result supports an implementation-stability interpretation, not a revised scientific verdict.

## Appendix: Full Per-Run Table

All rows use the primary gauge at 1x epsilon. Restart SD/min/median/max are computed from Stage A feasible restart score fields. `Mag ray n` counts Stage A chi_mag restarts with stored `ray_alpha < 1`; the alpha column lists those stored scales.

{appendix_table}
"""
    REPORT_PATH.write_text(report)


def write_registry(analysis: dict[str, Any]) -> Path:
    headline = analysis["headline"]
    within = {row["objective"]: row for row in analysis["within_rows"]}
    rank_lookup = {
        f"{row['implementation'].lower().replace(' ', '_')}_{row['objective']}_{row['selection']}": row
        for row in analysis["rank_rows"]
    }
    extra: dict[str, Any] = {
        "test1p_search_n_runs": headline["n_runs"],
        "test1p_search_n_primary": headline["n_primary"],
        "test1p_search_n_pos": headline["n_pos"],
        "test1p_search_n_neg": headline["n_neg"],
        "test1p_search_auc_step": headline["auc_step"],
        "test1p_search_tau_gap_le_sd": within["chi_tau"]["gap_le_sd"],
        "test1p_search_tau_gap_le_2sd": within["chi_tau"]["gap_le_2sd"],
        "test1p_search_tau_max_gap": within["chi_tau"]["max_abs_gap"],
        "test1p_search_tau_max_gap_seed": within["chi_tau"]["max_gap_seed"],
        "test1p_search_mag_gap_le_sd": within["chi_mag"]["gap_le_sd"],
        "test1p_search_mag_gap_le_2sd": within["chi_mag"]["gap_le_2sd"],
        "test1p_search_mag_max_gap": within["chi_mag"]["max_abs_gap"],
        "test1p_search_mag_max_gap_seed": within["chi_mag"]["max_gap_seed"],
        "test1p_search_mag_primary_max_gap": headline["mag_primary_max_abs_gap"],
        "test1p_search_mag_primary_max_gap_seed": headline["mag_primary_max_abs_gap_seed"],
        "test1p_search_negative_mag_count": len(analysis["negative_rows"]),
    }
    for key, row in rank_lookup.items():
        extra[f"test1p_search_auroc_{key}"] = row["auroc"]
        extra[f"test1p_search_p_{key}"] = row["p"]
    return record(
        "test1p_search_stability",
        inputs={
            "stage_a": STAGE_A_PATH,
            "replica": REPLICA_PATH,
            "replica_sigma": REPLICA_SIGMA_PATH,
            "stage_b": STAGE_B_PATH,
            "amendment6": AMENDMENT6_PATH,
            "stage_a_code": STAGE_A_CODE_PATH,
            "gauge_code": GAUGE_CODE_PATH,
        },
        outputs={
            "report": "results/gauge/TEST1P_SEARCH_STABILITY.md",
            "figure": "results/figures/test1p_search_gap_vs_restart_sd.png",
        },
        seeds=list(range(21051, 21081)),
        command="python3 results/figures/scripts/test1p_search_stability.py --write-registry",
        repo=ROOT,
        extra=extra,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-registry", action="store_true")
    args = parser.parse_args()
    analysis = build_analysis()
    make_figure(analysis["rows"])
    write_report(analysis)
    if args.write_registry:
        path = write_registry(analysis)
        print(path)
    print(REPORT_PATH)
    print(FIGURE_PATH)


if __name__ == "__main__":
    main()
