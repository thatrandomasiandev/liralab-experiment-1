#!/usr/bin/env python3
"""Generate the report-only Stoc-vs-Plan-B protocol-audit statistics and figure."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom, fisher_exact, norm


ROOT = Path(__file__).resolve().parents[3]
STOC_SOURCE = ROOT / "results" / "stoc_teacher_measured.json"
PLANB_SOURCE = ROOT / "results" / "planb" / "planb_stage_b_scores.json"
PLANB_STAGE_A_SOURCE = ROOT / "results" / "planb" / "planb_stage_a.json"
OUTPUT_JSON = ROOT / "results" / "review" / "protocol_audit_stoc_vs_planb_numbers.json"
OUTPUT_FIGURE = ROOT / "results" / "figures" / "protocol_audit_stoc_vs_planb.png"

STOC_EXPERIMENT = "PEBBLE_nullspace_stoc_mistake_m0.2_fb1000"
PLANB_EXPERIMENT = "PEBBLE_planb_control_m0.2_fb1000"
E2_THRESHOLD = 100.0


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe(values: np.ndarray) -> dict[str, Any]:
    return {
        "n": int(values.size),
        "mean": float(np.mean(values)),
        "sample_sd": float(np.std(values, ddof=1)),
        "min": float(np.min(values)),
        "q25_linear": float(np.quantile(values, 0.25, method="linear")),
        "median_linear": float(np.quantile(values, 0.5, method="linear")),
        "q75_linear": float(np.quantile(values, 0.75, method="linear")),
        "max": float(np.max(values)),
        "e2_count_below_100": int(np.sum(values < E2_THRESHOLD)),
        "values": [float(value) for value in values],
    }


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    z = float(norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    estimate = successes / trials
    denominator = 1.0 + z * z / trials
    center = (estimate + z * z / (2.0 * trials)) / denominator
    radius = (
        z
        * math.sqrt(
            estimate * (1.0 - estimate) / trials + z * z / (4.0 * trials * trials)
        )
        / denominator
    )
    return center - radius, center + radius


def fisher_result(zero_pool_size: int) -> dict[str, Any]:
    table = [[2, 8], [0, zero_pool_size]]
    one_sided = fisher_exact(table, alternative="greater")
    two_sided = fisher_exact(table, alternative="two-sided")
    return {
        "table": table,
        "alternative_one_sided": "Stoc collapse rate greater",
        "odds_ratio": (
            float(one_sided.statistic) if np.isfinite(one_sided.statistic) else "infinity"
        ),
        "p_one_sided_exact": float(one_sided.pvalue),
        "p_two_sided_exact": float(two_sided.pvalue),
    }


def ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ordered = np.sort(values)
    return ordered, np.arange(1, ordered.size + 1, dtype=float) / ordered.size


def hardware_inventory(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fields = ("gpu_name", "hostname", "cuda", "cudnn", "torch", "git_hash")
    inventory: dict[str, Any] = {}
    for population in ("arm_a", "arm_b", "h1", "s1"):
        selected = [row for row in rows if row["population"] == population]
        versions = [row.get("run_versions") or {} for row in selected]
        values: dict[str, Any] = {"n_runs": len(selected)}
        for field in fields:
            observed = {
                version[field] for version in versions if version.get(field) is not None
            }
            values[field] = sorted(observed, key=str)
            values[f"{field}_missing_n"] = sum(version.get(field) is None for version in versions)
        inventory[population] = values
    return inventory


def main() -> None:
    stoc = load_json(STOC_SOURCE)
    planb = load_json(PLANB_SOURCE)
    planb_stage_a = load_json(PLANB_STAGE_A_SOURCE)

    stoc_rows = [
        row
        for row in stoc["runs"]
        if row["experiment"] == STOC_EXPERIMENT and row["arm"] == "M"
    ]
    planb_rows = [
        row
        for row in planb["runs"]
        if row["experiment"] == PLANB_EXPERIMENT and row["population"] == "arm_a"
    ]
    if [row["seed"] for row in stoc_rows] != list(range(21051, 21061)):
        raise ValueError("Stoc source did not contain exactly seeds 21051-21060 in order")
    if [row["seed"] for row in planb_rows] != list(range(21104, 21154)):
        raise ValueError("Plan B source did not contain exactly seeds 21104-21153 in order")

    stoc_returns = np.asarray(
        [row["e2"]["last20_mean"] for row in stoc_rows], dtype=np.float64
    )
    planb_returns = np.asarray(
        [row["final_return"] for row in planb_rows], dtype=np.float64
    )

    pooled_successes = 2
    pooled_trials = 73
    pooled_rate = pooled_successes / pooled_trials
    wilson_low, wilson_high = wilson_interval(pooled_successes, pooled_trials)
    chance = {
        "status": "POST-HOC / REPORT-ONLY",
        "stoc_2_of_10_vs_planb_a_0_of_50": fisher_result(50),
        "stoc_2_of_10_vs_all_opened_controls_0_of_63": fisher_result(63),
        "pooled_rate_2_of_73": pooled_rate,
        "pooled_rate_wilson_95": [wilson_low, wilson_high],
        "binomial_n": 10,
        "binomial_p_assumed": pooled_rate,
        "binomial_probability_exactly_2": float(binom.pmf(2, 10, pooled_rate)),
        "binomial_probability_at_least_2": float(binom.sf(1, 10, pooled_rate)),
    }

    numbers = {
        "status": "REPORT-ONLY / POST-HOC; no verdict or preregistration change",
        "sources": {
            str(STOC_SOURCE.relative_to(ROOT)): {
                "sha256": sha256(STOC_SOURCE),
                "keys": "runs[experiment==STOC_EXPERIMENT].e2.last20_mean",
            },
            str(PLANB_SOURCE.relative_to(ROOT)): {
                "sha256": sha256(PLANB_SOURCE),
                "keys": "runs[population==arm_a].final_return",
            },
            str(PLANB_STAGE_A_SOURCE.relative_to(ROOT)): {
                "sha256": sha256(PLANB_STAGE_A_SOURCE),
                "keys": "runs[].run_versions",
            },
        },
        "final_return_last20": {
            "stoc_mistake": describe(stoc_returns),
            "planb_arm_a": describe(planb_returns),
        },
        "stoc_reproduction_fraction": {
            "status": "unavailable",
            "reason": (
                "No committed Stoc-pool source inspected by this script contains the "
                "per-run flipped-label reproduction fraction."
            ),
        },
        "chance": chance,
        "hardware_from_versions_json": hardware_inventory(planb_stage_a["runs"]),
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(numbers, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, (ax_ecdf, ax_box) = plt.subplots(
        1, 2, figsize=(10.8, 4.7), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    colors = {"Stoc Mistake": "#B33A3A", "Plan B arm A": "#245A82"}
    for label, values in (
        ("Stoc Mistake", stoc_returns),
        ("Plan B arm A", planb_returns),
    ):
        x, y = ecdf(values)
        ax_ecdf.step(x, y, where="post", linewidth=2.2, color=colors[label], label=label)
        ax_ecdf.scatter(x, y, s=18, color=colors[label], alpha=0.75, zorder=3)
    ax_ecdf.axvline(
        E2_THRESHOLD, color="#333333", linestyle="--", linewidth=1.2, label="E2 threshold"
    )
    ax_ecdf.set_xlabel("Last-20 mean true return")
    ax_ecdf.set_ylabel("Empirical cumulative fraction")
    ax_ecdf.set_ylim(0.0, 1.03)
    ax_ecdf.grid(axis="both", alpha=0.18)
    ax_ecdf.legend(frameon=False, loc="lower right")

    box = ax_box.boxplot(
        [stoc_returns, planb_returns],
        tick_labels=["Stoc\n(n=10)", "Plan B A\n(n=50)"],
        widths=0.5,
        patch_artist=True,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "#222222"},
        medianprops={"color": "#111111", "linewidth": 1.7},
    )
    for patch, color in zip(box["boxes"], colors.values(), strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.32)
        patch.set_edgecolor(color)
    for index, (values, color) in enumerate(
        ((stoc_returns, colors["Stoc Mistake"]), (planb_returns, colors["Plan B arm A"])),
        start=1,
    ):
        offsets = np.linspace(-0.13, 0.13, values.size)
        ax_box.scatter(
            np.full(values.size, index) + offsets,
            values,
            s=20,
            color=color,
            alpha=0.7,
            edgecolor="none",
            zorder=3,
        )
    ax_box.axhline(E2_THRESHOLD, color="#333333", linestyle="--", linewidth=1.2)
    ax_box.set_ylabel("Last-20 mean true return")
    ax_box.grid(axis="y", alpha=0.18)

    fig.suptitle(
        "REPORT-ONLY: Stoc Mistake vs concurrent Plan B control",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.015,
        "Raw points are runs; diamonds are means. Stoc reproduction fractions were not available.",
        ha="center",
        fontsize=9,
        color="#444444",
    )
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.93))
    OUTPUT_FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FIGURE, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"wrote {OUTPUT_JSON.relative_to(ROOT)}")
    print(f"wrote {OUTPUT_FIGURE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
