#!/usr/bin/env python3
"""Design power under between-run AUROC spread.

This is the Amendment 2 design simulation with one change: the per-run
AUROC is drawn from Normal(0.60, sd) instead of being the Mann–Whitney
statistic of a common location shift. Class counts, eligibility, the
Wilcoxon call, and the GO rule are the ones that reproduce the locked
Amendment 2 figures. The calculation does not read a phase-2 file.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

SEED = 20261011
N_STUDIES = 2000
N_RUNS = 36
N_INSTANCES = 4320
FLIP_P = 0.2
AUROC_MEAN = 0.60
MIN_CLASS = 5
MEDIAN_BAR = 0.55
ALPHA = 0.05
SDS = (0.05, 0.10)
FRACTIONS = (0.5, 5 / 864)


def _go(aurocs: list[float]) -> dict:
    if not aurocs:
        return {"go": False, "reject": False, "median_ok": False, "median": None, "p": None}
    values = np.asarray(aurocs, dtype=np.float64)
    median = float(np.median(values))
    diffs = values - 0.5
    diffs = diffs[np.isfinite(diffs)]
    diffs = diffs[diffs != 0.0]
    if diffs.size == 0:
        return {
            "go": False,
            "reject": False,
            "median_ok": bool(median >= MEDIAN_BAR),
            "median": median,
            "p": None,
        }
    p_value = float(wilcoxon(diffs, alternative="greater", zero_method="wilcox", method="exact").pvalue)
    reject = bool(p_value < ALPHA)
    median_ok = bool(median >= MEDIAN_BAR)
    return {
        "go": bool(reject and median_ok),
        "reject": reject,
        "median_ok": median_ok,
        "median": median,
        "p": p_value,
    }


def spread_cells(
    *,
    seed: int = SEED,
    n_studies: int = N_STUDIES,
    n_runs: int = N_RUNS,
) -> dict:
    """Four cells. One generator, sd then missed fraction, study then run.

    Each run draws ``n_flip``, then ``n_missed``, then the AUROC, whether
    or not the run is eligible.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    cells = []
    for sd in SDS:
        for fraction in FRACTIONS:
            n_go = 0
            n_reject = 0
            n_median = 0
            n_undefined = 0
            count_ineligible = 0
            outside = 0
            outside_and_count_eligible = 0
            eligible_aurocs: list[float] = []
            for _study in range(n_studies):
                run_aurocs: list[float] = []
                for _run in range(n_runs):
                    n_flip = int(rng.binomial(N_INSTANCES, FLIP_P))
                    n_missed = int(rng.binomial(n_flip, fraction)) if n_flip else 0
                    n_caught = n_flip - n_missed
                    draw = float(rng.normal(AUROC_MEAN, sd))
                    count_ok = n_missed >= MIN_CLASS and n_caught >= MIN_CLASS
                    in_unit = np.isfinite(draw) and 0.0 < draw < 1.0
                    if not count_ok:
                        count_ineligible += 1
                    if not in_unit:
                        outside += 1
                        if count_ok:
                            outside_and_count_eligible += 1
                    if not count_ok or not in_unit:
                        continue
                    run_aurocs.append(draw)
                    eligible_aurocs.append(draw)
                outcome = _go(run_aurocs)
                if outcome["p"] is None:
                    n_undefined += 1
                if outcome["go"]:
                    n_go += 1
                if outcome["reject"]:
                    n_reject += 1
                if outcome["median_ok"]:
                    n_median += 1
            total_runs = n_studies * n_runs
            eligible = np.asarray(eligible_aurocs, dtype=np.float64)
            cells.append(
                {
                    "sd": sd,
                    "missed_fraction": fraction,
                    "missed_fraction_label": "1/2" if fraction == 0.5 else "5/864",
                    "n_studies": n_studies,
                    "n_go": n_go,
                    "go_power": n_go / n_studies,
                    "reject_without_median_bar": n_reject / n_studies,
                    "fraction_median_at_least_0.55": n_median / n_studies,
                    "n_undefined_wilcoxon": n_undefined,
                    "mean_count_ineligible_fraction": count_ineligible / total_runs,
                    "n_draws_outside_unit_interval": outside,
                    "n_count_eligible_draws_outside_unit_interval": outside_and_count_eligible,
                    "n_eligible_runs": int(eligible.size),
                    "mean_eligible_auroc": float(eligible.mean()) if eligible.size else None,
                    "sd_eligible_auroc_ddof1": float(eligible.std(ddof=1)) if eligible.size > 1 else None,
                }
            )
    return {
        "rng": "numpy.random.Generator(PCG64)",
        "seed": seed,
        "n_studies": n_studies,
        "n_runs": n_runs,
        "n_instances": N_INSTANCES,
        "flip_probability": FLIP_P,
        "auroc_mean": AUROC_MEAN,
        "auroc_family": "Normal(0.60, sd); a draw outside (0, 1) is non-finite",
        "order": "sd 0.05 then 0.10; within each sd, missed fraction 1/2 then 5/864",
        "draw_order_within_run": "binomial n_flip, binomial n_missed, normal AUROC",
        "go_rule": "one-sided exact Wilcoxon on (AUROC-0.5) rejects and median AUROC >= 0.55",
        "scipy_wilcoxon": "alternative=greater, zero_method=wilcox, method=exact",
        "cells": cells,
    }


def main() -> None:
    payload = spread_cells()
    out = Path(__file__).resolve().parents[1] / "results" / "phase2" / "phase2_auroc_spread_power.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    for cell in payload["cells"]:
        print(
            f"sd={cell['sd']} f={cell['missed_fraction_label']} "
            f"go={cell['go_power']} reject={cell['reject_without_median_bar']} "
            f"median={cell['fraction_median_at_least_0.55']} "
            f"count_inelig={cell['mean_count_ineligible_fraction']} "
            f"mean_auc={cell['mean_eligible_auroc']} sd_auc={cell['sd_eligible_auroc_ddof1']} "
            f"outside={cell['n_draws_outside_unit_interval']}"
        )


if __name__ == "__main__":
    main()
