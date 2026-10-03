#!/usr/bin/env python3
"""Noise-gap study for results/theory/gauge.tex.

Writes per-seed records and a summary. The squared-loss half is the proved
model. The Bradley–Terry half is a numerical check and is not a proof.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
sys.path.insert(0, str(REPO))

from nsd.gauge_theory import records_to_arrays, run_bt_direction, run_noise_gap
NPZ_PATH = ROOT / "gauge_noise_records.npz"
SUMMARY_PATH = ROOT / "gauge_noise_summary.json"

ALPHAS = (0.05, 0.15, 0.5, 1.0)


def _group(records, eps: float):
    return [row for row in records if row.eps == eps]


def main() -> None:
    squared = run_noise_gap(
        eps_grid=(0.0, 0.05, 0.1, 0.2, 0.4),
        sigma=0.25,
        lam=0.0,
        alpha=0.15,
        n_pairs=128,
        n_seeds=40,
        seed_base=20261003,
    )
    arrays = records_to_arrays(squared)
    bt_small = run_bt_direction(
        eps_grid=(0.0, 0.2),
        sigma=0.25,
        prior_precision=1e-3,
        n_pairs=80,
        n_seeds=40,
        seed_base=81000,
    )
    bt_unit = run_bt_direction(
        eps_grid=(0.0, 0.2),
        sigma=0.25,
        prior_precision=1.0,
        n_pairs=80,
        n_seeds=40,
        seed_base=91000,
    )
    arrays["bt_small_eps"] = np.array([row.eps for row in bt_small])
    arrays["bt_small_seed"] = np.array([row.seed for row in bt_small], dtype=np.int64)
    arrays["bt_small_identified"] = np.array([row.identified for row in bt_small])
    arrays["bt_small_weak"] = np.array([row.weak for row in bt_small])
    arrays["bt_unit_eps"] = np.array([row.eps for row in bt_unit])
    arrays["bt_unit_seed"] = np.array([row.seed for row in bt_unit], dtype=np.int64)
    arrays["bt_unit_identified"] = np.array([row.identified for row in bt_unit])
    arrays["bt_unit_weak"] = np.array([row.weak for row in bt_unit])
    np.savez_compressed(NPZ_PATH, **arrays)

    def bt_summary(rows):
        out = {}
        for eps in (0.0, 0.2):
            group = [row for row in rows if row.eps == eps]
            identified = np.array([row.identified for row in group])
            weak = np.array([row.weak for row in group])
            ratio = np.abs(weak / identified)
            out[f"{eps:.1f}"] = {
                "median_abs_identified": float(np.median(np.abs(identified))),
                "median_abs_weak": float(np.median(np.abs(weak))),
                "median_abs_ratio": float(np.median(ratio)),
                "fraction_weak_positive": float(np.mean(weak > 0.0)),
            }
        return out

    squared_summary = {}
    for eps in (0.0, 0.05, 0.1, 0.2, 0.4):
        group = _group(squared, eps)
        weak = np.array([row.b_weak for row in group])
        unit = np.array([row.b_unit for row in group])
        cell = {
            "mean_b_weak_sq": float(np.mean(weak**2)),
            "mean_b_unit_sq": float(np.mean(unit**2)),
            "median_abs_b_weak": float(np.median(np.abs(weak))),
            "median_abs_b_unit": float(np.median(np.abs(unit))),
            "oracle_max_regret": float(max(row.regret_oracle for row in group)),
            "collapse_rate_by_alpha": {},
        }
        if eps > 0.0:
            cell["second_moment_ratio"] = cell["mean_b_weak_sq"] / cell["mean_b_unit_sq"]
        for alpha in ALPHAS:
            cell["collapse_rate_by_alpha"][f"{alpha:.2f}"] = {
                "gauge": float(np.mean(weak > alpha)),
                "neutral": float(np.mean(unit > alpha)),
            }
        squared_summary[f"{eps:.2f}"] = cell

    summary = {
        "squared_loss": {
            "sigma": 0.25,
            "lam": 0.0,
            "n_pairs": 128,
            "n_seeds": 40,
            "seed_base": 20261003,
            "identified_coefficient_clamped": 1.0,
            "by_eps": squared_summary,
        },
        "bt_mle_numerical": {
            "sigma": 0.25,
            "n_pairs": 80,
            "n_seeds": 40,
            "prior_1e-3": bt_summary(bt_small),
            "prior_1": bt_summary(bt_unit),
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
