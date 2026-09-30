#!/usr/bin/env python3
"""Run GAUGE_TEST1_PREREG.md section (e) on the twelve in-scope checkpoints.

Reads, per run, only prefbuf_190000.npz (train segments, labels, r_seg1, r_seg2),
archive_150000.npz and archive_190000.npz (sa_flat and episode indexing, plus the
step field that checks Δ = 40000), and reward_model_190000_{0,1,2}.pt.
Does not open train.csv, eval.csv, causal_window.csv, archive r_flat, or any
F1, F-STOC, or gauge Test 1 output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy
import torch

from nsd.memorization import (
    READING_REFUTES,
    READING_SUPPORTS,
    RunResult,
    analyze_checkpoint,
    preregistered_reading,
    render_report,
)

ROOT = Path(__file__).resolve().parents[1]
EXP_ROOT = ROOT / "BPref" / "exp"

# Quote, runs in scope: Phase 1 12348, 20011, 20012; oracle 12345, 20001, 20002;
# planted 30001 to 30003 at bias 0 and 1.
SCOPE = (
    ("Phase 1", 12348, None, "PEBBLE_nullspace_phase1_m0.2_init"),
    ("Phase 1", 20011, None, "PEBBLE_nullspace_phase1_m0.2_init"),
    ("Phase 1", 20012, None, "PEBBLE_nullspace_phase1_m0.2_init"),
    ("oracle", 12345, None, "PEBBLE_nullspace_oracle_m0.0_init"),
    ("oracle", 20001, None, "PEBBLE_nullspace_oracle_m0.0_init"),
    ("oracle", 20002, None, "PEBBLE_nullspace_oracle_m0.0_init"),
    ("planted", 30001, 0, "PEBBLE_nullspace_planted_m0.2_bias0_init"),
    ("planted", 30002, 0, "PEBBLE_nullspace_planted_m0.2_bias0_init"),
    ("planted", 30003, 0, "PEBBLE_nullspace_planted_m0.2_bias0_init"),
    ("planted", 30001, 1, "PEBBLE_nullspace_planted_m0.2_bias1_init"),
    ("planted", 30002, 1, "PEBBLE_nullspace_planted_m0.2_bias1_init"),
    ("planted", 30003, 1, "PEBBLE_nullspace_planted_m0.2_bias1_init"),
)


def discover() -> list[tuple[str, int, int | None, Path]]:
    by_name = {}
    for checkpoints in EXP_ROOT.rglob("checkpoints"):
        if checkpoints.is_dir():
            by_name[checkpoints.parent.name] = checkpoints
    located = []
    for role, seed, bias, token in SCOPE:
        suffix = f"seed{seed}"
        hits = [
            path
            for name, path in by_name.items()
            if name.startswith(token) and name.endswith(suffix)
        ]
        if len(hits) != 1:
            raise SystemExit(f"{token} seed {seed}: expected one run, found {len(hits)}")
        located.append((role, seed, bias, hits[0]))
    return located


def _num(value: float | None):
    if value is None:
        return None
    return float(value)


def result_dict(row: RunResult) -> dict:
    def set_dict(stats):
        return {
            "n": stats.n,
            "mhat_mean": _num(stats.mhat_mean),
            "mhat_lo": _num(stats.mhat_lo),
            "mhat_hi": _num(stats.mhat_hi),
            "uhat_mean": _num(stats.uhat_mean),
            "uhat_lo": _num(stats.uhat_lo),
            "uhat_hi": _num(stats.uhat_hi),
        }

    return {
        "role": row.role,
        "seed": row.seed,
        "bias": row.bias,
        "n_nontied": row.n_nontied,
        "n_ties": row.n_ties,
        "n_nonfinite": row.n_nonfinite,
        "n_unlabeled": row.n_unlabeled,
        "realized_accuracy": _num(row.realized_accuracy),
        "n_flipped": row.n_flipped,
        "n_reproduced": row.n_reproduced,
        "reproduction_fraction": _num(row.reproduction_fraction),
        "reproduced": set_dict(row.reproduced),
        "correct": set_dict(row.correct),
        "rejected": set_dict(row.rejected),
        "m_defined": row.m_defined,
        "u_defined": row.u_defined,
    }


def phase1_means(rows: list[RunResult]) -> dict[int, float | None]:
    out = {}
    for row in rows:
        if row.role == "Phase 1":
            out[row.seed] = row.reproduced.mhat_mean
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--md-out", type=Path)
    parser.add_argument("--replication", type=Path)
    args = parser.parse_args()

    rows = []
    for role, seed, bias, checkpoints in discover():
        rows.append(analyze_checkpoint(checkpoints, role=role, seed=seed, bias=bias))

    means = phase1_means(rows)
    reading = preregistered_reading(means[12348], means[20011], means[20012])
    if reading not in (READING_SUPPORTS, READING_REFUTES):
        raise SystemExit(reading)

    payload = {
        "reading": reading,
        "reproduced_mhat_mean": {str(seed): _num(means[seed]) for seed in (12348, 20011, 20012)},
        "versions": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "runs": [result_dict(row) for row in rows],
    }
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")
    if args.md_out is not None:
        if args.replication is None:
            raise SystemExit("refusing to write the report without a replication paragraph")
        text = render_report(
            reading=reading,
            mean_12348=means[12348],
            mean_20011=means[20011],
            mean_20012=means[20012],
            rows=rows,
            replication=args.replication.read_text(),
        )
        args.md_out.write_text(text)
    print(json.dumps({"reading": reading, "reproduced_mhat_mean": payload["reproduced_mhat_mean"]}))


if __name__ == "__main__":
    main()
