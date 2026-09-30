#!/usr/bin/env python3
"""Phase 1 sanity gate.

Applies the collapse rule in
results/NULLSPACE_PHASE1_PREREG_AMENDMENT_2026-09-28.md §2, via
results/probe_nullspace_drift.py. Synthetic series are scored before any
Phase 1 train.csv true-return column is read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "results"))
import probe_nullspace_drift as probe  # noqa: E402

PHASE1 = (
    ROOT
    / "BPref/exp/walker_walk/H1024_L2_lr0.0005/teacher_b-1_g1_m0.2_s0_e0"
    / "label_smooth_0.0/schedule_0"
)
SEEDS = (12348, 20011, 20012)
OUT = ROOT / "results" / "phase1" / "gate.json"


def _collapse(returns: np.ndarray, step0: int = 1000, dstep: int = 1000):
    steps = step0 + np.arange(len(returns)) * dstep
    df = pd.DataFrame(
        {"step": steps.astype(float), "true_return": np.asarray(returns, dtype=float)}
    )
    ep = probe.add_roll20_true(df)
    return probe.collapse_step_from_train(ep)


def synthetic() -> dict:
    """One series that must fire and one that must not, before real logs."""
    steps = 1000 + np.arange(260) * 1000
    must_not = _collapse(np.full(260, 400.0))
    must_fire = _collapse(np.where(steps >= 151_000, 0.0, 400.0))
    # The ≥150000 clause: a drop that ends before the window must not fire.
    early = _collapse(np.where((steps >= 100_000) & (steps <= 140_000), 0.0, 400.0))
    if must_not is not None:
        raise RuntimeError(f"synthetic must-not fired at {must_not}")
    if must_fire is None or must_fire < probe.COLLAPSE_AFTER:
        raise RuntimeError(f"synthetic must-fire failed: {must_fire}")
    if early is not None:
        raise RuntimeError(f"synthetic early drop fired at {early}")
    return {
        "must_not_collapse_step": None,
        "must_fire_collapse_step": must_fire,
        "early_drop_before_150k_collapse_step": None,
        "rule": (
            "probe.collapse_step_from_train after add_roll20_true; "
            "first step >= 150000 with roll-20 true return < 100"
        ),
    }


def _run_dir(seed: int) -> Path:
    return (
        PHASE1
        / "PEBBLE_nullspace_phase1_m0.2_init1000_unsup9000_inter20000_"
        f"maxfeed1000_seg50_acttanh_Rlr0.0003_Rbatch100_Rupdate50_en3_"
        f"sample0_large_batch10_seed{seed}"
    )


def real_seed(seed: int) -> dict:
    run = _run_dir(seed)
    eps = probe.add_roll20_true(probe.load_train_episode_returns(run))
    c_train = probe.collapse_step_from_train(eps)
    c_cw = probe.collapse_from_causal_window(run)
    late = eps[eps["step"] >= probe.COLLAPSE_AFTER]
    crossing = None
    if c_train is not None:
        row = eps[eps["step"] == c_train].iloc[0]
        prev = eps[eps["step"] < c_train].iloc[-1]
        crossing = {
            "roll20_at_collapse": float(row["roll20_true"]),
            "prev_step": int(prev["step"]),
            "roll20_prev": float(prev["roll20_true"]),
        }
    return {
        "seed": seed,
        "train_csv_collapse_step": None if c_train is None else int(c_train),
        "causal_window_collapse_step": None if c_cw is None else int(c_cw),
        "n_train_episodes": int(len(eps)),
        "roll20_min_at_or_after_150000": (
            None if late.empty else float(late["roll20_true"].min())
        ),
        "n_roll20_below_100_at_or_after_150000": int((late["roll20_true"] < 100).sum()),
        "crossing": crossing,
    }


def main() -> None:
    syn = synthetic()
    seeds = [real_seed(s) for s in SEEDS]
    by = {row["seed"]: row for row in seeds}
    # Amendment sanity expectation: 12348 collapses; 20011 and 20012 do not.
    passes = (
        by[12348]["train_csv_collapse_step"] is not None
        and by[20011]["train_csv_collapse_step"] is None
        and by[20012]["train_csv_collapse_step"] is None
    )
    payload = {
        "rule_source": "results/NULLSPACE_PHASE1_PREREG_AMENDMENT_2026-09-28.md §2",
        "rule_verbatim": (
            "Collapse = first env step ≥ 150000 where the rolling mean over the "
            "last 20 training episodes of true episode return < 100."
        ),
        "synthetic_before_real_logs": syn,
        "seeds": seeds,
        "gate": "PASS" if passes else "FAIL",
        "verdict_implication": (
            "PASS"
            if passes
            else "Phase 1 VOID: the sanity gate failed. A non-collapsing 12348 "
            "under deterministic mode is VOID, not a primary FAIL."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"gate": payload["gate"], "seeds": seeds}, indent=2))


if __name__ == "__main__":
    main()
