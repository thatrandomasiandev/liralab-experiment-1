#!/usr/bin/env python3
"""Run the committed probe's secondary path on one slice of the in-scope runs.

Usage: python3 results/phase1_secondary_run.py START END
Discovers the twelve Phase 1 / oracle / planted directories, sorts by name,
and runs probe.run_probe(..., tag=primary, secondary=True) on [START, END).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "results"))
import probe_nullspace_drift as probe  # noqa: E402
from phase1_fullnet_lowrank import assert_matches_dense_probe, install  # noqa: E402

PREFS = (
    "PEBBLE_nullspace_phase1_m0.2_init",
    "PEBBLE_nullspace_oracle_m0.0_init",
    "PEBBLE_nullspace_planted_m0.2_bias0_init",
    "PEBBLE_nullspace_planted_m0.2_bias1_init",
)


def discover() -> list[Path]:
    exp = ROOT / "BPref" / "exp"
    return sorted(
        [p for p in exp.rglob("*") if p.is_dir() and any(p.name.startswith(s) for s in PREFS)],
        key=lambda p: p.name,
    )


def main() -> None:
    start, end = int(sys.argv[1]), int(sys.argv[2])
    dirs = discover()
    if len(dirs) != 12:
        raise SystemExit(f"expected 12 in-scope runs, found {len(dirs)}")
    assert_matches_dense_probe()
    install()
    print("LOW_RANK_CHECK_OK", flush=True)
    for run in dirs[start:end]:
        t0 = time.perf_counter()
        probe.run_probe(
            run,
            delta=40_000,
            tau_scale=0.05,
            tag="primary",
            num_interact=20_000,
            secondary=True,
        )
        arm = run.name.split("PEBBLE_nullspace_")[1].split("_init")[0]
        seed = run.name.rsplit("seed", 1)[-1]
        print(f"SEC_DONE {arm} seed{seed} {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
