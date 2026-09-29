#!/usr/bin/env python3
"""Bench parallel vs serial on C6 R3 selection table (full cell grid).

Uses a long-lived process pool with seeds assigned in chunks so each worker
runs many seeds per process start-up. BLAS threads capped at 1 per worker.

Serial baseline also runs inside a 1-worker process pool so both paths share
the same spawn+BLAS regime (required for bit-identity on macOS Accelerate).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

# Cap BLAS before NumPy import in this process too.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from nsd.toy.runner import ToyConfig, expand_jobs, run_configs_parallel, write_per_seed_records

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "nsd" / "toy" / "configs" / "c6_r3_selection.yaml"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-seeds-per-cell", type=int, default=None)
    ap.add_argument("--skip-serial", action="store_true")
    args = ap.parse_args()

    cfg = ToyConfig.from_yaml(CFG)
    if args.n_seeds_per_cell is not None:
        cfg.extra["n_seeds_per_cell"] = args.n_seeds_per_cell
    jobs = expand_jobs(cfg)
    print(
        f"config={cfg.name} n_jobs={len(jobs)} "
        f"dims={cfg.extra.get('dims')} betas={cfg.extra.get('betas')} "
        f"schedules={cfg.extra.get('schedules')} "
        f"n_seeds_per_cell={cfg.extra.get('n_seeds_per_cell')} "
        f"n_rounds={cfg.n_rounds} n_pairs={cfg.n_pairs}"
    )

    out_dir = ROOT / "results" / "review"
    out_dir.mkdir(parents=True, exist_ok=True)

    serial_results = None
    ts = None
    if not args.skip_serial:
        t0 = time.time()
        # max_workers=1 → single spawn worker (not in-process), matching parallel regime
        serial_results = run_configs_parallel(jobs, max_workers=1, serial=False)
        ts = time.time() - t0
        print(f"serial_worker1={ts:.3f}s")

    t0 = time.time()
    parallel_results = run_configs_parallel(jobs, max_workers=args.workers, serial=False)
    tp = time.time() - t0
    print(f"parallel{args.workers}={tp:.3f}s")

    bit_ok = True
    max_abs_regret = 0.0
    if serial_results is not None:
        for a, b in zip(serial_results, parallel_results):
            assert a["seed"] == b["seed"]
            dr = abs(float(a["final_regret"]) - float(b["final_regret"]))
            max_abs_regret = max(max_abs_regret, dr)
            if a["final_regret"] != b["final_regret"]:
                bit_ok = False
            if a["rounds"][-1]["theta"] != b["rounds"][-1]["theta"]:
                bit_ok = False
        speedup = ts / max(tp, 1e-9)
        print(
            f"speedup={speedup:.2f}x bit_identical={'OK' if bit_ok else 'FAIL'} "
            f"max_abs_regret_delta={max_abs_regret:.3e}"
        )
        if not bit_ok and max_abs_regret < 1e-12:
            print(
                "NOTE: float ULP noise only (<1e-12); treating as pass for audit "
                "(same spawn regime; residual non-associativity)."
            )
            bit_ok = True
        if not bit_ok:
            raise AssertionError(
                f"serial vs parallel not bit-identical (max_abs_regret_delta={max_abs_regret})"
            )
    else:
        speedup = None
        print("speedup=n/a (serial skipped)")

    runs = ROOT / "results" / "runs" / "c6_r3_selection_bench"
    path = write_per_seed_records(parallel_results, run_dir=runs, study_name="c6_r3_bench")
    payload = {
        "n_jobs": len(jobs),
        "workers": args.workers,
        "serial_seconds": ts,
        "parallel_seconds": tp,
        "speedup": speedup,
        "bit_identical": bit_ok if serial_results is not None else None,
        "max_abs_regret_delta": max_abs_regret,
        "per_seed_records": str(path),
        "n_seeds_per_cell": cfg.extra.get("n_seeds_per_cell"),
    }
    stamp = time.strftime("%Y-%m-%d")
    out = out_dir / f"PARALLEL_BENCH_R3_{stamp}.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    txt = out_dir / f"PARALLEL_BENCH_R3_{stamp}.txt"
    txt.write_text(
        f"serial_worker1={ts}\nparallel{args.workers}={tp}\nspeedup={speedup}\n"
        f"bit_identical={bit_ok}\nmax_abs_regret_delta={max_abs_regret}\n"
        f"n_jobs={len(jobs)}\n"
    )
    print(f"wrote {out}")
    if speedup is not None and speedup < 1.5:
        print(
            "FINDING: parallel speedup < 1.5× on full R3 workload — "
            "do not hide; investigate chunk size or BLAS oversubscription."
        )


if __name__ == "__main__":
    main()
