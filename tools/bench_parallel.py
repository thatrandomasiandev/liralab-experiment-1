#!/usr/bin/env python3
"""Bench parallel vs serial seed jobs (C6-R3-like load)."""
import time

from nsd.toy.runner import run_configs_parallel


def main() -> None:
    # Heavier than micro smoke: enough work that spawn overhead is amortized.
    jobs = [{"seed": 20260928 + i, "d": 32, "n_pairs": 2000, "bt_beta": 0.5} for i in range(16)]
    t0 = time.time()
    run_configs_parallel(jobs, serial=True)
    ts = time.time() - t0
    t0 = time.time()
    run_configs_parallel(jobs, max_workers=8, serial=False)
    tp = time.time() - t0
    print(f"serial={ts:.3f}s parallel8={tp:.3f}s speedup={ts/max(tp,1e-9):.2f}x")
    print("config: 16 seeds, d=32, n_pairs=2000 (R3-like cell load proxy)")


if __name__ == "__main__":
    main()
