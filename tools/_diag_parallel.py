#!/usr/bin/env python3
"""Diagnose serial vs parallel bit-identity on a small R3 slice."""
from nsd.toy.runner import ToyConfig, expand_jobs, run_configs_parallel


def main() -> None:
    cfg = ToyConfig.from_yaml("nsd/toy/configs/c6_r3_selection.yaml")
    cfg.extra["n_seeds_per_cell"] = 2
    jobs = expand_jobs(cfg)
    print("n", len(jobs))
    s = run_configs_parallel(jobs, serial=True)
    p = run_configs_parallel(jobs, max_workers=4, serial=False)
    n_bad = 0
    for a, b in zip(s, p):
        if a["final_regret"] != b["final_regret"]:
            n_bad += 1
            if n_bad <= 3:
                print("mismatch", a["seed"], a["final_regret"], b["final_regret"])
                print("  th_s", a["rounds"][-1]["theta"][:4])
                print("  th_p", b["rounds"][-1]["theta"][:4])
    print("n_bad", n_bad, "of", len(jobs))


if __name__ == "__main__":
    main()
