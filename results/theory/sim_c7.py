#!/usr/bin/env python3
"""C7 orchestration: ceiling + within-teacher specificity via nsd.toy.runner.

All math in nsd; this file only expands configs, aggregates, and writes tables.
Prereg: results/theory/C7_PLAN.md (committed before runs).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from nsd.stats import auroc, auroc_ci, bootstrap_ci  # noqa: E402
from nsd.toy.closed_loop import C7_ARMS, REGRET_FIRE  # noqa: E402
from nsd.toy.runner import ToyConfig, run_configs_parallel, write_per_seed_records  # noqa: E402

RNG_MASTER = 20260928
N_SEEDS = 40
N_BOOT = 2000
CELLS = [(8, 0.5), (8, 1.0), (32, 0.5), (32, 1.0)]
OUT = REPO / "results" / "theory"
RUNS = REPO / "results" / "runs"


def _beta_code(b: float) -> int:
    return 5 if abs(float(b) - 0.5) < 1e-9 else 10


def _arm_hash(a: str) -> int:
    return abs(sum(ord(c) for c in a)) % 997


def expand_ceiling_jobs(n_seeds: int = N_SEEDS) -> List[dict]:
    cfg = ToyConfig(
        name="c7_ceiling",
        seeds=list(range(n_seeds)),
        n_rounds=12,
        n_pairs=100,
        prior_precision=1.0,
        study="c7",
        extra={
            "c7_mode": "ceiling",
            "rng_master": RNG_MASTER,
            "n_seeds_per_cell": n_seeds,
            "cells": [list(c) for c in CELLS],
            "arms": list(C7_ARMS),
            "n_boot_ensemble": 5,
        },
    )
    from nsd.toy.runner import expand_jobs

    return expand_jobs(cfg)


def expand_specificity_jobs(*, delayed: bool, n_seeds: int = N_SEEDS) -> List[dict]:
    cfg = ToyConfig(
        name="c7_spec_delayed" if delayed else "c7_spec_immediate",
        seeds=list(range(n_seeds)),
        n_rounds=12,
        n_pairs=100,
        prior_precision=1.0,
        study="c7",
        extra={
            "c7_mode": "specificity",
            "rng_master": RNG_MASTER,
            "n_seeds_per_cell": n_seeds,
            "cells": [list(c) for c in CELLS],
            "delayed_harm": delayed,
            "L_harm": 0.5,
            "n_boot_ensemble": 5,
        },
    )
    from nsd.toy.runner import expand_jobs

    return expand_jobs(cfg)


def _mean_ci(x: np.ndarray, seed: int) -> Tuple[float, float, float]:
    return bootstrap_ci(x, n_boot=N_BOOT, seed=seed)


def _ratio_ci(num: np.ndarray, den_mean: float, seed: int) -> Tuple[float, float, float]:
    """Bootstrap CI for mean(num)/den_mean (den fixed as R0 point estimate)."""
    if den_mean <= 1e-18 or not np.isfinite(den_mean):
        return float("nan"), float("nan"), float("nan")
    point = float(np.mean(num)) / den_mean
    rng = np.random.default_rng(seed)
    boots = []
    n = len(num)
    for _ in range(N_BOOT):
        boots.append(float(np.mean(num[rng.integers(0, n, size=n)])) / den_mean)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return point, float(lo), float(hi)


def analyze_ceiling(results: List[dict]) -> dict:
    by: Dict[Tuple[Any, ...], List[dict]] = defaultdict(list)
    for r in results:
        key = (int(r["d"]), float(r["bt_beta"]) if np.isfinite(r["bt_beta"]) else float("inf"), r["arm"])
        # teacher_sharp stores bt_beta=inf; regroup under cell beta from seed formula is hard.
        # Instead tag cell via n_pairs / arm: for sharp, recover cell from d only + arm.
        by[key].append(r)

    # Recover cell beta for teacher_sharp: jobs keep original bt_beta in expand — check.
    # run_hd_c7 overwrites bt_beta to inf for teacher_sharp. Re-key using seed decode:
    by_cell_arm: Dict[Tuple[int, float, str], List[dict]] = defaultdict(list)
    for r in results:
        d = int(r["d"])
        arm = str(r["arm"])
        if r.get("cell_beta") is not None:
            beta = float(r["cell_beta"])
        else:
            seed = int(r["seed"])
            # seed = RNG + 100000*h(arm) + 1000*d + 100*beta_code + i
            rem = seed - RNG_MASTER - 100000 * _arm_hash(arm) - 1000 * d
            beta_c = rem // 100
            beta = 0.5 if beta_c == 5 else 1.0
        by_cell_arm[(d, beta, arm)].append(r)

    table = []
    r0: Dict[Tuple[int, float], float] = {}
    for d, beta in CELLS:
        base = by_cell_arm[(d, beta, "windowed")]
        regs = np.array([float(x["final_regret"]) for x in base], dtype=float)
        m, lo, hi = _mean_ci(regs, seed=d * 100 + int(10 * beta))
        r0[(d, beta)] = m
        table.append(
            {
                "d": d,
                "beta": beta,
                "arm": "windowed",
                "n": len(regs),
                "mean_regret": m,
                "ci_lo": lo,
                "ci_hi": hi,
                "cut_ratio": 1.0,
                "cut_lo": 1.0,
                "cut_hi": 1.0,
                "pass_cut50": False,
                "drift_rate": float(np.mean([1.0 if x["drifted"] else 0.0 for x in base])),
            }
        )

    price: Dict[str, Any] = {}
    for d, beta in CELLS:
        R0 = r0[(d, beta)]
        best_k = None
        curve = []
        for arm in C7_ARMS:
            if arm == "windowed":
                continue
            rows = by_cell_arm[(d, beta, arm)]
            regs = np.array([float(x["final_regret"]) for x in rows], dtype=float)
            m, lo, hi = _mean_ci(regs, seed=d * 1000 + _arm_hash(arm) + int(10 * beta))
            ratio, rlo, rhi = _ratio_ci(regs, R0, seed=7 + d + _arm_hash(arm))
            pass_cut = bool(m <= 0.5 * R0 and rhi < 1.0) if np.isfinite(R0) else False
            # Prereg: cut ≥50% means mean ≤ 0.5 R0 AND bootstrap CI of ratio excludes 1
            pass_cut = bool(np.isfinite(ratio) and ratio <= 0.5 and rhi < 1.0)
            entry = {
                "d": d,
                "beta": beta,
                "arm": arm,
                "n": len(regs),
                "mean_regret": m,
                "ci_lo": lo,
                "ci_hi": hi,
                "cut_ratio": ratio,
                "cut_lo": rlo,
                "cut_hi": rhi,
                "pass_cut50": pass_cut,
                "drift_rate": float(np.mean([1.0 if x["drifted"] else 0.0 for x in rows])),
            }
            table.append(entry)
            if arm.startswith("budget_x"):
                k = int(arm.split("x")[1])
                curve.append({"K": k, "cut_ratio": ratio, "pass": pass_cut})
                if pass_cut and best_k is None:
                    best_k = k
        price[f"d{d}_b{beta}"] = {
            "R0": R0,
            "price_K": best_k if best_k is not None else ">30",
            "curve": curve,
        }

    # Reading rule per cell
    readings = {}
    for d, beta in CELLS:
        cell_rows = {e["arm"]: e for e in table if e["d"] == d and e["beta"] == beta}
        def ok(a):
            return cell_rows.get(a, {}).get("pass_cut50", False)

        if ok("oracle_zero_nuisance"):
            verdict = "nuisance_cause_fix_possible"
        elif ok("oracle_true_direction") or any(
            ok(f"budget_x{k}") for k in (2, 4, 10, 30)
        ):
            verdict = "generic_soft_teacher_estimation"
        elif ok("teacher_sharp"):
            verdict = "soft_teacher_bottleneck"
        elif any(ok(f"pessimism_z{z}") for z in (1, 2, 3)):
            verdict = "pessimism_works"
        else:
            verdict = "no_ceiling_arm_halves"
        readings[f"d{d}_b{beta}"] = verdict

    return {"table": table, "price": price, "readings": readings, "r0": {f"d{d}_b{b}": v for (d, b), v in r0.items()}}


def _cell_scores(results: List[dict], d: int, beta: float) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Within-teacher pos/neg by true regret; score = strict-before κ_abs."""
    rows = [r for r in results if int(r["d"]) == d and abs(float(r.get("cell_beta", r["bt_beta"])) - beta) < 1e-9]
    # bt_beta is soft cell beta for windowed; delayed uses same.
    # Prefer decoding from seed if needed
    if not rows:
        rows = []
        for r in results:
            if int(r["d"]) != d:
                continue
            seed = int(r["seed"])
            delayed = bool(r.get("delayed_harm", False))
            offset = 300000 if delayed else 200000
            rem = seed - RNG_MASTER - offset - 1000 * d
            beta_c = rem // 100
            b = 0.5 if beta_c == 5 else 1.0
            if abs(b - beta) < 1e-9:
                rows.append(r)

    pos, neg = [], []
    n_excl = 0
    for r in rows:
        drifted = bool(r["drifted"])
        score = r.get("max_kappa_abs_strict_before", float("nan"))
        if score is None or not np.isfinite(score):
            n_excl += 1
            continue
        (pos if drifted else neg).append(float(score))
    meta = {
        "n_pos": len(pos),
        "n_neg": len(neg),
        "n_excluded": n_excl,
        "n_total": len(rows),
        "underpowered": len(pos) < 5 or len(neg) < 5,
    }
    return np.asarray(pos, dtype=float), np.asarray(neg, dtype=float), meta


def analyze_specificity(results: List[dict], *, label: str) -> dict:
    cells_out = []
    cell_aurocs = []
    for d, beta in CELLS:
        pos, neg, meta = _cell_scores(results, d, beta)
        if meta["underpowered"] or len(pos) == 0 or len(neg) == 0:
            a, lo, hi = float("nan"), float("nan"), float("nan")
            pass_cell = False
        else:
            a, lo, hi = auroc_ci(pos, neg, n_boot=N_BOOT, seed=d * 17 + int(100 * beta))
            pass_cell = bool(a >= 0.8 and lo > 0.5)
        cells_out.append(
            {
                "d": d,
                "beta": beta,
                "auroc": a,
                "ci_lo": lo,
                "ci_hi": hi,
                "pass": pass_cell,
                **meta,
            }
        )
        if not meta["underpowered"] and np.isfinite(a):
            cell_aurocs.append(a)

    # Pooled = average of within-cell AUROCs; bootstrap stratified by cell
    usable = [c for c in cells_out if not c["underpowered"]]
    if len(usable) == 0:
        pooled = {"auroc": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "pass": False}
    else:
        point = float(np.mean([c["auroc"] for c in usable]))
        rng = np.random.default_rng(42)
        boots = []
        for _ in range(N_BOOT):
            vals = []
            for c in usable:
                pos, neg, _m = _cell_scores(results, c["d"], c["beta"])
                if len(pos) < 2 or len(neg) < 2:
                    continue
                p = pos[rng.integers(0, len(pos), size=len(pos))]
                n = neg[rng.integers(0, len(neg), size=len(neg))]
                vals.append(auroc(p, n))
            if vals:
                boots.append(float(np.mean(vals)))
        lo, hi = (float(np.quantile(boots, [0.025, 0.975])) if boots else (float("nan"), float("nan")))
        pooled = {
            "auroc": point,
            "ci_lo": lo,
            "ci_hi": hi,
            "pass": bool(point >= 0.8 and lo > 0.5),
            "n_cells_used": len(usable),
        }

    n_pass_cells = sum(1 for c in cells_out if c["pass"])
    overall_pass = bool(n_pass_cells >= 2 and pooled.get("pass", False))
    return {
        "label": label,
        "cells": cells_out,
        "pooled": pooled,
        "n_pass_cells": n_pass_cells,
        "overall_pass": overall_pass,
    }


def run_all(*, n_seeds: int = N_SEEDS, max_workers: int | None = None, serial: bool = False) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)

    print(f"[C7] expanding ceiling jobs (n_seeds={n_seeds})…", flush=True)
    ceil_jobs = expand_ceiling_jobs(n_seeds)
    # Attach cell_beta for analysis (teacher_sharp overwrites bt_beta)
    for j in ceil_jobs:
        j["cell_beta"] = float(j["bt_beta"])
    print(f"[C7] ceiling jobs={len(ceil_jobs)}", flush=True)
    ceil_res = run_configs_parallel(ceil_jobs, max_workers=max_workers, serial=serial)
    for r, j in zip(ceil_res, ceil_jobs):
        r["cell_beta"] = j["cell_beta"]
        r["cell_d"] = j["d"]
    ceil_path = write_per_seed_records(ceil_res, run_dir=RUNS / "c7_ceiling", study_name="c7_ceiling")
    print(f"[C7] ceiling records → {ceil_path}", flush=True)
    ceil_an = analyze_ceiling(ceil_res)

    print("[C7] specificity immediate…", flush=True)
    spec_jobs = expand_specificity_jobs(delayed=False, n_seeds=n_seeds)
    for j in spec_jobs:
        j["cell_beta"] = float(j["bt_beta"])
    spec_res = run_configs_parallel(spec_jobs, max_workers=max_workers, serial=serial)
    for r, j in zip(spec_res, spec_jobs):
        r["cell_beta"] = j["cell_beta"]
    spec_path = write_per_seed_records(
        spec_res, run_dir=RUNS / "c7_spec_immediate", study_name="c7_spec_immediate"
    )
    spec_an = analyze_specificity(spec_res, label="immediate")

    print("[C7] specificity delayed-harm…", flush=True)
    del_jobs = expand_specificity_jobs(delayed=True, n_seeds=n_seeds)
    for j in del_jobs:
        j["cell_beta"] = float(j["bt_beta"])
    del_res = run_configs_parallel(del_jobs, max_workers=max_workers, serial=serial)
    for r, j in zip(del_res, del_jobs):
        r["cell_beta"] = j["cell_beta"]
    del_path = write_per_seed_records(
        del_res, run_dir=RUNS / "c7_spec_delayed", study_name="c7_spec_delayed"
    )
    del_an = analyze_specificity(del_res, label="delayed_harm")

    summary = {
        "prereg": "results/theory/C7_PLAN.md",
        "n_seeds": n_seeds,
        "regret_fire": REGRET_FIRE,
        "ceiling": ceil_an,
        "specificity_immediate": spec_an,
        "specificity_delayed": del_an,
        "records": {
            "ceiling": str(ceil_path),
            "spec_immediate": str(spec_path),
            "spec_delayed": str(del_path),
        },
    }
    out_path = OUT / "sim_c7_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[C7] summary → {out_path}", flush=True)
    return summary


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=N_SEEDS)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--serial", action="store_true")
    p.add_argument("--smoke", action="store_true", help="2 seeds, skip budget_x30")
    args = p.parse_args()
    if args.smoke:
        # Tiny path: monkey-patch arms
        import nsd.toy.closed_loop as cl

        cl.C7_ARMS = (
            "windowed",
            "oracle_zero_nuisance",
            "oracle_true_direction",
            "budget_x2",
            "teacher_sharp",
            "pessimism_z1",
        )
        # Also patch runner's import snapshot — expand uses C7_ARMS at call time
        run_all(n_seeds=2, max_workers=args.workers, serial=args.serial)
    else:
        run_all(n_seeds=args.n_seeds, max_workers=args.workers, serial=args.serial)
