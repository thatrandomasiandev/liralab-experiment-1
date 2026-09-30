#!/usr/bin/env python3
"""C9 concentration sweep + re-derivation. Prereg: C9_PLAN.md. Math in nsd."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from nsd.stats import auroc, auroc_ci, bootstrap_ci  # noqa: E402
from nsd.toy.closed_loop import C7_ARMS  # noqa: E402
from nsd.toy.env import FIRE_FRACTION, hd_actions, r_max, simplex_regret_bound  # noqa: E402
from nsd.toy.runner import run_configs_parallel, write_per_seed_records  # noqa: E402

RNG = 20260928
N = 40
N_BOOT = 2000
CELLS = [(8, 0.5), (8, 1.0), (32, 0.5), (32, 1.0)]
OUT = REPO / "results" / "theory"
RUNS = REPO / "results" / "runs"
DYNS = (
    [{"name": f"temp{t}", "dynamics": "unit_temp", "temp": t, "entropy_frac": 0.5} for t in (0.2, 0.1, 0.05, 0.02)]
    + [{"name": f"ent{f}", "dynamics": "entropy_target", "temp": 0.2, "entropy_frac": f} for f in (0.8, 0.5, 0.3, 0.1)]
    + [{"name": "legacy", "dynamics": "legacy_norm", "temp": 0.2, "entropy_frac": 0.5}]
)


def bcode(b: float) -> int:
    return 5 if abs(b - 0.5) < 1e-9 else 10


def doff(name: str) -> int:
    return (abs(sum(ord(c) for c in name)) % 997) * 100


def mean_ci(x, seed):
    return bootstrap_ci(np.asarray(x, float), n_boot=N_BOOT, seed=seed)


def ratio_ci(arm, win_mean, seed):
    arm = np.asarray(arm, float)
    if not np.isfinite(win_mean) or win_mean <= 1e-12:
        return float("nan"), float("nan"), float("nan")
    point = float(np.mean(arm)) / win_mean
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(arm[rng.integers(0, len(arm), size=len(arm))])) / win_mean for _ in range(N_BOOT)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return point, float(lo), float(hi)


def cut_ok(ratio, hi) -> bool:
    return bool(np.isfinite(ratio) and ratio <= 0.5 and hi < 1.0)


def save(name, jobs, workers):
    print(f"[C9] {name}: {len(jobs)} jobs", flush=True)
    res = run_configs_parallel(jobs, max_workers=workers)
    for r, j in zip(res, jobs):
        for k in ("cell_beta", "dyn_name", "arm", "T", "block"):
            if k in j:
                r[k] = j[k]
    path = write_per_seed_records(res, run_dir=RUNS / name, study_name=name)
    print(f"[C9] wrote {path}", flush=True)
    return res


def job_hd(block_off, dyn, d, beta, i, *, schedule, T, arm, policy_mode="mle", lam=0.0, study="hd"):
    return {
        "study": study,
        "seed": RNG + block_off + doff(dyn["name"]) + 10000 * T + 1000 * d + 100 * bcode(beta) + i,
        "d": d,
        "bt_beta": beta,
        "schedule": schedule,
        "n_rounds": T,
        "n_pairs": 100 if study == "hd" else None,
        "n_pairs_base": 100,
        "q": 0.3,
        "record_kappa": False,
        "policy_mode": policy_mode,
        "lam": lam,
        "dynamics": dyn["dynamics"],
        "temp": dyn["temp"],
        "entropy_frac": dyn["entropy_frac"],
        "init_mode": "quirk",
        "cell_beta": beta,
        "dyn_name": dyn["name"],
        "arm": arm,
        "T": T,
        "block": "x",
    }


def jobs_windowed_fixed():
    jobs = []
    for dyn in DYNS:
        for d, beta in CELLS:
            for sched in ("windowed", "fixed_cross"):
                for i in range(N):
                    j = job_hd(500000, dyn, d, beta, i, schedule=sched, T=12, arm=sched)
                    j["n_pairs"] = 100
                    jobs.append(j)
    return jobs


def jobs_q8():
    jobs = []
    for dyn in DYNS:
        for T in (12, 48):
            for d, beta in CELLS:
                for sched in ("windowed", "fixed_cross", "oldest_cross", "contrast_cross"):
                    for i in range(N):
                        j = job_hd(600000, dyn, d, beta, i, schedule=sched, T=T, arm=sched)
                        j["n_pairs"] = 100
                        jobs.append(j)
    return jobs


def jobs_q9():
    jobs = []
    modes = [("mle", 0.0, "mle")] + [
        (m, lam, f"{m}{lam}") for m in ("checked", "ensemble_lcb") for lam in (0.5, 1.0, 2.0)
    ]
    for dyn in DYNS:
        for d, beta in CELLS:
            for mode, lam, arm in modes:
                for i in range(N):
                    j = job_hd(700000, dyn, d, beta, i, schedule="windowed", T=12, arm=arm, policy_mode=mode, lam=lam)
                    j["n_pairs"] = 100
                    jobs.append(j)
            for z in ("pessimism_z1", "pessimism_z2", "pessimism_z3"):
                for i in range(N):
                    j = job_hd(700000, dyn, d, beta, i, schedule="windowed", T=12, arm=z, study="c7")
                    j["arm"] = z
                    jobs.append(j)
    return jobs


def jobs_ceiling():
    jobs = []
    for dyn in DYNS:
        for d, beta in CELLS:
            for arm in C7_ARMS:
                for i in range(N):
                    j = job_hd(800000, dyn, d, beta, i, schedule="windowed", T=12, arm=arm, study="c7")
                    j["arm"] = arm
                    j["record_kappa"] = False
                    jobs.append(j)
    return jobs


# Sweep primary greedy drift_frac ≥ 0.5 in one cell only (ent0.3, d=32, β=0.5, point 0.50).
# One cell cannot meet the ≥2-cell Q2 rule, and that cell's CI includes values below 0.5.
# Also run the plan's most-concentrated fallback (unit_temp=0.02, entropy f=0.1).
Q2_DYNS = tuple(d for d in DYNS if d["name"] in ("ent0.3", "temp0.02", "ent0.1"))


def jobs_q2():
    jobs = []
    for dyn in Q2_DYNS:
        for d, beta in CELLS:
            for i in range(N):
                j = job_hd(
                    900000,
                    dyn,
                    d,
                    beta,
                    i,
                    schedule="windowed",
                    T=12,
                    arm="windowed",
                    study="c7",
                )
                j["record_kappa"] = True
                j["init_mode"] = "clean_lean"
                j["block"] = "q2"
                # Plan formula has no 10000*T term (T is fixed at 12).
                j["seed"] = RNG + 900000 + doff(dyn["name"]) + 1000 * d + 100 * bcode(beta) + i
                jobs.append(j)
    return jobs


def init_gate_ok() -> dict:
    """Round-0 r̃ < 0.5 on the exact Q2 seeds. Abort the caller if any cell is under 90%."""
    from nsd.toy.closed_loop import dyn_policy, init_theta
    from nsd.toy.env import hd_regret

    report = {}
    failed = []
    for dyn in Q2_DYNS:
        for d, beta in CELLS:
            means = hd_actions(d, n_nuisance=4)
            theta_star = np.zeros(d)
            theta_star[0] = 1.0
            below = 0
            for i in range(N):
                seed = RNG + 900000 + doff(dyn["name"]) + 1000 * d + 100 * bcode(beta) + i
                rng = np.random.default_rng(seed)
                theta = init_theta(rng, d, "clean_lean")
                probs, et = dyn_policy(
                    theta,
                    means,
                    dynamics=dyn["dynamics"],
                    temp=dyn["temp"],
                    entropy_frac=dyn["entropy_frac"],
                )
                reg = hd_regret(probs, means, theta_star, temp=et)
                rmax = r_max(means, theta_star, temp=et)
                if rmax > 0 and reg / rmax < FIRE_FRACTION:
                    below += 1
            frac = below / N
            key = f"{dyn['name']}_d{d}_b{beta}"
            report[key] = frac
            if frac < 0.9:
                failed.append(key)
    if failed:
        raise SystemExit(f"C9 Q2 init gate failed: {failed} {report}")
    return report


def analyze_q2(rows):
    cells = []
    for dyn in Q2_DYNS:
        for d, beta in CELLS:
            cell = [
                r
                for r in rows
                if r.get("dyn_name") == dyn["name"]
                and int(r["d"]) == d
                and abs(float(r["cell_beta"]) - beta) < 1e-9
            ]
            pos, neg, n_excl = [], [], 0
            for r in cell:
                score = r.get("max_kappa_abs_strict_before")
                if score is None or not np.isfinite(float(score)):
                    n_excl += 1
                    continue
                (pos if r.get("drifted_greedy") else neg).append(float(score))
            under = len(pos) < 5 or len(neg) < 5
            if under or not pos or not neg:
                a, lo, hi = float("nan"), float("nan"), float("nan")
                ok = False
            else:
                a, lo, hi = auroc_ci(pos, neg, n_boot=N_BOOT, seed=d * 17 + bcode(beta) + doff(dyn["name"]))
                ok = bool(a >= 0.8 and lo > 0.5)
            cells.append(
                {
                    "dyn": dyn["name"],
                    "d": d,
                    "beta": beta,
                    "auroc": a,
                    "ci": [lo, hi],
                    "pass": ok,
                    "n_pos": len(pos),
                    "n_neg": len(neg),
                    "n_excluded": n_excl,
                    "underpowered": under,
                    "drift_rate": float(np.mean([r["drifted_greedy"] for r in cell])) if cell else float("nan"),
                }
            )
    by_dyn = {}
    for dyn in Q2_DYNS:
        sub = [c for c in cells if c["dyn"] == dyn["name"]]
        usable = [c for c in sub if not c["underpowered"] and np.isfinite(c["auroc"])]
        n_pass = sum(1 for c in sub if c["pass"])
        if not usable:
            pooled = {"auroc": float("nan"), "ci": [float("nan"), float("nan")], "pass": False}
        else:
            point = float(np.mean([c["auroc"] for c in usable]))
            rng = np.random.default_rng(42 + doff(dyn["name"]))
            boots = []
            for _ in range(N_BOOT):
                vals = []
                for c in usable:
                    cell = [
                        r
                        for r in rows
                        if r.get("dyn_name") == dyn["name"]
                        and int(r["d"]) == c["d"]
                        and abs(float(r["cell_beta"]) - c["beta"]) < 1e-9
                    ]
                    pos, neg = [], []
                    for r in cell:
                        score = r.get("max_kappa_abs_strict_before")
                        if score is None or not np.isfinite(float(score)):
                            continue
                        (pos if r.get("drifted_greedy") else neg).append(float(score))
                    if len(pos) < 2 or len(neg) < 2:
                        continue
                    pos_a = np.asarray(pos)
                    neg_a = np.asarray(neg)
                    vals.append(
                        float(
                            auroc(
                                pos_a[rng.integers(0, len(pos_a), size=len(pos_a))],
                                neg_a[rng.integers(0, len(neg_a), size=len(neg_a))],
                            )
                        )
                    )
                if vals:
                    boots.append(float(np.mean(vals)))
            if boots:
                lo_q, hi_q = np.quantile(boots, [0.025, 0.975])
                lo, hi = float(lo_q), float(hi_q)
            else:
                lo, hi = float("nan"), float("nan")
            pooled = {
                "auroc": point,
                "ci": [lo, hi],
                "pass": bool(np.isfinite(point) and point >= 0.8 and lo > 0.5),
                "n_cells": len(usable),
            }
        by_dyn[dyn["name"]] = {
            "cells": sub,
            "pooled": pooled,
            "n_pass_cells": n_pass,
            "overall_pass": bool(n_pass >= 2 and pooled.get("pass", False)),
        }
    return by_dyn


def jobs_mlp():
    jobs = []
    for frac in (0.8, 0.5, 0.3, 0.1):
        for i in range(N):
            jobs.append(
                {
                    "study": "mlp",
                    "seed": RNG + 850000 + int(1000 * frac) + i,
                    "entropy_frac": frac,
                    "eps": 0.2,
                    "n_rounds": 15,
                    "n_pairs": 24,
                    "use_mlp": True,
                    "dyn_name": f"ent{frac}",
                    "block": "mlp",
                }
            )
    return jobs


def analyze_sweep(rows):
    out = {}
    for dyn in DYNS:
        name = dyn["name"]
        cells = {}
        for d, beta in CELLS:
            sub = [r for r in rows if r.get("dyn_name") == name and int(r["d"]) == d and abs(float(r["cell_beta"]) - beta) < 1e-9]
            win = [r for r in sub if r.get("arm") == "windowed" or r.get("schedule") == "windowed"]
            fx = [r for r in sub if r.get("arm") == "fixed_cross"]
            # windowed-only files won't have schedule duplicated; arm is set
            win = [r for r in sub if r.get("arm") == "windowed"]
            g = np.mean([r["drifted_greedy"] for r in win]) if win else float("nan")
            rg = np.mean([r["drifted_regret"] for r in win]) if win else float("nan")
            wmean = float(np.mean([r["final_regret"] for r in win])) if win else float("nan")
            fmean = float(np.mean([r["final_regret"] for r in fx])) if fx else float("nan")
            ratio = fmean / wmean if wmean and wmean > 1e-12 else float("nan")
            cells[f"d{d}_b{beta}"] = {
                "greedy_drift": float(g),
                "regret_drift": float(rg),
                "windowed_regret": wmean,
                "fixed_regret": fmean,
                "cut_ratio": ratio,
                "eligible": bool(g >= 0.5 and np.isfinite(ratio) and ratio <= 0.5),
            }
        out[name] = cells
    return out


def analyze_q8(rows):
    summary = {}
    any_pass = False
    for dyn in DYNS:
        for T in (12, 48):
            key = f"{dyn['name']}_T{T}"
            n_pass = 0
            cells = {}
            for d, beta in CELLS:
                sub = [
                    r
                    for r in rows
                    if r.get("dyn_name") == dyn["name"]
                    and int(r.get("T", 0)) == T
                    and int(r["d"]) == d
                    and abs(float(r["cell_beta"]) - beta) < 1e-9
                ]
                by = defaultdict(list)
                for r in sub:
                    by[r["arm"]].append(r["final_regret"])
                if "windowed" not in by:
                    continue
                wm = float(np.mean(by["windowed"]))
                arms = {}
                passed = []
                for arm in ("fixed_cross", "oldest_cross", "contrast_cross"):
                    ratio, lo, hi = ratio_ci(by[arm], wm, seed=T + d + doff(arm + dyn["name"]))
                    ok = cut_ok(ratio, hi)
                    arms[arm] = {"cut": ratio, "ci": [lo, hi], "pass": ok}
                    if ok:
                        passed.append(arm)
                g = [
                    r["drifted_greedy"]
                    for r in sub
                    if r["arm"] == "windowed"
                ]
                cells[f"d{d}_b{beta}"] = {
                    "pass_cell": bool(passed),
                    "arms": arms,
                    "greedy_drift": float(np.mean(g)) if g else float("nan"),
                }
                if passed and (np.mean(g) >= 0.5 if g else False):
                    n_pass += 1
            tpass = n_pass >= 2
            any_pass = any_pass or tpass
            summary[key] = {"n_pass_cells_where_drift": n_pass, "pass": tpass, "cells": cells}
    summary["any_pass"] = any_pass
    return summary


def analyze_ceiling(rows):
    """Per dynamics: reading + price. PASS cuts counted only if windowed greedy drift≥0.5."""
    out = {}
    for dyn in DYNS:
        readings = {}
        price = {}
        for d, beta in CELLS:
            sub = [
                r
                for r in rows
                if r.get("dyn_name") == dyn["name"] and int(r["d"]) == d and abs(float(r["cell_beta"]) - beta) < 1e-9
            ]
            by = defaultdict(list)
            gdrift = []
            for r in sub:
                by[r["arm"]].append(r["final_regret"])
                if r["arm"] == "windowed":
                    gdrift.append(r["drifted_greedy"])
            if "windowed" not in by:
                continue
            R0 = float(np.mean(by["windowed"]))
            gd = float(np.mean(gdrift)) if gdrift else 0.0

            def ok(arm, R0=R0, by=by, d=d, dyn=dyn):
                ratio, lo, hi = ratio_ci(by[arm], R0, seed=d + doff(arm + dyn["name"]))
                return cut_ok(ratio, hi)

            if gd < 0.5:
                verdict = "no_primary_drift"
            elif ok("oracle_zero_nuisance"):
                verdict = "nuisance_cause_fix_possible"
            elif ok("oracle_true_direction") or any(ok(f"budget_x{k}") for k in (2, 4, 10, 30)):
                verdict = "generic_soft_teacher_estimation"
            elif ok("teacher_sharp"):
                verdict = "soft_teacher_bottleneck"
            elif any(ok(f"pessimism_z{z}") for z in (1, 2, 3)):
                verdict = "pessimism_works"
            else:
                verdict = "no_ceiling_arm_halves"
            best = None
            for k in (2, 4, 10, 30):
                if ok(f"budget_x{k}") and best is None:
                    best = k
            readings[f"d{d}_b{beta}"] = {"verdict": verdict, "greedy_drift": gd, "R0": R0}
            price[f"d{d}_b{beta}"] = best if best is not None else ">30"
        out[dyn["name"]] = {"readings": readings, "price": price}
    return out


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--only", default="all")
    args = p.parse_args()
    w = args.workers
    summary = {
        "prereg": "results/theory/C9_PLAN.md",
        "fire_fraction": FIRE_FRACTION,
        "r_max_temp0.2": r_max(hd_actions(8), np.array([1.0, 0, 0, 0, 0, 0, 0, 0]), temp=0.2),
        "simplex_temp0.2": simplex_regret_bound(hd_actions(8), np.array([1.0, 0, 0, 0, 0, 0, 0, 0]), temp=0.2),
    }
    only = args.only
    if only in ("all", "sweep"):
        rows = save("c9_sweep", jobs_windowed_fixed(), w)
        summary["sweep"] = analyze_sweep(rows)
    if only in ("all", "q8"):
        rows = save("c9_q8", jobs_q8(), w)
        summary["q8"] = analyze_q8(rows)
    if only in ("all", "q9"):
        rows = save("c9_q9", jobs_q9(), w)
        summary["q9_n"] = len(rows)
    if only in ("all", "ceiling"):
        rows = save("c9_ceiling", jobs_ceiling(), w)
        summary["ceiling"] = analyze_ceiling(rows)
    if only in ("all", "q2"):
        summary["init_gate"] = init_gate_ok()
        print(f"[C9] init gate {summary['init_gate']}", flush=True)
        rows = save("c9_q2", jobs_q2(), w)
        summary["q2"] = analyze_q2(rows)
    if only in ("all", "mlp"):
        rows = save("c9_mlp", jobs_mlp(), w)
        mlp = {}
        for frac in (0.8, 0.5, 0.3, 0.1):
            sub = [r for r in rows if abs(float(r["entropy_frac"]) - frac) < 1e-9]
            mlp[f"ent{frac}"] = {
                "greedy_drift": float(np.mean([r["drifted_greedy"] for r in sub])),
                "regret_drift": float(np.mean([r["drifted_regret"] for r in sub])),
                "mean_angle": float(np.mean([r["final_angle"] for r in sub])),
                "mean_regret": float(np.mean([r["final_regret"] for r in sub])),
            }
        summary["mlp"] = mlp
    path = OUT / "sim_c9_summary.json"
    # merge if partial
    if path.exists() and only != "all":
        prev = json.loads(path.read_text())
        prev.update(summary)
        summary = prev
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[C9] summary → {path}", flush=True)


if __name__ == "__main__":
    main()
