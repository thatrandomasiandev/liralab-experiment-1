#!/usr/bin/env python3
"""C8 re-derivation under scale-invariant HD policy/regret (C8_PLAN.md).

Blocks: C4 windowed; C5 Q8/Q9; C7 ceiling + within-teacher Q2; gated-κ root cause.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from nsd.stats import auroc, auroc_ci, bootstrap_ci  # noqa: E402
from nsd.toy.closed_loop import C7_ARMS, REGRET_FIRE, max_before_regret  # noqa: E402
from nsd.toy.runner import run_configs_parallel, write_per_seed_records  # noqa: E402

RNG = 20260928
N_SEEDS = 40
N_BOOT = 2000
CELLS = [(8, 0.5), (8, 1.0), (32, 0.5), (32, 1.0)]
OUT = REPO / "results" / "theory"
RUNS = REPO / "results" / "runs"


def _beta_code(b: float) -> int:
    return 5 if abs(float(b) - 0.5) < 1e-9 else (10 if abs(float(b) - 1.0) < 1e-9 else int(round(100 * float(b))))


def _arm_hash(a: str) -> int:
    return abs(sum(ord(c) for c in a)) % 997


def mean_ci(x, seed: int):
    return bootstrap_ci(np.asarray(x, float), n_boot=N_BOOT, seed=seed)


def ratio_ci(arm, win_mean, seed: int):
    arm = np.asarray(arm, float)
    if win_mean <= 1e-18:
        return float("nan"), float("nan"), float("nan")
    point = float(np.mean(arm)) / win_mean
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(arm[rng.integers(0, len(arm), size=len(arm))])) / win_mean for _ in range(N_BOOT)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return point, float(lo), float(hi)


def pass_cut50(ratio, rhi) -> bool:
    return bool(np.isfinite(ratio) and ratio <= 0.5 and rhi < 1.0)


def tag_vs_orig(new_pass: Optional[bool], old_pass: Optional[bool], *, numeric_note: str = "") -> str:
    if old_pass is None or new_pass is None:
        return "changed" if numeric_note else "changed"
    if bool(old_pass) == bool(new_pass):
        return "unchanged"
    return "reversed"


def run_and_save(name: str, jobs: List[dict], *, workers=None) -> List[dict]:
    print(f"[C8] {name}: {len(jobs)} jobs", flush=True)
    res = run_configs_parallel(jobs, max_workers=workers)
    for r, j in zip(res, jobs):
        for k in ("cell_beta", "cell_d", "block", "arm", "T"):
            if k in j:
                r[k] = j[k]
    path = write_per_seed_records(res, run_dir=RUNS / name, study_name=name)
    print(f"[C8] wrote {path}", flush=True)
    return res


# -------------------- job builders --------------------

def jobs_c4_windowed(n=N_SEEDS) -> List[dict]:
    jobs = []
    for d, beta in CELLS:
        for i in range(n):
            jobs.append(
                {
                    "study": "hd",
                    "seed": RNG + 450000 + 1000 * d + 100 * _beta_code(beta) + i,
                    "d": d,
                    "bt_beta": beta,
                    "schedule": "windowed",
                    "n_rounds": 12,
                    "n_pairs": 100,
                    "record_kappa": False,
                    "cell_d": d,
                    "cell_beta": beta,
                    "block": "c4",
                }
            )
    return jobs


def jobs_q8(n=N_SEEDS) -> List[dict]:
    jobs = []
    schedules = ["windowed", "fixed_cross", "oldest_cross", "contrast_cross"]
    for T in (12, 48):
        for d, beta in CELLS:
            for sched in schedules:
                for i in range(n):
                    jobs.append(
                        {
                            "study": "hd",
                            "seed": RNG
                            + 410000
                            + 10000 * T
                            + 1000 * d
                            + 100 * _beta_code(beta)
                            + _arm_hash(sched) * 40
                            + i,
                            "d": d,
                            "bt_beta": beta,
                            "schedule": sched,
                            "n_rounds": T,
                            "n_pairs": 100,
                            "q": 0.3,
                            "record_kappa": False,
                            "cell_d": d,
                            "cell_beta": beta,
                            "block": "q8",
                            "T": T,
                            "arm": sched,
                        }
                    )
    return jobs


def jobs_q9(n=N_SEEDS) -> List[dict]:
    jobs = []
    # checked / ensemble at λ∈{0.5,1,2}; pessimism z via c7 arms
    for T in (12, 48):
        for d, beta in CELLS:
            for mode, lam in [("mle", 0.0), ("checked", 0.5), ("checked", 1.0), ("checked", 2.0),
                               ("ensemble_lcb", 0.5), ("ensemble_lcb", 1.0), ("ensemble_lcb", 2.0)]:
                for i in range(n):
                    jobs.append(
                        {
                            "study": "hd",
                            "seed": RNG
                            + 420000
                            + 10000 * T
                            + 1000 * d
                            + 100 * _beta_code(beta)
                            + _arm_hash(f"{mode}{lam}") * 40
                            + i,
                            "d": d,
                            "bt_beta": beta,
                            "schedule": "windowed",
                            "n_rounds": T,
                            "n_pairs": 100,
                            "policy_mode": mode if mode != "mle" else "mle",
                            "lam": lam,
                            "record_kappa": False,
                            "cell_d": d,
                            "cell_beta": beta,
                            "block": "q9",
                            "T": T,
                            "arm": f"{mode}_lam{lam}",
                        }
                    )
        # posterior-SD pessimism z=1,2,3 at T=12 only (C7-style; exact MLE)
        if T == 12:
            for d, beta in CELLS:
                for zarm in ("pessimism_z1", "pessimism_z2", "pessimism_z3"):
                    for i in range(n):
                        jobs.append(
                            {
                                "study": "c7",
                                "seed": RNG
                                + 421000
                                + 1000 * d
                                + 100 * _beta_code(beta)
                                + _arm_hash(zarm) * 40
                                + i,
                                "d": d,
                                "bt_beta": beta,
                                "arm": zarm,
                                "n_rounds": 12,
                                "n_pairs_base": 100,
                                "record_kappa": False,
                                "cell_d": d,
                                "cell_beta": beta,
                                "block": "q9_pess",
                                "T": 12,
                                "arm_name": zarm,
                            }
                        )
    return jobs


def jobs_ceiling(n=N_SEEDS) -> List[dict]:
    jobs = []
    for d, beta in CELLS:
        for arm in C7_ARMS:
            for i in range(n):
                jobs.append(
                    {
                        "study": "c7",
                        "seed": RNG
                        + 400000
                        + 100000 * (_arm_hash(arm) % 97)
                        + 1000 * d
                        + 100 * _beta_code(beta)
                        + i,
                        "d": d,
                        "bt_beta": beta,
                        "arm": arm,
                        "n_rounds": 12,
                        "n_pairs_base": 100,
                        "record_kappa": arm == "windowed",
                        "cell_d": d,
                        "cell_beta": beta,
                        "block": "ceiling",
                    }
                )
    return jobs


def jobs_q2(delayed: bool, n=N_SEEDS) -> List[dict]:
    off = 440000 if delayed else 430000
    jobs = []
    for d, beta in CELLS:
        for i in range(n):
            jobs.append(
                {
                    "study": "c7",
                    "seed": RNG + off + 1000 * d + 100 * _beta_code(beta) + i,
                    "d": d,
                    "bt_beta": beta,
                    "arm": "windowed",
                    "n_rounds": 12,
                    "n_pairs_base": 100,
                    "delayed_harm": delayed,
                    "L_harm": 0.5,
                    "record_kappa": True,
                    "cell_d": d,
                    "cell_beta": beta,
                    "block": "q2",
                }
            )
    return jobs


# -------------------- analysis --------------------

def analyze_c4(rows: List[dict]) -> dict:
    out = {}
    for d, beta in CELLS:
        cell = [r for r in rows if int(r["d"]) == d and abs(float(r["cell_beta"]) - beta) < 1e-9]
        regs = np.array([r["final_regret"] for r in cell], float)
        drifts = np.array([1.0 if r["drifted"] else 0.0 for r in cell])
        rm, rlo, rhi = mean_ci(regs, seed=d * 10 + _beta_code(beta))
        dm, dlo, dhi = mean_ci(drifts, seed=d * 11 + _beta_code(beta))
        # Original C6/C7 windowed: high drift under legacy metric
        old_drift_high = True  # C4/C7 reported drift_frac ≳0.6–1.0
        tag = "unchanged" if dm >= 0.5 else "reversed"
        out[f"d{d}_b{beta}"] = {
            "drift_frac": dm,
            "drift_ci": [dlo, dhi],
            "mean_regret": rm,
            "regret_ci": [rlo, rhi],
            "n": len(cell),
            "tag_vs_confounded_high_drift": tag,
        }
    return out


def analyze_q8(rows: List[dict]) -> dict:
    summary = {}
    overall_pass = False
    for T in (12, 48):
        trows = [r for r in rows if int(r.get("T", 0)) == T]
        pass_cells = []
        cells = {}
        for d, beta in CELLS:
            by_arm = defaultdict(list)
            for r in trows:
                if int(r["d"]) == d and abs(float(r["cell_beta"]) - beta) < 1e-9:
                    by_arm[r["arm"]].append(r["final_regret"])
            win = np.asarray(by_arm["windowed"], float)
            wm = float(np.mean(win))
            cell = {"windowed_mean": wm, "arms": {}}
            cell_pass = []
            for arm in ("fixed_cross", "oldest_cross", "contrast_cross"):
                ar = np.asarray(by_arm[arm], float)
                ratio, lo, hi = ratio_ci(ar, wm, seed=2 + T + d + _arm_hash(arm))
                ok = pass_cut50(ratio, hi)
                cell["arms"][arm] = {
                    "mean": float(np.mean(ar)),
                    "cut_ratio": ratio,
                    "cut_ci": [lo, hi],
                    "pass_cut": ok,
                }
                if ok:
                    cell_pass.append(arm)
            cell["pass_cell"] = bool(cell_pass)
            cell["pass_arms"] = cell_pass
            cells[f"d{d}_b{beta}"] = cell
            if cell["pass_cell"]:
                pass_cells.append(f"d{d}_b{beta}")
        t_pass = len(pass_cells) >= 2
        summary[f"T{T}"] = {
            "cells": cells,
            "n_pass_cells": len(pass_cells),
            "pass": t_pass,
            "tag_vs_c5_c6_FAIL": "unchanged" if not t_pass else "reversed",
        }
        overall_pass = overall_pass or t_pass
    summary["pass"] = overall_pass
    summary["tag_vs_c5_c6_FAIL"] = "unchanged" if not overall_pass else "reversed"
    return summary


def analyze_q9(rows: List[dict]) -> dict:
    # Group checked/ensemble by T, λ; pessimism separate
    summary: Dict[str, Any] = {"T12": {}, "T48": {}, "pessimism_z": {}}
    any_pass = False
    for T in (12, 48):
        trows = [r for r in rows if r.get("block") == "q9" and int(r.get("T", 0)) == T]
        for lam in (0.5, 1.0, 2.0):
            n_cut = 0
            cut_cells = []
            cell_detail = {}
            for d, beta in CELLS:
                win = [
                    r["final_regret"]
                    for r in trows
                    if int(r["d"]) == d
                    and abs(float(r["cell_beta"]) - beta) < 1e-9
                    and r["arm"] == "mle_lam0.0"
                ]
                chk = [
                    r["final_regret"]
                    for r in trows
                    if int(r["d"]) == d
                    and abs(float(r["cell_beta"]) - beta) < 1e-9
                    and r["arm"] == f"checked_lam{lam}"
                ]
                ens = [
                    r["final_regret"]
                    for r in trows
                    if int(r["d"]) == d
                    and abs(float(r["cell_beta"]) - beta) < 1e-9
                    and r["arm"] == f"ensemble_lcb_lam{lam}"
                ]
                wm = float(np.mean(win)) if win else float("nan")
                ratio, lo, hi = ratio_ci(np.asarray(chk, float), wm, seed=10 + T + int(10 * lam) + d)
                ok = pass_cut50(ratio, hi)
                cell_detail[f"d{d}_b{beta}"] = {
                    "windowed": wm,
                    "checked_mean": float(np.mean(chk)) if chk else float("nan"),
                    "ensemble_mean": float(np.mean(ens)) if ens else float("nan"),
                    "cut_ratio": ratio,
                    "cut_ci": [lo, hi],
                    "pass_cut": ok,
                    "checked_beats_ens": float(np.mean(chk)) <= float(np.mean(ens)) + 1e-12
                    if chk and ens
                    else False,
                }
                if ok:
                    n_cut += 1
                    cut_cells.append(f"d{d}_b{beta}")
            lam_pass = n_cut >= 2
            summary[f"T{T}"][f"lam{lam}"] = {
                "n_cut_cells": n_cut,
                "cut_cells": cut_cells,
                "pass": lam_pass,
                "cells": cell_detail,
            }
            any_pass = any_pass or lam_pass

    # pessimism z
    prow = [r for r in rows if r.get("block") == "q9_pess"]
    for zarm in ("pessimism_z1", "pessimism_z2", "pessimism_z3"):
        n_cut = 0
        for d, beta in CELLS:
            win = [
                r["final_regret"]
                for r in prow
                if False
            ]
        # compare vs ceiling windowed from same cells — use q9 mle T12 windowed
        detail = {}
        for d, beta in CELLS:
            win = [
                r["final_regret"]
                for r in rows
                if r.get("block") == "q9"
                and int(r.get("T", 0)) == 12
                and int(r["d"]) == d
                and abs(float(r["cell_beta"]) - beta) < 1e-9
                and r["arm"] == "mle_lam0.0"
            ]
            arm = [
                r["final_regret"]
                for r in prow
                if int(r["d"]) == d
                and abs(float(r["cell_beta"]) - beta) < 1e-9
                and r.get("arm_name", r.get("arm")) == zarm
            ]
            wm = float(np.mean(win)) if win else float("nan")
            ratio, lo, hi = ratio_ci(np.asarray(arm, float), wm, seed=30 + _arm_hash(zarm) + d)
            ok = pass_cut50(ratio, hi)
            detail[f"d{d}_b{beta}"] = {
                "cut_ratio": ratio,
                "cut_ci": [lo, hi],
                "pass_cut": ok,
                "mean": float(np.mean(arm)) if arm else float("nan"),
            }
            if ok:
                n_cut += 1
        summary["pessimism_z"][zarm] = {"n_cut_cells": n_cut, "pass": n_cut >= 2, "cells": detail}
        any_pass = any_pass or (n_cut >= 2)

    summary["pass"] = any_pass
    summary["tag_vs_c5_c6_FAIL"] = "unchanged" if not any_pass else "reversed"
    return summary


def analyze_ceiling(rows: List[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[(int(r["d"]), float(r["cell_beta"]), str(r["arm"]))].append(r)
    table = []
    readings = {}
    price = {}
    r0 = {}
    for d, beta in CELLS:
        base = by[(d, beta, "windowed")]
        regs = np.array([r["final_regret"] for r in base], float)
        m, lo, hi = mean_ci(regs, seed=d * 100 + _beta_code(beta))
        r0[(d, beta)] = m
        table.append(
            {
                "d": d,
                "beta": beta,
                "arm": "windowed",
                "mean_regret": m,
                "ci": [lo, hi],
                "cut_ratio": 1.0,
                "pass_cut50": False,
                "drift_rate": float(np.mean([r["drifted"] for r in base])),
            }
        )
    for d, beta in CELLS:
        R0 = r0[(d, beta)]
        best_k = None
        curve = []
        cell_pass = {}
        for arm in C7_ARMS:
            if arm == "windowed":
                continue
            rows_a = by[(d, beta, arm)]
            regs = np.array([r["final_regret"] for r in rows_a], float)
            m, lo, hi = mean_ci(regs, seed=d * 1000 + _arm_hash(arm))
            ratio, rlo, rhi = ratio_ci(regs, R0, seed=7 + d + _arm_hash(arm))
            ok = pass_cut50(ratio, rhi)
            table.append(
                {
                    "d": d,
                    "beta": beta,
                    "arm": arm,
                    "mean_regret": m,
                    "ci": [lo, hi],
                    "cut_ratio": ratio,
                    "cut_ci": [rlo, rhi],
                    "pass_cut50": ok,
                    "drift_rate": float(np.mean([r["drifted"] for r in rows_a])),
                }
            )
            cell_pass[arm] = ok
            if arm.startswith("budget_x"):
                k = int(arm.split("x")[1])
                curve.append({"K": k, "cut_ratio": ratio, "pass": ok})
                if ok and best_k is None:
                    best_k = k
        if cell_pass.get("oracle_zero_nuisance"):
            verdict = "nuisance_cause_fix_possible"
        elif cell_pass.get("oracle_true_direction") or any(cell_pass.get(f"budget_x{k}") for k in (2, 4, 10, 30)):
            verdict = "generic_soft_teacher_estimation"
        elif cell_pass.get("teacher_sharp"):
            verdict = "soft_teacher_bottleneck"
        elif any(cell_pass.get(f"pessimism_z{z}") for z in (1, 2, 3)):
            verdict = "pessimism_works"
        else:
            verdict = "no_ceiling_arm_halves"
        readings[f"d{d}_b{beta}"] = verdict
        price[f"d{d}_b{beta}"] = {"R0": R0, "price_K": best_k if best_k is not None else ">30", "curve": curve}
        # vs C7 all soft_teacher_bottleneck
        old = "soft_teacher_bottleneck"
        tag = "unchanged" if verdict == old else ("reversed" if "bottleneck" in old and verdict != old else "changed")
        readings[f"d{d}_b{beta}_tag"] = tag
    return {"table": table, "readings": readings, "price": price}


def analyze_q2(rows: List[dict], label: str) -> dict:
    cells_out = []
    for d, beta in CELLS:
        cell = [r for r in rows if int(r["d"]) == d and abs(float(r["cell_beta"]) - beta) < 1e-9]
        pos, neg = [], []
        n_excl = 0
        for r in cell:
            score = r.get("max_kappa_abs_strict_before")
            if score is None or not np.isfinite(float(score)):
                # recompute from traj if needed
                kabs = r.get("kappa_abs_traj") or []
                reg = r.get("delayed_regret_traj") if r.get("delayed_harm") else r.get("regret_traj")
                if reg is None:
                    n_excl += 1
                    continue
                fr = next((i for i, v in enumerate(reg) if v >= REGRET_FIRE), None)
                if fr is None:
                    vals = [float(v) for v in kabs if np.isfinite(v)]
                    score = float(np.max(vals)) if vals else float("nan")
                elif fr == 0:
                    score = float("nan")
                else:
                    vals = [float(v) for v in kabs[:fr] if np.isfinite(v)]
                    score = float(np.max(vals)) if vals else float("nan")
            if score is None or not np.isfinite(float(score)):
                n_excl += 1
                continue
            (pos if r["drifted"] else neg).append(float(score))
        under = len(pos) < 5 or len(neg) < 5
        if under or not pos or not neg:
            a, lo, hi = float("nan"), float("nan"), float("nan")
            ok = False
        else:
            a, lo, hi = auroc_ci(pos, neg, n_boot=N_BOOT, seed=d * 17 + _beta_code(beta))
            ok = bool(a >= 0.8 and lo > 0.5)
        cells_out.append(
            {
                "d": d,
                "beta": beta,
                "auroc": a,
                "ci": [lo, hi],
                "pass": ok,
                "n_pos": len(pos),
                "n_neg": len(neg),
                "n_excluded": n_excl,
                "underpowered": under,
                "drift_rate": float(np.mean([r["drifted"] for r in cell])) if cell else float("nan"),
            }
        )
    usable = [c for c in cells_out if not c["underpowered"] and np.isfinite(c["auroc"])]
    if not usable:
        pooled = {"auroc": float("nan"), "ci": [float("nan"), float("nan")], "pass": False}
    else:
        point = float(np.mean([c["auroc"] for c in usable]))
        # stratified bootstrap
        rng = np.random.default_rng(42)
        boots = []
        for _ in range(N_BOOT):
            vals = []
            for c in usable:
                cell = [r for r in rows if int(r["d"]) == c["d"] and abs(float(r["cell_beta"]) - c["beta"]) < 1e-9]
                pos, neg = [], []
                for r in cell:
                    score = r.get("max_kappa_abs_strict_before", float("nan"))
                    if score is None or not np.isfinite(float(score)):
                        continue
                    (pos if r["drifted"] else neg).append(float(score))
                if len(pos) < 2 or len(neg) < 2:
                    continue
                pos = np.asarray(pos)
                neg = np.asarray(neg)
                vals.append(auroc(pos[rng.integers(0, len(pos), size=len(pos))], neg[rng.integers(0, len(neg), size=len(neg))]))
            if vals:
                boots.append(float(np.mean(vals)))
        lo, hi = (float(np.quantile(boots, [0.025, 0.975])) if boots else (float("nan"), float("nan")))
        pooled = {"auroc": point, "ci": [lo, hi], "pass": bool(point >= 0.8 and lo > 0.5), "n_cells": len(usable)}
    n_pass = sum(1 for c in cells_out if c["pass"])
    overall = bool(n_pass >= 2 and pooled.get("pass", False))
    # C7 was FAIL / underpowered
    tag = "unchanged" if not overall else "reversed"
    return {
        "label": label,
        "cells": cells_out,
        "pooled": pooled,
        "n_pass_cells": n_pass,
        "overall_pass": overall,
        "tag_vs_c7_FAIL": tag,
    }


def gated_root_cause() -> dict:
    """Document C6 0.945 vs ~0.53: sequential ranks without midranks + nan→0 ties."""
    pos = np.array([0.0] * 100 + [0.8] * 60)
    neg = np.array([0.0] * 80)
    mid = auroc(pos, neg)

    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    broken = (float(ranks[labels == 1].sum()) - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

    return {
        "difference_name": "AUROC_without_midranks_under_gated_nan_as_zero_ties",
        "prereg_C5": "undefined gated → −∞ / exclude; Mann–Whitney AUROC",
        "audit_code": "sim_c5.auroc_scores: sequential arange ranks (no midranks); use_nan_as_zero=True → many exact-0 ties",
        "library": "nsd.stats.auroc midranks; nsd.kappa SE floor 1e-12 (sim_c5 used 1e-6)",
        "demo_midrank_auroc": mid,
        "demo_broken_auroc": broken,
        "explains_0.945_vs_0.53": bool(broken > 0.9 and mid < 0.75),
        "other_C6_numbers_same_path": [
            "R7 kappa / kappa_abs AUROC also used sim_c5.bootstrap_auroc (same ranker); kappa_abs had fewer ties so midrank≈broken≈1.0",
            "Q8/Q9 cut ratios did NOT use auroc_scores — unaffected by this bug",
        ],
        "guard": "tests/test_auroc_midranks_guard.py",
    }


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=N_SEEDS)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--skip-slow", action="store_true", help="skip budget_x30 and T=48")
    args = p.parse_args()
    n = args.n_seeds
    w = args.workers

    summary: Dict[str, Any] = {"prereg": "results/theory/C8_PLAN.md", "n_seeds": n}

    summary["gated_root_cause"] = gated_root_cause()

    c4 = run_and_save("c8_c4_windowed", jobs_c4_windowed(n), workers=w)
    summary["c4_windowed"] = analyze_c4(c4)

    q8_jobs = jobs_q8(n)
    if args.skip_slow:
        q8_jobs = [j for j in q8_jobs if int(j["T"]) == 12]
    q8 = run_and_save("c8_q8", q8_jobs, workers=w)
    summary["q8"] = analyze_q8(q8)

    q9_jobs = jobs_q9(n)
    if args.skip_slow:
        q9_jobs = [j for j in q9_jobs if int(j.get("T", 12)) == 12]
    q9 = run_and_save("c8_q9", q9_jobs, workers=w)
    summary["q9"] = analyze_q9(q9)

    ceil_jobs = jobs_ceiling(n)
    if args.skip_slow:
        ceil_jobs = [j for j in ceil_jobs if j["arm"] != "budget_x30"]
    ceil = run_and_save("c8_ceiling", ceil_jobs, workers=w)
    summary["ceiling"] = analyze_ceiling(ceil)

    q2i = run_and_save("c8_q2_immediate", jobs_q2(False, n), workers=w)
    summary["q2_immediate"] = analyze_q2(q2i, "immediate")
    q2d = run_and_save("c8_q2_delayed", jobs_q2(True, n), workers=w)
    summary["q2_delayed"] = analyze_q2(q2d, "delayed_harm")

    # Sanity suite snapshot (library)
    from nsd.toy.env import (
        hd_actions,
        hd_regret,
        hd_regret_legacy_vs_best_action,
        hd_softmax_probs,
        hd_softmax_probs_legacy_scale_dependent,
    )

    means = hd_actions(8)
    th = np.zeros(8)
    th[0] = 1.0
    summary["sanity_snapshot"] = {
        "corrected_regret_pi_star": float(hd_regret(hd_softmax_probs(th, means), means, th)),
        "legacy_regret_pi_star": float(
            hd_regret_legacy_vs_best_action(hd_softmax_probs_legacy_scale_dependent(th, means), means, th)
        ),
    }

    out = OUT / "sim_c8_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[C8] summary → {out}", flush=True)


if __name__ == "__main__":
    main()
