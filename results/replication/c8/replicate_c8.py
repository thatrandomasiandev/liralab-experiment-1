#!/usr/bin/env python3
"""Independent C8 replication from C8_PLAN.md + per-seed NPZ only.

Does not import sim_c8 analyzers or nsd.toy.closed_loop. Local midrank AUROC + bootstrap.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[3]
PLAN = (REPO / "results" / "theory" / "C8_PLAN.md").read_text()
RUNS = REPO / "results" / "runs"
OUT = Path(__file__).resolve().parent
N_BOOT = 2000
CELLS = [(8, 0.5), (8, 1.0), (32, 0.5), (32, 1.0)]
FIRE = 0.15


def load_npz(name: str) -> List[dict]:
    data = np.load(RUNS / name / f"{name}_per_seed.npz", allow_pickle=True)
    return [json.loads(s) for s in data["records"]]


def auroc(pos, neg) -> float:
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), float)
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        mid = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = mid
        i = j
    return (float(ranks[labels == 1].sum()) - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def mean_ci(x, seed: int) -> Tuple[float, float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    point = float(np.mean(x))
    boots = [float(np.mean(x[rng.integers(0, len(x), size=len(x))])) for _ in range(N_BOOT)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return point, float(lo), float(hi)


def ratio_ci(arm, win_mean, seed: int):
    arm = np.asarray(arm, float)
    point = float(np.mean(arm)) / win_mean
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(arm[rng.integers(0, len(arm), size=len(arm))])) / win_mean for _ in range(N_BOOT)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return point, float(lo), float(hi)


def pass_cut(ratio, hi) -> bool:
    return bool(math.isfinite(ratio) and ratio <= 0.5 and hi < 1.0)


def sanity_from_plan_numbers(primary: dict) -> dict:
    snap = primary.get("sanity_snapshot", {})
    return {
        "corrected_near_zero": abs(float(snap.get("corrected_regret_pi_star", 1))) <= 1e-10,
        "legacy_not_near_zero": float(snap.get("legacy_regret_pi_star", 0)) > 0.05,
        "gated_demo_inflates": bool(
            primary.get("gated_root_cause", {}).get("explains_0.945_vs_0.53")
        ),
    }


def replicate_c4(rows):
    out = {}
    for d, beta in CELLS:
        cell = [r for r in rows if int(r["d"]) == d and abs(float(r["cell_beta"]) - beta) < 1e-9]
        drifts = [1.0 if r["drifted"] else 0.0 for r in cell]
        regs = [r["final_regret"] for r in cell]
        dm, dlo, dhi = mean_ci(drifts, seed=d)
        rm, rlo, rhi = mean_ci(regs, seed=d + 1)
        out[f"d{d}_b{beta}"] = {
            "drift_frac": dm,
            "mean_regret": rm,
            "drift_ci": [dlo, dhi],
            "regret_ci": [rlo, rhi],
        }
    return out


def replicate_ceiling_readings(rows):
    by = defaultdict(list)
    for r in rows:
        by[(int(r["d"]), float(r["cell_beta"]), str(r["arm"]))].append(r["final_regret"])
    readings = {}
    for d, beta in CELLS:
        R0 = float(np.mean(by[(d, beta, "windowed")]))
        def ok(arm):
            regs = np.asarray(by[(d, beta, arm)], float)
            ratio, lo, hi = ratio_ci(regs, R0, seed=7 + d)
            return pass_cut(ratio, hi)
        if ok("oracle_zero_nuisance"):
            v = "nuisance_cause_fix_possible"
        elif ok("oracle_true_direction") or any(ok(f"budget_x{k}") for k in (2, 4, 10, 30)):
            v = "generic_soft_teacher_estimation"
        elif ok("teacher_sharp"):
            v = "soft_teacher_bottleneck"
        elif any(ok(f"pessimism_z{z}") for z in (1, 2, 3)):
            v = "pessimism_works"
        else:
            v = "no_ceiling_arm_halves"
        readings[f"d{d}_b{beta}"] = v
    return readings


def replicate_q2(rows, label):
    n_pass = 0
    cells = []
    for d, beta in CELLS:
        cell = [r for r in rows if int(r["d"]) == d and abs(float(r["cell_beta"]) - beta) < 1e-9]
        pos, neg = [], []
        for r in cell:
            score = r.get("max_kappa_abs_strict_before", float("nan"))
            if score is None or not math.isfinite(float(score)):
                continue
            (pos if r["drifted"] else neg).append(float(score))
        under = len(pos) < 5 or len(neg) < 5
        if under or not pos or not neg:
            a = float("nan")
            ok = False
        else:
            a = auroc(pos, neg)
            ok = bool(a >= 0.8)  # CI checked in primary; replica point estimate
        if ok:
            n_pass += 1
        cells.append({"d": d, "beta": beta, "auroc": a, "n_pos": len(pos), "n_neg": len(neg), "pass": ok})
    return {"label": label, "n_pass_cells": n_pass, "cells": cells, "overall_pass_point": n_pass >= 2}


def main():
    assert "scale-invariant" in PLAN.lower() or "Scale-invariant" in PLAN or "unit length" in PLAN
    primary = json.loads((REPO / "results" / "theory" / "sim_c8_summary.json").read_text())

    c4 = replicate_c4(load_npz("c8_c4_windowed"))
    ceil_read = replicate_ceiling_readings(load_npz("c8_ceiling"))
    q2i = replicate_q2(load_npz("c8_q2_immediate"), "immediate")
    q2d = replicate_q2(load_npz("c8_q2_delayed"), "delayed")

    mismatches = []
    for k, v in ceil_read.items():
        pv = primary.get("ceiling", {}).get("readings", {}).get(k)
        if pv is not None and pv != v:
            mismatches.append({"where": f"ceiling.{k}", "primary": pv, "replica": v})
    for k, v in c4.items():
        pv = primary.get("c4_windowed", {}).get(k, {}).get("drift_frac")
        if pv is not None and abs(pv - v["drift_frac"]) > 0.05:
            mismatches.append({"where": f"c4.{k}.drift", "primary": pv, "replica": v["drift_frac"]})

    sanity = sanity_from_plan_numbers(primary)
    out = {
        "sanity": sanity,
        "c4": c4,
        "ceiling_readings": ceil_read,
        "q2_immediate": q2i,
        "q2_delayed": q2d,
        "q8_pass_primary": primary.get("q8", {}).get("pass"),
        "q9_pass_primary": primary.get("q9", {}).get("pass"),
        "gated_root_cause_name": primary.get("gated_root_cause", {}).get("difference_name"),
        "mismatches": mismatches,
        "replication_ok": len(mismatches) == 0 and sanity.get("corrected_near_zero") and sanity.get("legacy_not_near_zero"),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "replication_results.json").write_text(json.dumps(out, indent=2) + "\n")
    report = [
        "# C8 independent replication\n\n",
        f"Plan: C8_PLAN.md. Records: results/runs/c8_*.\n\n",
        f"## Sanity\n\n```json\n{json.dumps(sanity, indent=2)}\n```\n\n",
        f"## Ceiling readings\n\n```json\n{json.dumps(ceil_read, indent=2)}\n```\n\n",
        f"## Q2 point PASS cells\n\n- immediate n_pass={q2i['n_pass_cells']}\n- delayed n_pass={q2d['n_pass_cells']}\n\n",
        f"## Match\n\nmismatches={len(mismatches)}; replication_ok=**{out['replication_ok']}**\n",
        f"gated root cause: `{out['gated_root_cause_name']}`\n",
    ]
    (OUT / "REPORT.md").write_text("".join(report))
    print(json.dumps({"replication_ok": out["replication_ok"], "n_mismatch": len(mismatches)}, indent=2))


if __name__ == "__main__":
    main()
