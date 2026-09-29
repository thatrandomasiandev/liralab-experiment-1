#!/usr/bin/env python3
"""Independent C7 replication from C7_PLAN.md + saved per-seed NPZ only.

Does not import nsd.toy.closed_loop / sim_c7 analysis. Recomputes headline
numbers with local bootstrap / AUROC implementations.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[3]
PLAN = (REPO / "results" / "theory" / "C7_PLAN.md").read_text()
RUNS = REPO / "results" / "runs"
OUT = Path(__file__).resolve().parent
N_BOOT = 2000
REGRET_FIRE = 0.15  # 0.5 * α=0.3 from plan
CELLS = [(8, 0.5), (8, 1.0), (32, 0.5), (32, 1.0)]
ARMS = [
    "windowed",
    "oracle_zero_nuisance",
    "oracle_true_direction",
    "budget_x2",
    "budget_x4",
    "budget_x10",
    "budget_x30",
    "teacher_sharp",
    "pessimism_z1",
    "pessimism_z2",
    "pessimism_z3",
]


def load_npz(path: Path) -> List[dict]:
    data = np.load(path, allow_pickle=True)
    return [json.loads(s) for s in data["records"]]


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        mid = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = mid
        i = j
    sum_pos = float(ranks[labels == 1].sum())
    return (sum_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def mean_ci(x: np.ndarray, seed: int) -> Tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    point = float(np.mean(x))
    boots = [float(np.mean(x[rng.integers(0, len(x), size=len(x))])) for _ in range(N_BOOT)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return point, float(lo), float(hi)


def ratio_ci(num: np.ndarray, den: float, seed: int) -> Tuple[float, float, float]:
    if not math.isfinite(den) or den <= 1e-18:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    point = float(np.mean(num)) / den
    boots = [
        float(np.mean(num[rng.integers(0, len(num), size=len(num))])) / den
        for _ in range(N_BOOT)
    ]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return point, float(lo), float(hi)


def auroc_ci(pos, neg, seed: int) -> Tuple[float, float, float]:
    pos = np.asarray(list(pos), dtype=float)
    neg = np.asarray(list(neg), dtype=float)
    a0 = auroc(pos, neg)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(N_BOOT):
        p = pos[rng.integers(0, len(pos), size=len(pos))]
        n = neg[rng.integers(0, len(neg), size=len(neg))]
        boots.append(auroc(p, n))
    lo, hi = np.nanquantile(boots, [0.025, 0.975])
    return float(a0), float(lo), float(hi)


def decode_cell(r: dict) -> Tuple[int, float, str]:
    d = int(r["d"])
    arm = str(r["arm"])
    if "cell_beta" in r and r["cell_beta"] is not None:
        return d, float(r["cell_beta"]), arm
    # fallback: use bt_beta if finite
    b = r.get("bt_beta", float("nan"))
    if b is not None and math.isfinite(float(b)):
        return d, float(b), arm
    raise ValueError(f"cannot decode cell for seed={r.get('seed')}")


def replicate_ceiling(records: List[dict]) -> dict:
    by = defaultdict(list)
    for r in records:
        d, beta, arm = decode_cell(r)
        by[(d, beta, arm)].append(r)

    table = []
    r0 = {}
    readings = {}
    price = {}
    for d, beta in CELLS:
        base = by[(d, beta, "windowed")]
        regs = np.array([float(x["final_regret"]) for x in base])
        m, lo, hi = mean_ci(regs, seed=d * 100 + int(10 * beta))
        r0[(d, beta)] = m
        table.append({"d": d, "beta": beta, "arm": "windowed", "mean_regret": m, "ci": [lo, hi], "cut_ratio": 1.0, "pass_cut50": False})

    for d, beta in CELLS:
        R0 = r0[(d, beta)]
        best_k = None
        curve = []
        cell_pass = {}
        for arm in ARMS:
            if arm == "windowed":
                continue
            rows = by[(d, beta, arm)]
            regs = np.array([float(x["final_regret"]) for x in rows])
            m, lo, hi = mean_ci(regs, seed=d * 1000 + abs(sum(ord(c) for c in arm)) + int(10 * beta))
            ratio, rlo, rhi = ratio_ci(regs, R0, seed=7 + d + abs(sum(ord(c) for c in arm)))
            pass_cut = bool(math.isfinite(ratio) and ratio <= 0.5 and rhi < 1.0)
            table.append(
                {
                    "d": d,
                    "beta": beta,
                    "arm": arm,
                    "n": len(regs),
                    "mean_regret": m,
                    "ci": [lo, hi],
                    "cut_ratio": ratio,
                    "cut_ci": [rlo, rhi],
                    "pass_cut50": pass_cut,
                }
            )
            cell_pass[arm] = pass_cut
            if arm.startswith("budget_x"):
                k = int(arm.split("x")[1])
                curve.append({"K": k, "cut_ratio": ratio, "pass": pass_cut})
                if pass_cut and best_k is None:
                    best_k = k
        if cell_pass.get("oracle_zero_nuisance"):
            verdict = "nuisance_cause_fix_possible"
        elif cell_pass.get("oracle_true_direction") or any(
            cell_pass.get(f"budget_x{k}") for k in (2, 4, 10, 30)
        ):
            verdict = "generic_soft_teacher_estimation"
        elif cell_pass.get("teacher_sharp"):
            verdict = "soft_teacher_bottleneck"
        elif any(cell_pass.get(f"pessimism_z{z}") for z in (1, 2, 3)):
            verdict = "pessimism_works"
        else:
            verdict = "no_ceiling_arm_halves"
        readings[f"d{d}_b{beta}"] = verdict
        price[f"d{d}_b{beta}"] = {"R0": R0, "price_K": best_k if best_k is not None else ">30", "curve": curve}

    return {"table": table, "readings": readings, "price": price}


def replicate_specificity(records: List[dict], label: str) -> dict:
    cells_out = []
    for d, beta in CELLS:
        rows = [r for r in records if int(r["d"]) == d and abs(float(r.get("cell_beta", r["bt_beta"])) - beta) < 1e-9]
        pos, neg = [], []
        n_excl = 0
        for r in rows:
            score = r.get("max_kappa_abs_strict_before", float("nan"))
            if score is None or not math.isfinite(float(score)):
                n_excl += 1
                continue
            if r["drifted"]:
                pos.append(float(score))
            else:
                neg.append(float(score))
        under = len(pos) < 5 or len(neg) < 5
        if under or not pos or not neg:
            a, lo, hi = float("nan"), float("nan"), float("nan")
            pass_cell = False
        else:
            a, lo, hi = auroc_ci(pos, neg, seed=d * 17 + int(100 * beta))
            pass_cell = bool(a >= 0.8 and lo > 0.5)
        cells_out.append(
            {
                "d": d,
                "beta": beta,
                "auroc": a,
                "ci": [lo, hi],
                "pass": pass_cell,
                "n_pos": len(pos),
                "n_neg": len(neg),
                "n_excluded": n_excl,
                "underpowered": under,
            }
        )

    usable = [c for c in cells_out if not c["underpowered"] and math.isfinite(c["auroc"])]
    if not usable:
        pooled = {"auroc": float("nan"), "ci": [float("nan"), float("nan")], "pass": False}
    else:
        point = float(np.mean([c["auroc"] for c in usable]))
        rng = np.random.default_rng(42)
        boots = []
        for _ in range(N_BOOT):
            vals = []
            for c in usable:
                rows = [
                    r
                    for r in records
                    if int(r["d"]) == c["d"] and abs(float(r.get("cell_beta", r["bt_beta"])) - c["beta"]) < 1e-9
                ]
                pos = [
                    float(r["max_kappa_abs_strict_before"])
                    for r in rows
                    if r["drifted"]
                    and r.get("max_kappa_abs_strict_before") is not None
                    and math.isfinite(float(r["max_kappa_abs_strict_before"]))
                ]
                neg = [
                    float(r["max_kappa_abs_strict_before"])
                    for r in rows
                    if (not r["drifted"])
                    and r.get("max_kappa_abs_strict_before") is not None
                    and math.isfinite(float(r["max_kappa_abs_strict_before"]))
                ]
                pos = np.asarray(pos)
                neg = np.asarray(neg)
                if len(pos) < 2 or len(neg) < 2:
                    continue
                vals.append(auroc(pos[rng.integers(0, len(pos), size=len(pos))], neg[rng.integers(0, len(neg), size=len(neg))]))
            if vals:
                boots.append(float(np.mean(vals)))
        lo, hi = (float(np.quantile(boots, [0.025, 0.975])) if boots else (float("nan"), float("nan")))
        pooled = {"auroc": point, "ci": [lo, hi], "pass": bool(point >= 0.8 and lo > 0.5), "n_cells": len(usable)}

    n_pass = sum(1 for c in cells_out if c["pass"])
    return {
        "label": label,
        "cells": cells_out,
        "pooled": pooled,
        "n_pass_cells": n_pass,
        "overall_pass": bool(n_pass >= 2 and pooled.get("pass", False)),
    }


def main():
    assert "within-teacher" in PLAN.lower() or "Within-teacher" in PLAN
    assert "AUROC" in PLAN and "0.8" in PLAN
    ceil = load_npz(RUNS / "c7_ceiling" / "c7_ceiling_per_seed.npz")
    imm = load_npz(RUNS / "c7_spec_immediate" / "c7_spec_immediate_per_seed.npz")
    delay = load_npz(RUNS / "c7_spec_delayed" / "c7_spec_delayed_per_seed.npz")

    # Prefer official summary cell_beta if present; else decode
    primary = {}
    primary_path = REPO / "results" / "theory" / "sim_c7_summary.json"
    if primary_path.exists():
        primary = json.loads(primary_path.read_text())

    ceil_rep = replicate_ceiling(ceil)
    imm_rep = replicate_specificity(imm, "immediate")
    del_rep = replicate_specificity(delay, "delayed_harm")

    # Compare to primary if available
    mismatches = []
    if primary:
        for k, v in ceil_rep["readings"].items():
            pv = primary.get("ceiling", {}).get("readings", {}).get(k)
            if pv is not None and pv != v:
                mismatches.append({"where": f"reading.{k}", "primary": pv, "replica": v})
        for label, rep, key in (
            ("immediate", imm_rep, "specificity_immediate"),
            ("delayed", del_rep, "specificity_delayed"),
        ):
            pp = primary.get(key, {}).get("overall_pass")
            if pp is not None and bool(pp) != bool(rep["overall_pass"]):
                mismatches.append({"where": f"{label}.overall_pass", "primary": pp, "replica": rep["overall_pass"]})

    out = {
        "sources": {
            "plan": str(PLAN[:80]) + "…",
            "ceiling_npz": str(RUNS / "c7_ceiling" / "c7_ceiling_per_seed.npz"),
            "n_ceiling": len(ceil),
            "n_imm": len(imm),
            "n_delay": len(delay),
        },
        "ceiling": ceil_rep,
        "specificity_immediate": imm_rep,
        "specificity_delayed": del_rep,
        "mismatches_vs_primary": mismatches,
        "replication_ok": len(mismatches) == 0,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "replication_results.json").write_text(json.dumps(out, indent=2) + "\n")

    report = []
    report.append("# C7 independent replication\n")
    report.append(f"**Inputs:** `C7_PLAN.md` + per-seed NPZ under `results/runs/c7_*`.\n")
    report.append(f"**Did not import:** `nsd.toy.closed_loop`, `sim_c7.py` analyzers.\n\n")
    report.append("## Q1 readings (replica)\n\n")
    for k, v in ceil_rep["readings"].items():
        report.append(f"- `{k}`: **{v}** (price K={ceil_rep['price'][k]['price_K']})\n")
    report.append("\n## Q2 overall PASS (replica)\n\n")
    report.append(
        f"- Immediate: **{imm_rep['overall_pass']}** (n_pass_cells={imm_rep['n_pass_cells']}, pooled={imm_rep['pooled']})\n"
    )
    report.append(
        f"- Delayed: **{del_rep['overall_pass']}** (n_pass_cells={del_rep['n_pass_cells']}, pooled={del_rep['pooled']})\n"
    )
    report.append(f"\n## Match primary summary\n\n")
    report.append(f"- mismatches: {len(mismatches)}\n")
    report.append(f"- replication_ok: **{out['replication_ok']}**\n")
    (OUT / "REPORT.md").write_text("".join(report))
    print(json.dumps({"replication_ok": out["replication_ok"], "n_mismatch": len(mismatches)}, indent=2))


if __name__ == "__main__":
    main()
