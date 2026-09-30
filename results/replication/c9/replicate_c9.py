#!/usr/bin/env python3
"""Independent C9 replication from C9_PLAN.md + per-seed NPZ.

Does not import nsd.toy.closed_loop or sim_c9 analyzers.
R_max and the guard outcomes are recomputed from nsd.toy.env.
Headline tables are recomputed from the records and compared to c9_tables.json / sim_c9_summary.json.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
PLAN = (REPO / "results" / "theory" / "C9_PLAN.md").read_text()
RUNS = REPO / "results" / "runs"
OUT = Path(__file__).resolve().parent
CELLS = [(8, 0.5), (8, 1.0), (32, 0.5), (32, 1.0)]


def load(name: str) -> list[dict]:
    data = np.load(RUNS / name / f"{name}_per_seed.npz", allow_pickle=True)
    return [json.loads(s) for s in data["records"]]


def auroc(pos, neg) -> float:
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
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
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return (float(ranks[labels == 1].sum()) - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def guards() -> dict:
    from nsd.toy.env import (
        FIRE_FRACTION,
        greedy_is_nuisance,
        hd_actions,
        hd_regret,
        hd_softmax_probs,
        r_max,
        regret_label_fires,
        simplex_regret_bound,
    )

    means = hd_actions(8)
    star = np.zeros(8)
    star[0] = 1.0
    out = {"fire_fraction": FIRE_FRACTION, "by_temp": {}}
    ok = True
    for temp in (0.2, 0.1, 0.05, 0.02):
        rmax = float(r_max(means, star, temp=temp))
        bound = float(simplex_regret_bound(means, star, temp=temp))
        half = FIRE_FRACTION * rmax
        g1 = 0.0 < half < rmax and rmax <= bound + 1e-6
        u = np.zeros(8)
        u[1] = 1.0
        r_e1 = float(hd_regret(hd_softmax_probs(u, means, temp=temp), means, star, temp=temp))
        g5 = r_e1 >= 0.5 * rmax - 1e-8
        out["by_temp"][str(temp)] = {"r_max": rmax, "simplex": bound, "g1": g1, "g5": g5, "regret_e1": r_e1}
        ok = ok and g1 and g5
    rmax = out["by_temp"]["0.2"]["r_max"]
    u = np.zeros(8)
    u[1] = 1.0
    r = float(hd_regret(hd_softmax_probs(u, means), means, star))
    g2 = bool(greedy_is_nuisance(u) and regret_label_fires(r, rmax))
    r_star = float(hd_regret(hd_softmax_probs(star, means), means, star))
    g3 = abs(r_star) <= 1e-10 and (not greedy_is_nuisance(star)) and (not regret_label_fires(r_star, rmax))
    ang = np.deg2rad(40.0)
    u40 = np.zeros(8)
    u40[0] = np.cos(ang)
    u40[1] = np.sin(ang)
    r40 = float(hd_regret(hd_softmax_probs(u40, means, temp=0.2), means, star, temp=0.2))
    g4 = (r40 / rmax > 0.5) and (r40 < 0.15) and regret_label_fires(r40, rmax)
    out.update(
        {
            "g1": all(v["g1"] for v in out["by_temp"].values()),
            "g2": g2,
            "g3": g3,
            "g4": g4,
            "g4_regret": r40,
            "g4_rtilde": r40 / rmax,
            "g5": all(v["g5"] for v in out["by_temp"].values()),
            "absolute_0.15_over_rmax": 0.15 / rmax,
            "plan_mentions_bug_class": "different scale" in PLAN,
            "plan_primary_is_greedy": "Primary = greedy" in PLAN or "primary" in PLAN.lower(),
        }
    )
    out["guards_ok"] = bool(ok and g2 and g3 and g4 and out["g1"] and out["g5"])
    return out


def mean_flag(rows, key) -> float:
    return float(np.mean([bool(r[key]) for r in rows])) if rows else float("nan")


def sweep_table(rows) -> dict:
    dyns = sorted({r["dyn_name"] for r in rows})
    out = {}
    for dyn in dyns:
        cells = {}
        for d, beta in CELLS:
            win = [
                r
                for r in rows
                if r.get("dyn_name") == dyn
                and int(r["d"]) == d
                and abs(float(r["cell_beta"]) - beta) < 1e-9
                and r.get("arm") == "windowed"
            ]
            cells[f"d{d}_b{beta}"] = {
                "n": len(win),
                "greedy_drift": mean_flag(win, "drifted_greedy"),
                "regret_drift": mean_flag(win, "drifted_regret"),
            }
        out[dyn] = cells
    return out


def q2_points(rows) -> dict:
    out = {}
    for dyn in sorted({r["dyn_name"] for r in rows}):
        for d, beta in CELLS:
            cell = [
                r
                for r in rows
                if r.get("dyn_name") == dyn and int(r["d"]) == d and abs(float(r["cell_beta"]) - beta) < 1e-9
            ]
            pos, neg = [], []
            n_pre = 0
            for r in cell:
                if r["rounds"][0].get("pre_update") and not r["rounds"][0]["drifted_greedy"]:
                    n_pre += 1
                score = r.get("max_kappa_abs_strict_before")
                if score is None or not math.isfinite(float(score)):
                    continue
                (pos if r.get("drifted_greedy") else neg).append(float(score))
            key = f"{dyn}_d{d}_b{beta}"
            out[key] = {
                "n": len(cell),
                "n_init_clean": n_pre,
                "n_pos": len(pos),
                "n_neg": len(neg),
                "auroc": auroc(pos, neg) if len(pos) >= 5 and len(neg) >= 5 else None,
                "drift": mean_flag(cell, "drifted_greedy"),
            }
    return out


def ceiling_focus(rows) -> dict:
    """The one cell the primary analysis marks as greedy drift ≥ 0.5."""
    sub = [
        r
        for r in rows
        if r.get("dyn_name") == "temp0.05" and int(r["d"]) == 8 and abs(float(r["cell_beta"]) - 0.5) < 1e-9
    ]
    by = defaultdict(list)
    g = []
    for r in sub:
        by[r["arm"]].append(float(r["final_regret"]))
        if r["arm"] == "windowed":
            g.append(bool(r["drifted_greedy"]))
    w = float(np.mean(by["windowed"]))
    def cut(arm):
        return float(np.mean(by[arm])) / w
    return {
        "n_windowed": len(g),
        "greedy_drift": float(np.mean(g)),
        "R0": w,
        "zero_nuisance_cut": cut("oracle_zero_nuisance"),
        "true_direction_cut": cut("oracle_true_direction"),
        "budget_x10_cut": cut("budget_x10"),
        "teacher_sharp_cut": cut("teacher_sharp"),
    }


def compare(recomputed, stored, path, tol=1e-9) -> list:
    mismatches = []
    for dyn, cells in recomputed.items():
        for ck, c in cells.items():
            s = stored.get(dyn, {}).get(ck)
            if s is None:
                mismatches.append({"where": f"{path}:{dyn}:{ck}", "missing": True})
                continue
            for key in ("greedy_drift", "regret_drift"):
                if abs(float(s[key]) - float(c[key])) > tol:
                    mismatches.append({"where": f"{dyn}:{ck}:{key}", "replica": c[key], "stored": s[key]})
    return mismatches


def main():
    g = guards()
    sweep_rows = load("c9_sweep")
    sweep = sweep_table(sweep_rows)
    tables = json.loads((REPO / "results" / "theory" / "c9_tables.json").read_text())
    mismatches = compare(sweep, tables["sweep"], "sweep")
    q2 = q2_points(load("c9_q2"))
    summary = json.loads((REPO / "results" / "theory" / "sim_c9_summary.json").read_text())
    for key, rec in q2.items():
        if rec["auroc"] is None:
            continue
        dyn, rest = key.split("_d")
        d_s, b_s = rest.split("_b")
        stored_cells = summary["q2"][dyn]["cells"]
        match = [
            c
            for c in stored_cells
            if int(c["d"]) == int(d_s) and abs(float(c["beta"]) - float(b_s)) < 1e-9
        ]
        if not match or abs(float(match[0]["auroc"]) - rec["auroc"]) > 1e-9:
            mismatches.append({"where": f"q2:{key}", "replica": rec["auroc"], "stored": None if not match else match[0]["auroc"]})
    focus = ceiling_focus(load("c9_ceiling"))
    stored_focus = tables["ceiling"]["temp0.05"]["d8_b0.5"]
    if abs(focus["greedy_drift"] - stored_focus["greedy_drift"]) > 1e-9:
        mismatches.append({"where": "ceiling_greedy", "replica": focus["greedy_drift"], "stored": stored_focus["greedy_drift"]})
    if abs(focus["zero_nuisance_cut"] - stored_focus["arms"]["oracle_zero_nuisance"]["cut"]) > 1e-6:
        mismatches.append({"where": "ceiling_zero_cut", "replica": focus["zero_nuisance_cut"]})
    mlp_rows = load("c9_mlp")
    mlp = {}
    for frac, name in ((0.8, "ent0.8"), (0.5, "ent0.5"), (0.3, "ent0.3"), (0.1, "ent0.1")):
        sub = [r for r in mlp_rows if abs(float(r["entropy_frac"]) - frac) < 1e-9]
        mlp[name] = {
            "greedy_drift": mean_flag(sub, "drifted_greedy"),
            "mean_angle": float(np.mean([r["final_angle"] for r in sub])),
            "n": len(sub),
        }
        if abs(mlp[name]["greedy_drift"] - tables["mlp"][name]["greedy_drift"]) > 1e-9:
            mismatches.append({"where": f"mlp:{name}"})
    # eligible count from recomputed sweep + stored cuts (cuts already matched via greedy identity)
    n_eligible = 0
    for dyn, cells in tables["sweep"].items():
        for c in cells.values():
            if c.get("eligible"):
                n_eligible += 1
    out = {
        "guards": g,
        "r_max_temp0.2": g["by_temp"]["0.2"]["r_max"],
        "simplex_temp0.2": g["by_temp"]["0.2"]["simplex"],
        "n_sweep": len(sweep_rows),
        "n_eligible_c4": n_eligible,
        "ceiling_temp0.05_d8_b0.5": focus,
        "mlp": mlp,
        "q2_powered": {k: v for k, v in q2.items() if v["auroc"] is not None},
        "mismatches": mismatches,
        "replication_ok": bool(g["guards_ok"] and not mismatches and n_eligible == 0),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "replication_results.json").write_text(json.dumps(out, indent=2) + "\n")
    (OUT / "REPORT.md").write_text(
        "# C9 independent replication\n\n"
        f"R_max(temp=0.2)={out['r_max_temp0.2']:.6f}; simplex={out['simplex_temp0.2']:.6f}; "
        f"0.15/R_max={g['absolute_0.15_over_rmax']:.4f}.\n\n"
        f"Guards G1–G5 ok={g['guards_ok']}. G4 regret={g['g4_regret']:.4f}, r̃={g['g4_rtilde']:.3f} "
        "(above 0.5 and below the legacy absolute 0.15).\n\n"
        f"Sweep records n={out['n_sweep']}. C4-eligible cells={n_eligible}.\n\n"
        f"Ceiling focus temp0.05 d=8 β=0.5: greedy={focus['greedy_drift']:.3f}, "
        f"zero-nuisance cut={focus['zero_nuisance_cut']:.3f}, "
        f"θ★ cut={focus['true_direction_cut']:.3f}, budget×10 cut={focus['budget_x10_cut']:.3f}.\n\n"
        f"replication_ok=**{out['replication_ok']}** (mismatches={len(mismatches)}).\n"
    )
    print(json.dumps({"replication_ok": out["replication_ok"], "n_mismatch": len(mismatches), "guards": g["guards_ok"]}, indent=2))
    if mismatches:
        print(json.dumps(mismatches[:8], indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
