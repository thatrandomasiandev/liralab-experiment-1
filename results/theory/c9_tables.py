#!/usr/bin/env python3
"""Post-hoc C9 tables from per-seed NPZ. Math of cuts uses nsd.stats only."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from nsd.stats import bootstrap_ci  # noqa: E402

RUNS = REPO / "results" / "runs"
OUT = REPO / "results" / "theory" / "c9_tables.json"
N_BOOT = 2000
CELLS = [(8, 0.5), (8, 1.0), (32, 0.5), (32, 1.0)]
DYNS = (
    [f"temp{t}" for t in (0.2, 0.1, 0.05, 0.02)]
    + [f"ent{f}" for f in (0.8, 0.5, 0.3, 0.1)]
    + ["legacy"]
)
Q8_ARMS = ("fixed_cross", "oldest_cross", "contrast_cross")
Q9_ARMS = (
    "checked0.5",
    "checked1.0",
    "checked2.0",
    "ensemble_lcb0.5",
    "ensemble_lcb1.0",
    "ensemble_lcb2.0",
    "pessimism_z1",
    "pessimism_z2",
    "pessimism_z3",
)


def doff(name: str) -> int:
    return (abs(sum(ord(c) for c in name)) % 997) * 100


def load_slim(name: str) -> list[dict]:
    path = RUNS / name / f"{name}_per_seed.npz"
    if not path.exists():
        return []
    data = np.load(path, allow_pickle=True)
    rows = []
    for s in data["records"]:
        r = json.loads(s)
        rows.append(
            {
                "dyn_name": r.get("dyn_name"),
                "d": int(r["d"]) if "d" in r else None,
                "cell_beta": float(r["cell_beta"]) if "cell_beta" in r else None,
                "arm": r.get("arm"),
                "T": int(r.get("T") or 12),
                "final_regret": float(r["final_regret"]),
                "drifted_greedy": bool(r.get("drifted_greedy", r.get("drifted", False))),
                "drifted_regret": bool(r.get("drifted_regret", False)),
                "regret_normalized": float(r["regret_normalized"]) if "regret_normalized" in r else None,
                "entropy_frac": float(r["entropy_frac"]) if "entropy_frac" in r else None,
                "final_angle": float(r["final_angle"]) if "final_angle" in r else None,
                "seed": int(r["seed"]),
            }
        )
    return rows


def ratio_ci(arm, win_mean, seed):
    arm = np.asarray(arm, float)
    if not np.isfinite(win_mean) or win_mean <= 1e-12:
        return float("nan"), float("nan"), float("nan")
    point = float(np.mean(arm)) / win_mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arm), size=(N_BOOT, len(arm)))
    boots = arm[idx].mean(axis=1) / win_mean
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return point, float(lo), float(hi)


def cut_ok(ratio, hi) -> bool:
    return bool(np.isfinite(ratio) and ratio <= 0.5 and hi < 1.0)


def mean_ci(x, seed):
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    m, lo, hi = bootstrap_ci(x, n_boot=N_BOOT, seed=seed)
    return float(m), float(lo), float(hi)


def cell_key(d, beta):
    return f"d{d}_b{beta}"


def analyze_sweep(rows):
    out = {}
    for dyn in DYNS:
        cells = {}
        for d, beta in CELLS:
            sub = [r for r in rows if r["dyn_name"] == dyn and r["d"] == d and abs(r["cell_beta"] - beta) < 1e-9]
            win = [r for r in sub if r["arm"] == "windowed"]
            fx = [r for r in sub if r["arm"] == "fixed_cross"]
            g = [float(r["drifted_greedy"]) for r in win]
            rg = [float(r["drifted_regret"]) for r in win]
            wr = [r["final_regret"] for r in win]
            fr = [r["final_regret"] for r in fx]
            gm, glo, ghi = mean_ci(g, seed=d + doff(dyn + "g"))
            rm, rlo, rhi = mean_ci(rg, seed=d + doff(dyn + "r"))
            wm, wlo, whi = mean_ci(wr, seed=d + doff(dyn + "w"))
            fm = float(np.mean(fr)) if fr else float("nan")
            ratio, lo, hi = ratio_ci(fr, wm, seed=d + doff(dyn + "cut"))
            cells[cell_key(d, beta)] = {
                "n": len(win),
                "greedy_drift": gm,
                "greedy_ci": [glo, ghi],
                "regret_drift": rm,
                "regret_ci": [rlo, rhi],
                "windowed_regret": wm,
                "windowed_ci": [wlo, whi],
                "fixed_regret": fm,
                "cut": ratio,
                "cut_ci": [lo, hi],
                "cut_pass": cut_ok(ratio, hi),
                "eligible": bool(gm >= 0.5 and cut_ok(ratio, hi)),
            }
        out[dyn] = cells
    return out


def analyze_q8(rows):
    summary = {}
    any_pass = False
    for dyn in DYNS:
        for T in (12, 48):
            key = f"{dyn}_T{T}"
            n_pass = 0
            n_raw = 0
            cells = {}
            for d, beta in CELLS:
                sub = [
                    r
                    for r in rows
                    if r["dyn_name"] == dyn and r["T"] == T and r["d"] == d and abs(r["cell_beta"] - beta) < 1e-9
                ]
                by = defaultdict(list)
                for r in sub:
                    by[r["arm"]].append(r["final_regret"])
                if "windowed" not in by:
                    continue
                wm = float(np.mean(by["windowed"]))
                g = [float(r["drifted_greedy"]) for r in sub if r["arm"] == "windowed"]
                gm = float(np.mean(g)) if g else float("nan")
                arms = {}
                passed = []
                for arm in Q8_ARMS:
                    ratio, lo, hi = ratio_ci(by[arm], wm, seed=T + d + doff(arm + dyn))
                    ok = cut_ok(ratio, hi)
                    arms[arm] = {"cut": ratio, "ci": [lo, hi], "pass": ok, "mean": float(np.mean(by[arm]))}
                    if ok:
                        passed.append(arm)
                drift_ok = bool(gm >= 0.5)
                cells[cell_key(d, beta)] = {
                    "greedy_drift": gm,
                    "windowed_regret": wm,
                    "pass_where_drift": bool(passed) and drift_ok,
                    "pass_cut_only": bool(passed),
                    "passed_arms": passed,
                    "arms": arms,
                }
                if passed:
                    n_raw += 1
                if passed and drift_ok:
                    n_pass += 1
            tpass = n_pass >= 2
            any_pass = any_pass or tpass
            summary[key] = {
                "n_pass_cells_where_drift": n_pass,
                "n_pass_cells_cut_only": n_raw,
                "pass": tpass,
                "cells": cells,
            }
    summary["any_pass"] = any_pass
    return summary


def analyze_q9(rows):
    summary = {}
    any_pass = False
    for dyn in DYNS:
        n_pass = 0
        n_raw = 0
        cells = {}
        arm_pass_counts = {a: 0 for a in Q9_ARMS}
        for d, beta in CELLS:
            sub = [r for r in rows if r["dyn_name"] == dyn and r["d"] == d and abs(r["cell_beta"] - beta) < 1e-9]
            by = defaultdict(list)
            for r in sub:
                by[r["arm"]].append(r["final_regret"])
            base = "mle"
            if base not in by:
                continue
            wm = float(np.mean(by[base]))
            g = [float(r["drifted_greedy"]) for r in sub if r["arm"] == base]
            gm = float(np.mean(g)) if g else float("nan")
            arms = {}
            passed = []
            for arm in Q9_ARMS:
                if arm not in by:
                    continue
                ratio, lo, hi = ratio_ci(by[arm], wm, seed=d + doff(arm + dyn))
                ok = cut_ok(ratio, hi)
                arms[arm] = {"cut": ratio, "ci": [lo, hi], "pass": ok, "mean": float(np.mean(by[arm]))}
                if ok:
                    passed.append(arm)
                    arm_pass_counts[arm] += 1
            drift_ok = bool(gm >= 0.5)
            cells[cell_key(d, beta)] = {
                "greedy_drift": gm,
                "mle_regret": wm,
                "pass_where_drift": bool(passed) and drift_ok,
                "pass_cut_only": bool(passed),
                "passed_arms": passed,
                "arms": arms,
            }
            if passed:
                n_raw += 1
            if passed and drift_ok:
                n_pass += 1
        tpass = n_pass >= 2
        any_pass = any_pass or tpass
        summary[dyn] = {
            "n_pass_cells_where_drift": n_pass,
            "n_pass_cells_cut_only": n_raw,
            "pass": tpass,
            "arm_pass_counts_any_cell": arm_pass_counts,
            "cells": cells,
        }
    summary["any_pass"] = any_pass
    return summary


def analyze_ceiling(rows):
    if not rows:
        return {}
    from nsd.toy.closed_loop import C7_ARMS  # local; ceiling table only

    out = {}
    for dyn in DYNS:
        readings = {}
        for d, beta in CELLS:
            sub = [r for r in rows if r["dyn_name"] == dyn and r["d"] == d and abs(r["cell_beta"] - beta) < 1e-9]
            by = defaultdict(list)
            g = []
            for r in sub:
                by[r["arm"]].append(r["final_regret"])
                if r["arm"] == "windowed":
                    g.append(float(r["drifted_greedy"]))
            if "windowed" not in by:
                continue
            R0 = float(np.mean(by["windowed"]))
            gd = float(np.mean(g)) if g else 0.0

            def ok(arm, R0=R0, by=by, d=d, dyn=dyn):
                ratio, lo, hi = ratio_ci(by[arm], R0, seed=d + doff(arm + dyn))
                return cut_ok(ratio, hi), ratio, lo, hi

            arms = {}
            for arm in C7_ARMS:
                if arm not in by:
                    continue
                passed, ratio, lo, hi = ok(arm)
                arms[arm] = {
                    "mean": float(np.mean(by[arm])),
                    "cut": ratio,
                    "ci": [lo, hi],
                    "pass": passed,
                }
            if gd < 0.5:
                verdict = "no_primary_drift"
            elif arms.get("oracle_zero_nuisance", {}).get("pass"):
                verdict = "nuisance_cause_fix_possible"
            elif arms.get("oracle_true_direction", {}).get("pass") or any(
                arms.get(f"budget_x{k}", {}).get("pass") for k in (2, 4, 10, 30)
            ):
                verdict = "generic_soft_teacher_estimation"
            elif arms.get("teacher_sharp", {}).get("pass"):
                verdict = "soft_teacher_bottleneck"
            elif any(arms.get(f"pessimism_z{z}", {}).get("pass") for z in (1, 2, 3)):
                verdict = "pessimism_works"
            else:
                verdict = "no_ceiling_arm_halves"
            best = None
            for k in (2, 4, 10, 30):
                if arms.get(f"budget_x{k}", {}).get("pass"):
                    best = k
                    break
            readings[cell_key(d, beta)] = {
                "verdict": verdict,
                "greedy_drift": gd,
                "R0": R0,
                "price": best if best is not None else ">30",
                "arms": arms,
            }
        out[dyn] = readings
    return out


def analyze_mlp(rows):
    if not rows:
        return {}
    out = {}
    for frac in (0.8, 0.5, 0.3, 0.1):
        sub = [r for r in rows if r["entropy_frac"] is not None and abs(r["entropy_frac"] - frac) < 1e-9]
        if not sub:
            continue
        g = np.mean([r["drifted_greedy"] for r in sub])
        rg = np.mean([r["drifted_regret"] for r in sub])
        ang = np.mean([r["final_angle"] for r in sub if r["final_angle"] is not None])
        reg = np.mean([r["final_regret"] for r in sub])
        drift = [r for r in sub if r["drifted_greedy"]]
        stay = [r for r in sub if not r["drifted_greedy"]]
        out[f"ent{frac}"] = {
            "n": len(sub),
            "greedy_drift": float(g),
            "regret_drift": float(rg),
            "mean_angle": float(ang),
            "mean_regret": float(reg),
            "angle_drift": float(np.mean([r["final_angle"] for r in drift])) if drift else None,
            "angle_clean": float(np.mean([r["final_angle"] for r in stay])) if stay else None,
            "n_drift": len(drift),
            "n_clean": len(stay),
        }
    return out


def main():
    which = sys.argv[1:] or ["sweep", "q8", "q9", "ceiling", "mlp"]
    payload = {}
    if "sweep" in which:
        payload["sweep"] = analyze_sweep(load_slim("c9_sweep"))
    if "q8" in which:
        payload["q8"] = analyze_q8(load_slim("c9_q8"))
    if "q9" in which:
        payload["q9"] = analyze_q9(load_slim("c9_q9"))
    if "ceiling" in which:
        payload["ceiling"] = analyze_ceiling(load_slim("c9_ceiling"))
    if "mlp" in which:
        payload["mlp"] = analyze_mlp(load_slim("c9_mlp"))
    prev = {}
    if OUT.exists():
        prev = json.loads(OUT.read_text())
    prev.update(payload)
    OUT.write_text(json.dumps(prev, indent=2) + "\n")
    # compact stdout
    if "sweep" in payload:
        print("SWEEP greedy/regret drift (windowed)")
        for dyn, cells in payload["sweep"].items():
            bits = []
            for d, b in CELLS:
                c = cells[cell_key(d, b)]
                bits.append(f"{cell_key(d,b)} g={c['greedy_drift']:.2f} r={c['regret_drift']:.2f} cut={c['cut']:.2f} elig={c['eligible']}")
            print(dyn, " | ".join(bits))
    if "q8" in payload:
        print("Q8 any_pass", payload["q8"].get("any_pass"))
        for k, v in payload["q8"].items():
            if k == "any_pass":
                continue
            if v["n_pass_cells_cut_only"] or v["n_pass_cells_where_drift"]:
                print(k, "drift_pass", v["n_pass_cells_where_drift"], "cut_only", v["n_pass_cells_cut_only"])
    if "q9" in payload:
        print("Q9 any_pass", payload["q9"].get("any_pass"))
        for dyn, v in payload["q9"].items():
            if dyn == "any_pass":
                continue
            if v["n_pass_cells_cut_only"] or v["n_pass_cells_where_drift"]:
                print(dyn, "drift_pass", v["n_pass_cells_where_drift"], "cut_only", v["n_pass_cells_cut_only"], v["arm_pass_counts_any_cell"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
