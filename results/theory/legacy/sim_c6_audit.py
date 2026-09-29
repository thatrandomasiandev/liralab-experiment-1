#!/usr/bin/env python3
"""
C6 numerics audit: re-run C2–C5 toy cells with fit_bt_exact (converged SUM-NLL).
Prereg: C6_AUDIT_PLAN.md. Compares to c6_original_baselines/*.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

import sim_c3
import sim_c4
import sim_c5
import sim_separation as sep
from sim_separation import (
    N_SEEDS,
    RNG_MASTER,
    bootstrap_ci,
    fit_bt_exact,
    run_closed_loop_2d,
)

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BASE = ROOT / "c6_original_baselines"
OUT = ROOT / "sim_c6_audit_summary.json"
AUDIT_MD = ROOT / "C6_AUDIT.md"

PRIOR = 1.0
REGRET_FIRE = 0.5 * sep.ALPHA


def load_orig(name: str) -> dict:
    return json.loads((BASE / name).read_text())


def boot_frac(flags: List[bool], seed: int = 0):
    x = np.asarray(flags, dtype=float)
    m, lo, hi = bootstrap_ci(x, seed=seed)
    return {"drift_frac": float(np.mean(x)), "ci_lo": float(lo), "ci_hi": float(hi), "n": len(x)}


def verdict_tag(orig_v: str, new_v: str, *, soft_note: Optional[str] = None) -> str:
    """SURVIVES / REVERSED / CHANGED per C6_AUDIT_PLAN."""
    o = (orig_v or "").upper()
    n = (new_v or "").upper()
    if o == n:
        return "SURVIVES"
    # descriptive always-pass stays
    if "DESCRIPTIVE" in o and "DESCRIPTIVE" in n:
        return "SURVIVES"
    # binary flip
    passish = {"PASS", "PASS_DESCRIPTIVE", "DELIVERABLE_PASS", "TRUE"}
    failish = {"FAIL", "FALSE", "STOP"}
    o_p = any(p in o for p in passish) and "FAIL" not in o
    n_p = any(p in n for p in passish) and "FAIL" not in n
    o_f = any(f in o for f in failish) or o == "FAIL"
    n_f = any(f in n for f in failish) or n == "FAIL"
    if (o_p and n_f) or (o_f and n_p):
        return "REVERSED"
    if soft_note:
        return "CHANGED"
    return "CHANGED"


# ---------------------------------------------------------------------------
# R1 — C2 closed loop BT β=0.8
# ---------------------------------------------------------------------------
def run_r1(seeds: List[int]) -> dict:
    print("=== R1 C2 closed loop ===", flush=True)
    th0 = np.array([1.0, 0.8])
    out = {}
    for cond in ["windowed", "cross_random", "steer"]:
        runs = [
            run_closed_loop_2d(
                s + 1000 * (hash(f"loop/bt_eps0.0/beta_high/{cond}") % 1000) + i,
                cond,
                "bt",
                0.0,
                th0,
            )
            for i, s in enumerate(seeds)
        ]
        frac = float(np.mean([r.drifted for r in runs]))
        reg = bootstrap_ci(np.array([r.final_regret for r in runs]), seed=3)
        out[cond] = {
            "drift_frac": frac,
            "regret": dict(zip(["mean", "ci_lo", "ci_hi"], reg)),
            "n": N_SEEDS,
        }
        print(
            f"R1 {cond}: drift_frac={frac:.3f} regret={reg[0]:.3f}[{reg[1]:.3f},{reg[2]:.3f}]",
            flush=True,
        )
    # qualitative: windowed drifts more than cross/steer
    out["windowed_drifts"] = out["windowed"]["drift_frac"] >= 0.5
    out["cross_low"] = out["cross_random"]["drift_frac"] < 0.5
    out["steer_low"] = out["steer"]["drift_frac"] < 0.5
    return out


def sens_r1_windowed(seeds: List[int], pi0: float) -> dict:
    """Sensitivity: R1 windowed at alternate prior_precision (monkeypatch)."""
    import sim_separation as S

    old = S.fit_bt_mle

    def _fit(deltas, labels, theta0, n_steps=80, lr=0.25, prior_precision=pi0):
        th, _ = fit_bt_exact(deltas, labels, theta0=theta0, prior_precision=pi0)
        return th

    S.fit_bt_mle = _fit  # type: ignore
    try:
        th0 = np.array([1.0, 0.8])
        runs = [
            run_closed_loop_2d(s + 1000 * 7 + i, "windowed", "bt", 0.0, th0)
            for i, s in enumerate(seeds)
        ]
        return boot_frac([r.drifted for r in runs], seed=21)
    finally:
        S.fit_bt_mle = old  # type: ignore


# ---------------------------------------------------------------------------
# R2 — C3 H1 teacher sweep
# ---------------------------------------------------------------------------
def run_r2(seeds: List[int]) -> dict:
    print("=== R2 C3 H1 ===", flush=True)
    th0 = np.array([1.0, 0.8])
    h1: Dict[str, Any] = {}
    for beta in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, float("inf")]:
        key = f"bt_beta_{'inf' if not np.isfinite(beta) else beta}"
        runs = [
            sim_c3.run_loop_2d(
                s + 100 + i,
                kind="bt",
                bt_beta=beta,
                theta_init=th0,
                eta=1.0,
                schedule="windowed",
            )
            for i, s in enumerate(seeds)
        ]
        h1[key] = boot_frac([r["drifted"] for r in runs], seed=11)
        print(f"H1 {key}: {h1[key]['drift_frac']:.3f}", flush=True)

    for eps in [0.0, 0.1, 0.2, 0.3]:
        key = f"mistake_eps_{eps}"
        runs = [
            sim_c3.run_loop_2d(
                s + 200 + i,
                kind="mistake",
                eps_mistake=eps,
                theta_init=th0,
                eta=1.0,
                schedule="windowed",
            )
            for i, s in enumerate(seeds)
        ]
        h1[key] = boot_frac([r["drifted"] for r in runs], seed=12)
        print(f"H1 {key}: {h1[key]['drift_frac']:.3f}", flush=True)

    for tau in [0.05, 0.15, 0.30]:
        key = f"equal_tau_{tau}"
        runs = [
            sim_c3.run_loop_2d(
                s + 300 + i,
                kind="equal",
                equal_thresh=tau,
                theta_init=th0,
                eta=1.0,
                schedule="windowed",
            )
            for i, s in enumerate(seeds)
        ]
        h1[key] = boot_frac([r["drifted"] for r in runs], seed=13)

    bt_order = [
        "bt_beta_inf",
        "bt_beta_8.0",
        "bt_beta_4.0",
        "bt_beta_2.0",
        "bt_beta_1.0",
        "bt_beta_0.5",
        "bt_beta_0.25",
    ]
    bt_fracs = [h1[k]["drift_frac"] for k in bt_order]
    mono_ok = all(bt_fracs[i + 1] + 0.05 >= bt_fracs[i] for i in range(len(bt_fracs) - 1))
    h1["pass_bt_monotonic_as_beta_decreases"] = bool(mono_ok)
    h1["bt_fracs_ordered_hard_to_soft"] = dict(zip(bt_order, bt_fracs))
    h1["verdict"] = "PASS" if mono_ok else "FAIL"
    # soft>hard qualitative
    soft = h1["bt_beta_0.5"]["drift_frac"]
    hard = h1["bt_beta_inf"]["drift_frac"]
    h1["soft_drifts_more_than_hard"] = bool(soft > hard + 0.05)
    print(f"H1 PASS={mono_ok} soft={soft:.3f} hard={hard:.3f}", flush=True)
    return h1


# ---------------------------------------------------------------------------
# R3 — C4 Q5 selection table
# ---------------------------------------------------------------------------
def run_r3(seeds: List[int]) -> dict:
    print("=== R3 C4 Q5 selection ===", flush=True)
    selection = {}
    eligible = []
    for d in [8, 32]:
        for beta in [0.5, 1.0, 2.0, 4.0]:
            win_rows = [
                sim_c4.run_hd(
                    s + 10 * d + int(100 * beta) + i, d, bt_beta=beta, schedule="windowed", eta=0.2
                )
                for i, s in enumerate(seeds)
            ]
            fx_rows = [
                sim_c4.run_hd(
                    s + 20 * d + int(100 * beta) + i,
                    d,
                    bt_beta=beta,
                    schedule="fixed_cross",
                    eta=0.2,
                )
                for i, s in enumerate(seeds)
            ]
            w_reg = float(np.mean([r["final_regret"] for r in win_rows]))
            f_reg = float(np.mean([r["final_regret"] for r in fx_rows]))
            w_df = float(np.mean([r["drifted"] for r in win_rows]))
            cut_ok = f_reg <= 0.5 * w_reg if w_reg > 1e-9 else False
            drift_ok = w_df >= 0.5
            ok = bool(drift_ok and cut_ok)
            key = f"d{d}_beta{beta}"
            selection[key] = {
                "windowed_drift_frac": w_df,
                "windowed_regret": w_reg,
                "fixed_cross_regret": f_reg,
                "cut_ratio": f_reg / w_reg if w_reg > 1e-9 else float("nan"),
                "eligible": ok,
            }
            print(
                f"  {key}: drift={w_df:.2f} cut={selection[key]['cut_ratio']:.2f} elig={ok}",
                flush=True,
            )
            if ok:
                eligible.append(key)
    return {
        "selection": selection,
        "n_eligible": len(eligible),
        "eligible": eligible,
        "verdict": "PASS" if eligible else "FAIL",
    }


# ---------------------------------------------------------------------------
# R4 — Q7 MLP+Mistake + Q11
# ---------------------------------------------------------------------------
def run_r4(seeds: List[int]) -> dict:
    print("=== R4 Q7 / Q11 MLP ===", flush=True)
    # Q7: mistake eps 0.2 mlp vs base (core contrast)
    q7 = {}
    for cname, mlp, rel, off in [
        ("base", False, False, False),
        ("mlp", True, False, False),
        ("mlp_relabel", True, True, False),
        ("mlp_offpolicy", True, False, True),
    ]:
        runs = [
            sim_c4.run_2d_q7(
                s + 7000 + i,
                use_mlp=mlp,
                use_relabel=rel,
                use_offpolicy=off,
                teacher="mistake",
                eps_mistake=0.2,
            )
            for i, s in enumerate(seeds)
        ]
        cell = boot_frac([r["drifted"] for r in runs], seed=30)
        plateaus = [r.get("mlp_loss_plateau") for r in runs if r.get("mlp_loss_plateau")]
        if plateaus:
            cell["mean_final_loss"] = float(np.mean([p["final_loss"] for p in plateaus]))
            cell["mean_grad_norm"] = float(np.mean([p["grad_norm"] for p in plateaus]))
            cell["mean_n_iter"] = float(np.mean([p["n_iter"] for p in plateaus]))
        q7[cname] = cell
        print(f"Q7 mistake0.2 {cname}: drift={cell['drift_frac']:.3f}", flush=True)

    q7["mlp_restores_drift"] = bool(
        q7["mlp"]["drift_frac"] >= 0.25 and q7["base"]["drift_frac"] < 0.25
    )
    q7["verdict"] = "PASS_DESCRIPTIVE"

    # Q11
    rows = [sim_c5.run_mlp_q11(s + i) for i, s in enumerate(seeds)]
    drifted = [r for r in rows if r["drifted"]]
    nodrift = [r for r in rows if not r["drifted"]]
    ang_d = np.array([r["final_angle"] for r in drifted]) if drifted else np.array([np.nan])
    ang_n = np.array([r["final_angle"] for r in nodrift]) if nodrift else np.array([np.nan])
    plateaus = [r["mlp_loss_plateau"] for r in rows]
    q11 = {
        "drift_frac": float(np.mean([r["drifted"] for r in rows])),
        "n_drift": len(drifted),
        "n_nodrift": len(nodrift),
        "angle_drift": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(ang_d, seed=40))),
        "angle_nodrift": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(ang_n, seed=41))),
        "mlp_loss_plateau": {
            "mean_final_loss": float(np.mean([p["final_loss"] for p in plateaus])),
            "mean_grad_norm": float(np.mean([p["grad_norm"] for p in plateaus])),
        },
        "verdict": "PASS_DESCRIPTIVE",
    }
    print(
        f"Q11 drift_frac={q11['drift_frac']:.3f} ang_d={q11['angle_drift']['mean']:.3e}",
        flush=True,
    )
    return {"q7": q7, "q11": q11}


# ---------------------------------------------------------------------------
# R5 Q8 / R6 Q9 / R7 Q10 — reuse sim_c5 helpers
# ---------------------------------------------------------------------------
def run_r5(seeds: List[int]) -> dict:
    print("=== R5 C5 Q8 ===", flush=True)
    arms = ["windowed", "fixed_cross", "oldest_cross", "contrast_cross"]
    q8: Dict[str, Any] = {"T12": {}, "T48": {}}
    for T, tag in [(12, "T12"), (48, "T48")]:
        pass_cells = []
        for d, beta in sim_c5.DRIFT_CELLS:
            cell_key = f"d{d}_beta{beta}"
            rows = {a: [] for a in arms}
            for i, s in enumerate(seeds):
                for a in arms:
                    rows[a].append(
                        sim_c5.run_hd(
                            s + 1000 * T + 17 * d + int(100 * beta) + i + 3 * arms.index(a),
                            d,
                            bt_beta=beta,
                            schedule=a,
                            n_rounds=T,
                            policy_mode="mle",
                        )
                    )
            win = np.array([r["final_regret"] for r in rows["windowed"]])
            cell: Dict[str, Any] = {
                "windowed_regret": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(win, seed=1))),
                "windowed_drift_frac": float(np.mean([r["drifted"] for r in rows["windowed"]])),
            }
            cell_pass = []
            for a in arms[1:]:
                ar = np.array([r["final_regret"] for r in rows[a]])
                ratio, lo, hi, ok = sim_c5.cut_stats(ar, win, seed=2 + hash(a) % 100)
                cell[a] = {
                    "regret": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(ar, seed=3))),
                    "cut_ratio": {"mean": ratio, "ci_lo": lo, "ci_hi": hi},
                    "pass_cut": ok,
                }
                print(
                    f"Q8 {tag} {cell_key} {a}: ratio={ratio:.3f}[{lo:.3f},{hi:.3f}] pass={ok}",
                    flush=True,
                )
                if ok:
                    cell_pass.append(a)
            cell["pass_arms"] = cell_pass
            cell["pass_cell"] = bool(cell_pass)
            q8[tag][cell_key] = cell
            if cell["pass_cell"]:
                pass_cells.append(cell_key)
        q8[tag]["n_pass_cells"] = len(pass_cells)
        q8[tag]["pass"] = bool(len(pass_cells) >= 2)
        print(f"Q8 {tag} PASS={q8[tag]['pass']}", flush=True)
    q8["verdict"] = "PASS" if (q8["T12"]["pass"] or q8["T48"]["pass"]) else "FAIL"
    return q8


def run_r6(seeds: List[int]) -> dict:
    print("=== R6 C5 Q9 ===", flush=True)
    # Focus T12 λ=1.0 (representative) + check any λ/T for PASS per plan
    q9: Dict[str, Any] = {}
    any_pass = False
    best = None
    for T, tag in [(12, "T12"), (48, "T48")]:
        q9[tag] = {"lambdas": {}}
        win_cache = {}
        for d, beta in sim_c5.DRIFT_CELLS:
            ck = f"d{d}_beta{beta}"
            win_cache[ck] = np.array(
                [
                    sim_c5.run_hd(
                        s + 2000 * T + 19 * d + int(100 * beta) + i,
                        d,
                        bt_beta=beta,
                        schedule="windowed",
                        n_rounds=T,
                    )["final_regret"]
                    for i, s in enumerate(seeds)
                ]
            )
        for lam in sim_c5.LAMBDAS:
            n_cut = 0
            cells = {}
            for d, beta in sim_c5.DRIFT_CELLS:
                ck = f"d{d}_beta{beta}"
                chk = np.array(
                    [
                        sim_c5.run_hd(
                            s + 3000 * T + 23 * d + int(100 * beta) + i + int(10 * lam),
                            d,
                            bt_beta=beta,
                            schedule="windowed",
                            n_rounds=T,
                            policy_mode="checked",
                            lam=lam,
                        )["final_regret"]
                        for i, s in enumerate(seeds)
                    ]
                )
                ens = np.array(
                    [
                        sim_c5.run_hd(
                            s + 4000 * T + 29 * d + int(100 * beta) + i + int(10 * lam),
                            d,
                            bt_beta=beta,
                            schedule="windowed",
                            n_rounds=T,
                            policy_mode="ensemble_lcb",
                            lam=lam,
                        )["final_regret"]
                        for i, s in enumerate(seeds)
                    ]
                )
                # plan: cut vs windowed for either arm
                ratio_c, lo_c, hi_c, ok_c = sim_c5.cut_stats(chk, win_cache[ck], seed=5)
                ratio_e, lo_e, hi_e, ok_e = sim_c5.cut_stats(ens, win_cache[ck], seed=6)
                cells[ck] = {
                    "windowed": float(win_cache[ck].mean()),
                    "checked_reward": float(chk.mean()),
                    "ensemble_lcb": float(ens.mean()),
                    "cut_checked": {"mean": ratio_c, "ci_lo": lo_c, "ci_hi": hi_c, "pass": ok_c},
                    "cut_ensemble": {"mean": ratio_e, "ci_lo": lo_e, "ci_hi": hi_e, "pass": ok_e},
                }
                if ok_c or ok_e:
                    n_cut += 1
                print(
                    f"Q9 {tag} λ={lam} {ck}: chk_cut={ratio_c:.3f} ens_cut={ratio_e:.3f}",
                    flush=True,
                )
            # no-drift cost: β=inf
            cost_ok = True
            for d in [8, 32]:
                wnd = float(
                    np.mean(
                        [
                            sim_c5.run_hd(
                                s + 5000 + d + i, d, bt_beta=float("inf"), schedule="windowed", n_rounds=T
                            )["final_regret"]
                            for i, s in enumerate(seeds)
                        ]
                    )
                )
                cnd = float(
                    np.mean(
                        [
                            sim_c5.run_hd(
                                s + 5100 + d + i,
                                d,
                                bt_beta=float("inf"),
                                schedule="windowed",
                                n_rounds=T,
                                policy_mode="checked",
                                lam=lam,
                            )["final_regret"]
                            for i, s in enumerate(seeds)
                        ]
                    )
                )
                if cnd > wnd + 0.05:
                    cost_ok = False
            lam_pass = bool(n_cut >= 2 and cost_ok)
            q9[tag]["lambdas"][str(lam)] = {
                "n_cut_cells": n_cut,
                "cost_ok": cost_ok,
                "pass": lam_pass,
                "cells": cells,
            }
            if lam_pass:
                any_pass = True
                best = f"{tag} λ={lam}"
            print(f"Q9 {tag} λ={lam} PASS={lam_pass} n_cut={n_cut}", flush=True)
    q9["verdict"] = "PASS" if any_pass else "FAIL"
    q9["best"] = best
    return q9


def run_r7(seeds: List[int]) -> dict:
    print("=== R7 C5 Q10 ===", flush=True)
    pos = {"kappa": [], "kappa_abs": [], "kappa_gated": []}
    neg = {"kappa": [], "kappa_abs": [], "kappa_gated": []}
    for d, beta in sim_c5.DRIFT_CELLS:
        for i, s in enumerate(seeds):
            row = sim_c5.run_hd(
                s + 30000 + d + int(100 * beta) + i,
                d,
                bt_beta=beta,
                schedule="windowed",
                n_rounds=12,
                record_kappa=True,
            )
            pos["kappa"].append(sim_c5.max_before_regret(row["kappa_traj"], row["regret_traj"]))
            pos["kappa_abs"].append(
                sim_c5.max_before_regret(row["kappa_abs_traj"], row["regret_traj"])
            )
            pos["kappa_gated"].append(
                sim_c5.max_before_regret(
                    row["kappa_gated_traj"], row["regret_traj"], use_nan_as_zero=True
                )
            )
    for d in [8, 32]:
        for i, s in enumerate(seeds):
            row_n = sim_c5.run_hd(
                s + 31000 + d + i,
                d,
                bt_beta=float("inf"),
                schedule="windowed",
                n_rounds=12,
                record_kappa=True,
            )
            neg["kappa"].append(
                sim_c5.max_before_regret(row_n["kappa_traj"], row_n["regret_traj"])
            )
            neg["kappa_abs"].append(
                sim_c5.max_before_regret(row_n["kappa_abs_traj"], row_n["regret_traj"])
            )
            neg["kappa_gated"].append(
                sim_c5.max_before_regret(
                    row_n["kappa_gated_traj"], row_n["regret_traj"], use_nan_as_zero=True
                )
            )

    auroc = {}
    any_pass = False
    for name in ["kappa", "kappa_abs", "kappa_gated"]:
        a, lo, hi = sim_c5.bootstrap_auroc(np.array(pos[name]), np.array(neg[name]), seed=40)
        ok = bool(np.isfinite(a) and a >= 0.8 and lo > 0.5)
        auroc[name] = {"mean": a, "ci_lo": lo, "ci_hi": hi, "pass": ok}
        print(f"Q10 AUROC {name}: {a:.3f}[{lo:.3f},{hi:.3f}] pass={ok}", flush=True)
        if ok:
            any_pass = True
    return {"auroc": auroc, "verdict": "PASS" if any_pass else "FAIL"}


# ---------------------------------------------------------------------------
# Compare + write audit
# ---------------------------------------------------------------------------
def build_audit(results: dict) -> dict:
    orig_sep = load_orig("sim_separation_summary.json")
    orig_c3 = load_orig("sim_c3_summary.json")
    orig_c4 = load_orig("sim_c4_summary.json")
    orig_c5 = load_orig("sim_c5_summary.json")

    rows = []

    # R1
    o_w = orig_sep["closed_loop"]["loop/bt_eps0.0/beta_high/windowed"]
    o_c = orig_sep["closed_loop"]["loop/bt_eps0.0/beta_high/cross_random"]
    o_s = orig_sep["closed_loop"]["loop/bt_eps0.0/beta_high/steer"]
    r1 = results["r1"]
    orig_claim = (
        f"windowed drift={o_w['drift_frac']:.2f}; cross={o_c['drift_frac']:.2f}; "
        f"steer={o_s['drift_frac']:.2f} (windowed drifts)"
    )
    new_claim = (
        f"windowed drift={r1['windowed']['drift_frac']:.2f}; "
        f"cross={r1['cross_random']['drift_frac']:.2f}; "
        f"steer={r1['steer']['drift_frac']:.2f}"
    )
    orig_v = "windowed_drifts" if o_w["drift_frac"] >= 0.5 else "no_windowed_drift"
    new_v = "windowed_drifts" if r1["windowed"]["drift_frac"] >= 0.5 else "no_windowed_drift"
    tag = verdict_tag(orig_v, new_v)
    if tag == "SURVIVES" and abs(o_w["drift_frac"] - r1["windowed"]["drift_frac"]) > 0.2:
        tag = "CHANGED"
    rows.append(
        {
            "result": "R1 C2 closed-loop BT β=0.8",
            "original_verdict": orig_claim,
            "converged_verdict": new_claim,
            "tag": tag,
            "numbers": {
                "orig_windowed_drift": o_w["drift_frac"],
                "new_windowed_drift": r1["windowed"]["drift_frac"],
                "new_windowed_regret": r1["windowed"]["regret"],
            },
        }
    )

    # R2 H1
    oh = orig_c3["h1"]
    nh = results["r2"]
    orig_v = "PASS" if oh["pass_bt_monotonic_as_beta_decreases"] else "FAIL"
    new_v = nh["verdict"]
    tag = verdict_tag(orig_v, new_v)
    # also check soft>hard qualitative
    if oh.get("bt_beta_0.5", {}).get("drift_frac", 0) > 0.5 and nh["bt_beta_0.5"]["drift_frac"] < 0.25:
        tag = "REVERSED" if new_v == "FAIL" or not nh.get("soft_drifts_more_than_hard") else "CHANGED"
    if orig_v == "PASS" and new_v == "PASS" and not nh.get("soft_drifts_more_than_hard"):
        tag = "CHANGED"
    rows.append(
        {
            "result": "R2 C3 H1 teacher sweep",
            "original_verdict": f"{orig_v}; soft BT drifts (β=0.5→{oh['bt_beta_0.5']['drift_frac']:.2f})",
            "converged_verdict": (
                f"{new_v}; β=0.5→{nh['bt_beta_0.5']['drift_frac']:.2f} "
                f"[{nh['bt_beta_0.5']['ci_lo']:.2f},{nh['bt_beta_0.5']['ci_hi']:.2f}]; "
                f"inf→{nh['bt_beta_inf']['drift_frac']:.2f}; "
                f"mistake0.2→{nh['mistake_eps_0.2']['drift_frac']:.2f}"
            ),
            "tag": tag,
            "numbers": {
                "bt_fracs": nh["bt_fracs_ordered_hard_to_soft"],
                "mono": nh["pass_bt_monotonic_as_beta_decreases"],
            },
        }
    )

    # R3 Q5
    oq5 = "FAIL" if not orig_c4.get("q5", {}).get("pass") else "PASS"
    nq5 = results["r3"]["verdict"]
    rows.append(
        {
            "result": "R3 C4 Q5 selection (windowed vs fixed_cross)",
            "original_verdict": f"{oq5}; no eligible (β,d)",
            "converged_verdict": f"{nq5}; n_eligible={results['r3']['n_eligible']} {results['r3']['eligible']}",
            "tag": verdict_tag(oq5, nq5),
            "numbers": results["r3"]["selection"],
        }
    )

    # R4 Q7/Q11
    o_mlp = True  # orig Q7_mistake_drifts
    n_mlp = results["r4"]["q7"]["mlp_restores_drift"]
    tag = "SURVIVES" if o_mlp == n_mlp else ("REVERSED" if o_mlp and not n_mlp else "CHANGED")
    # check magnitude change
    o_mlp_frac = orig_c4["q7"]["cells"].get("mistake_eps0.2_beta0.0_mlp", {}).get("drift_frac")
    if o_mlp_frac is None:
        # find any mlp mistake 0.2
        for k, v in orig_c4["q7"]["cells"].items():
            if "mistake_eps0.2" in k and v.get("combo") == "mlp":
                o_mlp_frac = v["drift_frac"]
                break
    rows.append(
        {
            "result": "R4 C4 Q7 MLP+Mistake drift",
            "original_verdict": f"PASS_DESCRIPTIVE; mlp drift≈{o_mlp_frac}",
            "converged_verdict": (
                f"PASS_DESCRIPTIVE; mlp={results['r4']['q7']['mlp']['drift_frac']:.3f} "
                f"[{results['r4']['q7']['mlp']['ci_lo']:.3f},{results['r4']['q7']['mlp']['ci_hi']:.3f}]; "
                f"base={results['r4']['q7']['base']['drift_frac']:.3f}; "
                f"restores={n_mlp}; "
                f"loss_plateau≈{results['r4']['q7']['mlp'].get('mean_final_loss')}"
            ),
            "tag": tag
            if abs((o_mlp_frac or 0) - results["r4"]["q7"]["mlp"]["drift_frac"]) < 0.25
            else "CHANGED",
            "numbers": results["r4"]["q7"],
        }
    )
    rows.append(
        {
            "result": "R4 C5 Q11 MLP angles",
            "original_verdict": (
                f"PASS_DESCRIPTIVE; drift_frac={orig_c5['q11']['drift_frac']:.3f}; "
                f"angle≈0"
            ),
            "converged_verdict": (
                f"PASS_DESCRIPTIVE; drift_frac={results['r4']['q11']['drift_frac']:.3f}; "
                f"ang_drift={results['r4']['q11']['angle_drift']['mean']:.3e}; "
                f"loss_plateau={results['r4']['q11']['mlp_loss_plateau']}"
            ),
            "tag": "SURVIVES"
            if abs(orig_c5["q11"]["drift_frac"] - results["r4"]["q11"]["drift_frac"]) < 0.25
            else "CHANGED",
            "numbers": results["r4"]["q11"],
        }
    )

    # R5 Q8
    o8 = orig_c5["verdicts"]["Q8"]
    n8 = results["r5"]["verdict"]
    rows.append(
        {
            "result": "R5 C5 Q8 contrast/oldest/fixed T∈{12,48}",
            "original_verdict": o8,
            "converged_verdict": n8,
            "tag": verdict_tag(o8, n8),
            "numbers": {
                "T12_pass": results["r5"]["T12"]["pass"],
                "T48_pass": results["r5"]["T48"]["pass"],
            },
        }
    )

    # R6 Q9
    o9 = orig_c5["verdicts"]["Q9"]
    n9 = results["r6"]["verdict"]
    rows.append(
        {
            "result": "R6 C5 Q9 checked_reward / ensemble_LCB",
            "original_verdict": o9,
            "converged_verdict": f"{n9}; best={results['r6'].get('best')}",
            "tag": verdict_tag(o9, n9),
            "numbers": {t: results["r6"][t] for t in ["T12", "T48"] if t in results["r6"]},
        }
    )

    # R7 Q10
    o10 = orig_c5["verdicts"]["Q10"]
    n10 = results["r7"]["verdict"]
    rows.append(
        {
            "result": "R7 C5 Q10 κ / κ_abs / κ_gated AUROC",
            "original_verdict": (
                f"{o10}; κ={orig_c5['q10']['auroc']['kappa']['mean']:.3f}; "
                f"κ_abs={orig_c5['q10']['auroc']['kappa_abs']['mean']:.3f}; "
                f"κ_gated={orig_c5['q10']['auroc']['kappa_gated']['mean']:.3f}"
            ),
            "converged_verdict": (
                f"{n10}; "
                + "; ".join(
                    f"{k}={v['mean']:.3f}[{v['ci_lo']:.3f},{v['ci_hi']:.3f}]"
                    for k, v in results["r7"]["auroc"].items()
                )
            ),
            "tag": verdict_tag(o10, n10),
            "numbers": results["r7"]["auroc"],
        }
    )

    return {"rows": rows, "sensitivity": results.get("sensitivity", {})}


def write_md(audit: dict, results: dict) -> None:
    rows = audit["rows"]
    reversed_rows = [r for r in rows if r["tag"] == "REVERSED"]
    changed = [r for r in rows if r["tag"] == "CHANGED"]
    survives = [r for r in rows if r["tag"] == "SURVIVES"]

    lines = [
        "# C6 AUDIT — converged BT-MLE re-run of C2–C5 toy results",
        "",
        "**Prereg:** `C6_AUDIT_PLAN.md`. **Solver:** `fit_bt_exact` (SUM NLL + ½π₀‖θ‖², π₀=1.0, Newton→L-BFGS, ‖∇‖<1e-8, ALL pairs).",
        "**Rule:** SURVIVES if converged verdict matches original; else REVERSED or CHANGED.",
        "",
        "## Reversed conclusions (lead)",
        "",
    ]
    if not reversed_rows:
        lines.append("_None._ No binary verdict flipped under the converged fit.")
    else:
        for r in reversed_rows:
            lines.append(f"- **{r['result']}:** {r['original_verdict']} → {r['converged_verdict']}")
    lines += ["", "## Full table", "", "| result | original | converged | tag |", "|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['result']} | {r['original_verdict']} | {r['converged_verdict']} | **{r['tag']}** |"
        )

    lines += [
        "",
        "## Mechanism note",
        "",
        "With a converged fit and a **zero-mean Gaussian prior**, \(\\hat\\theta_2\) under "
        "windowed-null data (\(\\Delta\\phi_2\\equiv 0\)) reverts to the prior mean **0**, not the warm start. "
        "Unit test (c) confirms this; legacy SGD often leaves \(\\hat\\theta_2\) near the warm start.",
        "",
    ]
    # interpret R1/R2
    r1 = results["r1"]
    r2 = results["r2"]
    if r1["windowed"]["drift_frac"] < 0.25:
        lines.append(
            "**Interpretation:** Closed-loop soft-BT windowed drift largely **disappears** under "
            "converged MLE. The pre-C6 toy drift was consistent with **warm-start persistence** "
            "(under-converged mean-NLL SGD + non-washing ridge), not accumulating soft-null information."
        )
    elif r1["windowed"]["drift_frac"] >= 0.5:
        lines.append(
            "**Interpretation:** Windowed soft-BT drift **survives** converged MLE — not solely an "
            "optimization artifact. Gauge renormalization by \(\\theta_1\) and biased early windows can still move \(\\psi\)."
        )
    else:
        lines.append(
            "**Interpretation:** Windowed soft-BT drift is **weakened** under converged MLE "
            f"(drift_frac={r1['windowed']['drift_frac']:.2f}) — part artifact, part residual dynamics."
        )
    lines += [
        "",
        "What can still produce drift after C6:",
        "1. **Informative-but-biased early window** (soft labels on near-null pairs with nonzero mean Δφ₂ noise).",
        "2. **Prior centered on an initial reward** (not implemented here; zero-mean prior washes to 0).",
        "3. **Learned-feature (MLP) route** (Q7/Q11) — head fit is now converged; check whether MLP drift SURVIVES.",
        "",
        f"H1 soft BT β=0.5 drift_frac={r2['bt_beta_0.5']['drift_frac']:.3f}; "
        f"hard inf={r2['bt_beta_inf']['drift_frac']:.3f}; "
        f"Mistake ε=0.2={r2['mistake_eps_0.2']['drift_frac']:.3f}.",
        "",
        "## Prior sensitivity (π₀ ∈ {0.1, 1, 10})",
        "",
    ]
    sens = audit.get("sensitivity") or results.get("sensitivity") or {}
    if sens:
        for k, v in sens.items():
            lines.append(f"- {k}: drift_frac={v['drift_frac']:.3f} [{v['ci_lo']:.3f},{v['ci_hi']:.3f}]")
    else:
        lines.append("_See sim_c6_audit_summary.json `sensitivity`._")

    # safe claims
    safe = []
    unsafe = []
    for r in rows:
        if r["tag"] == "SURVIVES":
            safe.append(r["result"])
        else:
            unsafe.append(f"{r['result']} ({r['tag']})")

    lines += [
        "",
        "## Which toy claims are safe to put in the paper",
        "",
        "Only claims whose **C6 tag is SURVIVES** (or CHANGED with the same qualitative sign and "
        "explicitly re-stated numbers) should appear as empirical toy support. "
        "Anything REVERSED must be removed or rewritten as a negative/optimization finding.",
        "",
        "**Safe (SURVIVES):**",
    ]
    if survives:
        for r in survives:
            lines.append(f"- {r['result']}: {r['converged_verdict']}")
    else:
        lines.append("- _(none yet — see CHANGED/REVERSED)_")
    lines += ["", "**Not safe without rewrite:**"]
    for u in unsafe:
        lines.append(f"- {u}")
    lines += [
        "",
        "If soft-BT windowed drift is REVERSED/CHANGED-to-near-zero, the paper’s toy evidence for "
        "closed-loop soft-null absorption should be framed as: **legacy under-converged fits "
        "inflated drift; under exact MLE the linear toy needs a different drift source "
        "(biased early window, non-zero-mean prior, or MLP features).** "
        "Do not cite pre-C6 H1/Q5–Q10 numbers as if they were converged.",
        "",
        f"SURVIVES={len(survives)} CHANGED={len(changed)} REVERSED={len(reversed_rows)}",
        "",
    ]
    AUDIT_MD.write_text("\n".join(lines))
    print(f"Wrote {AUDIT_MD}", flush=True)


def main() -> None:
    t0 = time.time()
    seeds = [RNG_MASTER + i for i in range(N_SEEDS)]
    results: Dict[str, Any] = {
        "prereg": "C6_AUDIT_PLAN.md",
        "prior_precision": PRIOR,
        "solver": "fit_bt_exact",
        "n_seeds": N_SEEDS,
    }

    results["r1"] = run_r1(seeds)
    print("=== R1 sensitivity π₀ ===", flush=True)
    results["sensitivity"] = {
        "R1_windowed_pi0_0.1": sens_r1_windowed(seeds, 0.1),
        "R1_windowed_pi0_1.0": {
            "drift_frac": results["r1"]["windowed"]["drift_frac"],
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
        },
        "R1_windowed_pi0_10": sens_r1_windowed(seeds, 10.0),
    }
    for k, v in results["sensitivity"].items():
        print(f"  {k}: {v['drift_frac']:.3f}", flush=True)

    results["r2"] = run_r2(seeds)
    results["r3"] = run_r3(seeds)
    results["r4"] = run_r4(seeds)
    results["r5"] = run_r5(seeds)
    results["r6"] = run_r6(seeds)
    results["r7"] = run_r7(seeds)

    audit = build_audit(results)
    results["audit_rows"] = audit["rows"]
    results["wall_seconds"] = time.time() - t0

    # figures: H1 bar under converged
    fig, ax = plt.subplots(figsize=(7, 3.5))
    keys = list(results["r2"]["bt_fracs_ordered_hard_to_soft"].keys())
    vals = [results["r2"]["bt_fracs_ordered_hard_to_soft"][k] for k in keys]
    ax.bar(range(len(keys)), vals, color="#3d5a80")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([k.replace("bt_beta_", "β=") for k in keys], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("drift_frac")
    ax.set_title("C6 H1 BT teacher sweep (converged MLE)")
    ax.set_ylim(-0.05, 1.05)
    fig.tight_layout()
    fig.savefig(FIG / "c6_h1_teacher_drift.png", dpi=160)
    plt.close(fig)

    OUT.write_text(json.dumps(results, indent=2, default=float))
    write_md(audit, results)
    print(f"Done in {results['wall_seconds']:.1f}s → {OUT}", flush=True)
    print("TAGS:", [(r["result"], r["tag"]) for r in audit["rows"]], flush=True)


if __name__ == "__main__":
    main()
