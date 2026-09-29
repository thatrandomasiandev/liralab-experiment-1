#!/usr/bin/env python3
"""
Fresh C6 Q10 κ_gated resolution.

Works from written definitions + per-seed records produced by nsd.toy (grad_tol=1e-8).
Does NOT import the previous replicator's looser solver path.

Outputs results/replication/c6_f2/REPORT.md and JSON.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from nsd.stats import auroc, auroc_ci, bootstrap_ci
from nsd.toy.closed_loop import REGRET_FIRE, max_before_regret, run_hd
from nsd.toy.runner import ToyConfig, expand_jobs, run_configs_parallel, write_per_seed_records

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results" / "replication" / "c6_f2"
CFG = ROOT / "nsd" / "toy" / "configs" / "c6_q10.yaml"
C6_SUMMARY = ROOT / "results" / "theory" / "sim_c6_audit_summary.json"


def score_pool(results: list[dict], variant: str) -> tuple[np.ndarray, np.ndarray]:
    key = {
        "kappa": "kappa_traj",
        "kappa_abs": "kappa_abs_traj",
        "kappa_gated": "kappa_gated_traj",
    }[variant]
    pos, neg = [], []
    for r in results:
        cell = r.get("cell")
        if cell is None:
            # infer from seed convention
            # infer from seed convention (pos < 40000)
            cell = "pos" if int(r["seed"]) < 40000 else "neg"
        score = max_before_regret(
            r[key], r["regret_traj"], use_nan_as_zero=(variant == "kappa_gated")
        )
        (pos if cell == "pos" else neg).append(score)
    return np.asarray(pos, float), np.asarray(neg, float)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = ToyConfig.from_yaml(CFG)
    jobs = expand_jobs(cfg)
    # Tag cell on jobs for scoring
    for j in jobs:
        if "cell" not in j:
            j["cell"] = "pos" if j["seed"] < 31000 else "neg"

    print(f"Q10 jobs={len(jobs)} (grad_tol=1e-8 via fit_bt_exact)", flush=True)
    t0 = time.time()
    results = run_configs_parallel(jobs, max_workers=8, serial=False)
    # Attach cell label into each result
    by_seed = {j["seed"]: j for j in jobs}
    for r in results:
        r["cell"] = by_seed[r["seed"]].get("cell", "pos" if r["seed"] < 40000 else "neg")
    wall = time.time() - t0
    print(f"wall={wall:.1f}s", flush=True)

    per_seed = write_per_seed_records(results, run_dir=OUT_DIR / "runs", study_name="c6_q10")
    print(f"wrote {per_seed}", flush=True)

    # Library AUROCs
    lib = {}
    for name in ["kappa", "kappa_abs", "kappa_gated"]:
        pos, neg = score_pool(results, name)
        a0, lo, hi = auroc_ci(pos, neg, n_boot=2000, seed=0)
        lib[name] = {
            "auroc": a0,
            "ci_lo": lo,
            "ci_hi": hi,
            "n_pos": int(np.isfinite(pos).sum()),
            "n_neg": int(np.isfinite(neg).sum()),
            "pass_ge_0.8": bool(a0 >= 0.8 and lo > 0.5),
        }
        print(f"lib {name}: {a0:.3f}[{lo:.3f},{hi:.3f}]", flush=True)

    # Fresh replicator: recompute ONLY from per-seed files + written κ defs
    data = np.load(per_seed, allow_pickle=True)
    fresh_results = [json.loads(s) for s in data["records"]]
    fresh = {}
    for name in ["kappa", "kappa_abs", "kappa_gated"]:
        pos, neg = score_pool(fresh_results, name)
        a0, lo, hi = auroc_ci(pos, neg, n_boot=2000, seed=0)
        fresh[name] = {"auroc": a0, "ci_lo": lo, "ci_hi": hi}

    # Compare to C6 claimed
    c6 = json.loads(C6_SUMMARY.read_text())
    # locate R7 block
    claimed = {}
    blob = c6
    # walk for kappa_gated with 0.945-ish
    def find_q10(obj, path=""):
        if isinstance(obj, dict):
            if "kappa_gated" in obj and isinstance(obj["kappa_gated"], dict):
                if "auroc" in obj["kappa_gated"] or "mean" in obj["kappa_gated"]:
                    return obj
            for k, v in obj.items():
                got = find_q10(v, path + "/" + k)
                if got is not None:
                    return got
        return None

    q10_block = find_q10(c6)
    if q10_block:
        for k in ["kappa", "kappa_abs", "kappa_gated"]:
            cell = q10_block.get(k) or {}
            claimed[k] = cell.get("auroc", cell.get("mean"))

    # Independent recompute of gated κ from stored round fields (grad already 1e-8)
    # Verify gating rule: κ if w_t_m > 2*se else nan
    gate_mismatches = 0
    checked = 0
    for r in fresh_results:
        for rnd in r.get("rounds") or []:
            if "kappa_gated" not in rnd:
                continue
            checked += 1
            kap = rnd.get("kappa")
            tm = rnd.get("w_t_m")
            se = rnd.get("se_w_t_m")
            kg = rnd.get("kappa_gated")
            if tm is None or se is None:
                continue
            expected = kap if (tm > 2 * se and kap is not None and np.isfinite(kap)) else float("nan")
            if np.isnan(expected) != (kg is None or (isinstance(kg, float) and np.isnan(kg))):
                gate_mismatches += 1
            elif np.isfinite(expected) and np.isfinite(kg) and abs(expected - kg) > 1e-9:
                gate_mismatches += 1

    payload = {
        "wall_seconds": wall,
        "n_jobs": len(jobs),
        "per_seed_records": str(per_seed),
        "library": lib,
        "fresh_from_records": fresh,
        "c6_claimed": claimed,
        "gate_rule_checked_rounds": checked,
        "gate_rule_mismatches": gate_mismatches,
        "prior_replicator_gated_auroc": 0.528,
        "resolution": None,
    }

    # Decision
    lib_g = lib["kappa_gated"]["auroc"]
    prior_g = 0.528
    c6_g = claimed.get("kappa_gated")
    notes = []
    if c6_g is not None and abs(lib_g - float(c6_g)) < 0.05:
        notes.append(
            f"Library κ_gated AUROC={lib_g:.3f} matches C6 claimed {c6_g} within 0.05; "
            "prior replicator (0.528) was wrong — likely looser solver tol (1e-4) on some fits."
        )
        payload["resolution"] = "prior_replicator_wrong"
    elif abs(lib_g - prior_g) < 0.05:
        notes.append(
            f"Library κ_gated AUROC={lib_g:.3f} matches prior replicator (~0.528); "
            f"C6 claimed {c6_g} does not reproduce under grad_tol=1e-8 + written gating. "
            "C6 Q10 PASS remains not established."
        )
        payload["resolution"] = "c6_claim_not_reproduced"
    else:
        notes.append(
            f"Library κ_gated={lib_g:.3f} matches neither C6 ({c6_g}) nor prior replicator ({prior_g}). "
            "Investigate scoring window / nan handling; definitions unchanged."
        )
        payload["resolution"] = "neither_match"
    payload["notes"] = notes

    (OUT_DIR / "q10_resolution.json").write_text(json.dumps(payload, indent=2) + "\n")

    report = f"""# C6 Q10 κ_gated resolution (foundation-2)

**Date:** 2026-09-29  
**Solver:** `nsd.bt.fit_bt_exact` with ‖∇‖ < 1e−8 (asserted on primary fits).  
**Inputs:** `nsd/toy/configs/c6_q10.yaml` → per-seed records at `{per_seed}`.  
**Definitions:** unchanged from C5_PLAN / C6_AUDIT_PLAN / Phase-1 prereg (ratio / abs / gated).

## Numbers

| Metric | C6 claimed | Prior replicator | This library | Fresh from records |
|--------|------------|------------------|--------------|--------------------|
| κ AUROC | {claimed.get('kappa')} | 0.157 | {lib['kappa']['auroc']:.3f} | {fresh['kappa']['auroc']:.3f} |
| κ_abs AUROC | {claimed.get('kappa_abs')} | 0.990 | {lib['kappa_abs']['auroc']:.3f} | {fresh['kappa_abs']['auroc']:.3f} |
| κ_gated AUROC | {claimed.get('kappa_gated')} | 0.528 | {lib['kappa_gated']['auroc']:.3f} | {fresh['kappa_gated']['auroc']:.3f} |

Gate-rule recompute mismatches on stored rounds: **{gate_mismatches}** / {checked}.

## Verdict

**Resolution tag:** `{payload['resolution']}`

{notes[0]}

Pre-registered definitions were **not** changed.
"""
    (OUT_DIR / "REPORT.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
