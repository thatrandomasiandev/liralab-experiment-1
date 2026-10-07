#!/usr/bin/env python3
"""Register paper-v2 numbers from committed result files.

Every value in the registry extra is read from a committed file or computed
from values read from one. Display rounding, when applied, is
float(format(x, ".6g")) and is recorded in extra["pv2_display_rule_sigfigs"].
The source path and key for each value are the comments in this file and the
claims ledger.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from nsd.provenance import record

ROOT = Path(__file__).resolve().parents[1]


def _load(rel: str):
    return json.loads((ROOT / rel).read_text())


def _disp(x: float | int) -> float | int:
    xf = float(x)
    if abs(xf - round(xf)) < 1e-9 and abs(xf) < 1e12:
        return int(round(xf))
    return float(format(xf, ".6g"))


def _parse_auroc_bar(prereg: str) -> float:
    m = re.search(
        r"AUROC is at least ([0-9]+\.[0-9]+)",
        prereg,
    )
    if not m:
        raise RuntimeError("AUROC bar not found in Test 1P prereg")
    return float(m.group(1))


def _phase1_table(text: str) -> dict[str, dict[str, float]]:
    """ε=0.2 rows of the memorization table: reproduction fraction and rejected n."""
    out = {}
    for line in text.splitlines():
        if not line.startswith("| ") or "seed" not in line:
            continue
        if line.startswith("| Run"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 12:
            continue
        name = cells[0]
        if name.startswith("oracle"):
            continue
        frac = cells[5]
        rejected = cells[10]
        rm = re.search(r"n=([0-9]+)", rejected)
        if not rm:
            raise RuntimeError(f"no rejected count on {name}")
        out[name] = {
            "frac": float(frac) if frac != "undefined" else float("nan"),
            "rejected_n": int(rm.group(1)),
        }
    if len(out) != 9:
        raise RuntimeError(f"expected 9 ε=0.2 memorization rows, got {len(out)}")
    return out


def _printed_pearson(text: str) -> float:
    m = re.search(
        r"correct-pair mean m.?-projection is ([−-][0-9]+\.[0-9]+)",
        text,
    )
    if not m:
        raise RuntimeError("memorization Pearson sentence not found")
    return float(m.group(1).replace("−", "-"))


def main() -> None:
    scores = _load("results/gauge/test1p_stage_b_scores.json")
    stage_a = _load("results/gauge/test1p_stage_a.json")
    replica = _load("results/gauge/test1p_stage_a_replica.json")
    fstoc = _load("results/stoc_teacher_measured.json")
    power = _load("results/planb/planb_rime_power.json")
    lev = _load("results/pair_freeze_probe_episodes.json")
    rerun = _load("results/review/stoc_teacher_replica_rerun.json")
    prereg = (ROOT / "results/GAUGE_TEST1P_PREREG.md").read_text()
    mem_text = (ROOT / "results/GAUGE_MEMORIZATION_RESULTS.md").read_text()

    def chi(blob: dict, seed: int) -> dict:
        for run in blob["runs"]:
            if run["seed"] == seed and run["experiment"].endswith("mistake_m0.2_fb1000"):
                return run
        raise RuntimeError(f"seed {seed} missing")

    sa_v = scores["verdicts"]["stage_a"]
    re_v = scores["verdicts"]["replica"]
    held = scores["comparators"]["heldout"]
    onp = scores["comparators"]["onpolicy"]
    ens = scores["comparators"]["ensemble_std_score"]
    mabs = scores["comparators"]["m_abs_score"]

    # The seed whose primary χ_mag disagrees most across the two implementations.
    gaps = []
    for run in stage_a["runs"]:
        if not run["experiment"].endswith("mistake_m0.2_fb1000"):
            continue
        other = chi(replica, run["seed"])
        gaps.append((abs(run["chi_mag"] - other["chi_mag"]), run["seed"]))
    unstable = max(gaps)[1]
    sa_u = chi(stage_a, unstable)
    re_u = chi(replica, unstable)

    planted = scores["controls"]["stage_a"]["planted"]["seeds"]
    failed = [s for s in planted if s["chi_tau"]["strict_gt"] is False]
    if len(failed) != 1:
        raise RuntimeError(f"expected one planted τ reversal, got {len(failed)}")
    rev = failed[0]

    sa_rand = scores["controls"]["stage_a"]["random_member"]
    re_rand = scores["controls"]["replica"]["random_member"]

    prim = fstoc["primary"]
    acc = fstoc["accuracy"]
    e2 = fstoc["secondary"]["e2"]

    mem_rows = _phase1_table(mem_text)
    fracs = [row["frac"] for row in mem_rows.values()]
    pearson_printed = _printed_pearson(mem_text)

    fail = lev["seeds"]["12348"]
    ok = lev["seeds"]["20011"]

    fa = rerun["file_access"]
    outside = [p for p in fa if "fstoc-replica-sandbox" not in p]

    arms = {row["n"]: row for row in power["continuous"]["arms"]}
    arm50 = arms[50]
    fish50 = next(row for row in power["fisher"]["scan"] if row["n"] == 50)
    half_n = power["fisher"]["smallest_n_halving_power_0_8"]

    extra: dict[str, int | float] = {
        "pv2_display_rule_sigfigs": 6,
        "pv2_auroc_bar": _disp(_parse_auroc_bar(prereg)),
        "pv2_n_pos": sa_v["n_pos"],
        "pv2_n_neg": sa_v["n_neg"],
        "pv2_n_assign": sa_v["scored"]["chi_tau"]["n_assign"],
        "pv2_sa_tau_auroc": _disp(sa_v["scored"]["chi_tau"]["auroc"]),
        "pv2_sa_tau_p": _disp(sa_v["scored"]["chi_tau"]["p"]),
        "pv2_sa_tau_adj": _disp(sa_v["holm"]["adj_chi_tau"]),
        "pv2_sa_tau_nge": sa_v["scored"]["chi_tau"]["n_ge"],
        "pv2_sa_mag_auroc": _disp(sa_v["scored"]["chi_mag"]["auroc"]),
        "pv2_sa_mag_p": _disp(sa_v["scored"]["chi_mag"]["p"]),
        "pv2_sa_mag_adj": _disp(sa_v["holm"]["adj_chi_mag"]),
        "pv2_sa_mag_nge": sa_v["scored"]["chi_mag"]["n_ge"],
        "pv2_re_tau_auroc": _disp(re_v["scored"]["chi_tau"]["auroc"]),
        "pv2_re_tau_p": _disp(re_v["scored"]["chi_tau"]["p"]),
        "pv2_re_tau_adj": _disp(re_v["holm"]["adj_chi_tau"]),
        "pv2_re_tau_nge": re_v["scored"]["chi_tau"]["n_ge"],
        "pv2_re_mag_auroc": _disp(re_v["scored"]["chi_mag"]["auroc"]),
        "pv2_re_mag_p": _disp(re_v["scored"]["chi_mag"]["p"]),
        "pv2_re_mag_adj": _disp(re_v["holm"]["adj_chi_mag"]),
        "pv2_re_mag_nge": re_v["scored"]["chi_mag"]["n_ge"],
        "pv2_seed_unstable": unstable,
        "pv2_sa_mag_unstable": _disp(sa_u["chi_mag"]),
        "pv2_re_mag_unstable": _disp(re_u["chi_mag"]),
        "pv2_n_random": len(sa_rand),
        "pv2_random_holds_sa": sum(1 for row in sa_rand if row["holds"]),
        "pv2_random_holds_re": sum(1 for row in re_rand if row["holds"]),
        "pv2_oracle_sa_tau": _disp(sa_v["oracle"]["chi_tau"]["oracle_mean"]),
        "pv2_pos_sa_tau": _disp(sa_v["oracle"]["chi_tau"]["positive_mean"]),
        "pv2_oracle_sa_mag": _disp(sa_v["oracle"]["chi_mag"]["oracle_mean"]),
        "pv2_pos_sa_mag": _disp(sa_v["oracle"]["chi_mag"]["positive_mean"]),
        "pv2_planted_seed": rev["seed"],
        "pv2_planted_tau_b1": _disp(rev["chi_tau"]["bias1"]),
        "pv2_planted_tau_b0": _disp(rev["chi_tau"]["bias0"]),
        "pv2_heldout_auroc": _disp(held["auroc"]),
        "pv2_heldout_p": _disp(held["p"]),
        "pv2_heldout_nge": held["n_ge"],
        "pv2_onpolicy_auroc": _disp(onp["auroc"]),
        "pv2_ens_auroc": _disp(ens["auroc"]),
        "pv2_mabs_auroc": _disp(mabs["auroc"]),
        "pv2_fstoc_k_m": prim["k_m"],
        "pv2_fstoc_k_a80": prim["k_a80"],
        "pv2_fstoc_k_s": fstoc["arm_collapse"]["S_match"]["k"],
        "pv2_fstoc_n": prim["n"],
        "pv2_fstoc_p_greater": _disp(prim["p_greater"]),
        "pv2_fstoc_p_two": _disp(prim["p_two_sided"]),
        "pv2_fstoc_gap": _disp(acc["gap_final_unweighted"]),
        "pv2_fstoc_acc_m": _disp(acc["arms"]["M"]["final_unweighted"]),
        "pv2_fstoc_acc_a80": _disp(acc["arms"]["A80"]["final_unweighted"]),
        "pv2_fstoc_rate_m": _disp(prim["p_m"]),
        "pv2_fstoc_rate_a80": _disp(prim["p_a80"]),
        "pv2_wilson_m_lo": _disp(prim["wilson_m"][0]),
        "pv2_wilson_m_hi": _disp(prim["wilson_m"][1]),
        "pv2_e2_k_m": e2["M"]["k"],
        "pv2_e2_k_a80": e2["A80"]["k"],
        "pv2_e2_k_s": e2["S_match"]["k"],
        "pv2_lev_n": fail["n_episodes"],
        "pv2_lev_fail_r": _disp(fail["pearson"]),
        "pv2_lev_fail_s": _disp(fail["spearman"]),
        "pv2_lev_ok_r": _disp(ok["pearson"]),
        "pv2_lev_ok_s": _disp(ok["spearman"]),
        "pv2_lev_fail_inline": int(fail["remove_largest_abs_loo"]["in_line_with_spearman"]),
        "pv2_lev_ok_inline": int(ok["remove_largest_abs_loo"]["in_line_with_spearman"]),
        "pv2_lev_fail_shrink": int(fail["remove_largest_abs_loo"]["gap_shrunk"]),
        "pv2_lev_ok_shrink": int(ok["remove_largest_abs_loo"]["gap_shrunk"]),
        "pv2_mem_pearson": _disp(pearson_printed),
        "pv2_mem_frac_min": _disp(min(fracs)),
        "pv2_mem_frac_max": _disp(max(fracs)),
        "pv2_mem_rej_a": mem_rows["Phase 1 seed 12348"]["rejected_n"],
        "pv2_mem_rej_b": mem_rows["Phase 1 seed 20011"]["rejected_n"],
        "pv2_mem_rej_c": mem_rows["Phase 1 seed 20012"]["rejected_n"],
        "pv2_cvar_pow50": _disp(arm50["halving"]["cvar20_bootstrap"]["power"]),
        "pv2_cvar_se50": _disp(arm50["halving"]["cvar20_bootstrap"]["se"]),
        "pv2_mean_pow50": _disp(arm50["halving"]["mean_permutation"]["power"]),
        "pv2_fish_half50": _disp(fish50["halving_p_b_0_1"]),
        "pv2_fish_elim50": _disp(fish50["elimination_p_b_0"]),
        "pv2_fish_n80": half_n["n"],
        "pv2_fish_pow80": _disp(half_n["power"]),
        "pv2_n_arm": int(arm50["n"]),
        "pv2_pilot_sd": _disp(float(np.sqrt(power["pilot"]["variance_sample"]))),
        "pv2_replica_paths": len(fa),
        "pv2_replica_outside": len(outside),
    }
    planb = (ROOT / "results/PLANB_RIME_PREREG.md").read_text()
    hm = re.search(r"Halving means `p_B = ([0-9.]+)`", planb)
    if not hm:
        raise RuntimeError("halving p_B not found in Plan B prereg")
    half_pb = float(hm.group(1))
    extra["pv2_half_pb"] = _disp(half_pb)
    extra["pv2_pilot_pa"] = _disp(power["fisher"]["p_a"])
    extra["pv2_shift"] = _disp(
        half_pb * (power["pilot"]["success_mean"] - power["pilot"]["collapse_mean"])
    )

    for k, v in extra.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise RuntimeError(f"{k} is not numeric: {v!r}")

    path = record(
        "paper_v2_numbers",
        inputs={
            "stage_b": "results/gauge/test1p_stage_b_scores.json",
            "stage_a": "results/gauge/test1p_stage_a.json",
            "replica": "results/gauge/test1p_stage_a_replica.json",
            "fstoc": "results/stoc_teacher_measured.json",
            "power": "results/planb/planb_rime_power.json",
            "leverage": "results/pair_freeze_probe_episodes.json",
            "rerun": "results/review/stoc_teacher_replica_rerun.json",
            "prereg": "results/GAUGE_TEST1P_PREREG.md",
            "memorization": "results/GAUGE_MEMORIZATION_RESULTS.md",
            "planb": "results/PLANB_RIME_PREREG.md",
        },
        outputs={
            "stage_b": "results/gauge/test1p_stage_b_scores.json",
        },
        seeds=list(range(21051, 21081)),
        command="python3 tools/record_paper_v2_numbers.py",
        repo=ROOT,
        extra=extra,
    )
    print(path)


if __name__ == "__main__":
    main()
