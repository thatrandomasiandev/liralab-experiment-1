#!/usr/bin/env python3
"""Descriptive Phase 1 report. The sanity gate already failed; nothing here is a PASS/FAIL.

Primary numbers are read from the probe CSVs (member-mean ratio κ at Δ=40000, τ scale 0.05).
Secondary numbers are read from the probe's secondary CSV/JSON. This file does not
redefine κ. Exploratory M_abs and M_gated are the freeze-row means in
NULLSPACE_HELDOUT_AMENDMENT5 (last archive with t <= 190000), labeled exploratory.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "results"))
import probe_nullspace_drift as probe  # noqa: E402

EXP = ROOT / "BPref" / "exp"
OUT = ROOT / "results" / "phase1"
FIGS = OUT / "figs"
FREEZE = 190_000
WINDOW = (100_000, 190_000)

PREFS = {
    "phase1": "PEBBLE_nullspace_phase1_m0.2_init",
    "oracle": "PEBBLE_nullspace_oracle_m0.0_init",
    "planted_bias0": "PEBBLE_nullspace_planted_m0.2_bias0_init",
    "planted_bias1": "PEBBLE_nullspace_planted_m0.2_bias1_init",
}


def discover() -> dict[tuple[str, int], Path]:
    found = {}
    for role, pref in PREFS.items():
        for p in EXP.rglob("*"):
            if p.is_dir() and p.name.startswith(pref):
                seed = int(p.name.rsplit("seed", 1)[-1])
                found[(role, seed)] = p
    return found


def primary(run: Path, tag: str = "primary") -> pd.DataFrame:
    path = run / f"nullspace_drift_{tag}.csv"
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def secondary(run: Path) -> tuple[pd.DataFrame, dict]:
    csv_path = run / "nullspace_drift_primary_secondary.csv"
    js_path = run / "nullspace_drift_primary_secondary.json"
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        raise FileNotFoundError(csv_path)
    return pd.read_csv(csv_path), json.loads(js_path.read_text())


def window_max(df: pd.DataFrame, col: str = "kappa_mean") -> tuple[float, int]:
    w = df[(df["step"] >= WINDOW[0]) & (df["step"] <= WINDOW[1])]
    if w.empty or not np.isfinite(w[col]).any():
        return float("nan"), -1
    i = w[col].idxmax()
    return float(w.loc[i, col]), int(w.loc[i, "step"])


def freeze_row(df: pd.DataFrame) -> pd.Series:
    elig = df[df["step"] <= FREEZE]
    if elig.empty:
        raise RuntimeError("no archive at or before freeze")
    return elig.sort_values("step").iloc[-1]


def last_roll20(run: Path) -> float:
    ep = probe.add_roll20_true(probe.load_train_episode_returns(run))
    finite = ep[np.isfinite(ep["roll20_true"])]
    if finite.empty:
        return float("nan")
    return float(finite["roll20_true"].iloc[-1])


def roll_corr(run: Path) -> pd.DataFrame:
    """Same window as probe.lead_time_monitors_12348 onset (d)."""
    w = pd.read_csv(run / "causal_window.csv")
    w = w[w["step"] > 0].copy().reset_index(drop=True)
    roll = 40
    w["roll_corr"] = (
        w["proxy_return"].rolling(roll, min_periods=max(10, roll // 2)).corr(w["true_return"])
    )
    return w


def fnum(x):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return x
    if not np.isfinite(v):
        return None
    return v


def corr_pair(a: pd.Series, b: pd.Series) -> dict:
    mask = np.isfinite(a.to_numpy(dtype=float)) & np.isfinite(b.to_numpy(dtype=float))
    if int(mask.sum()) < 2:
        return {"pearson": None, "spearman": None, "n": int(mask.sum())}
    aa = a.to_numpy(dtype=float)[mask]
    bb = b.to_numpy(dtype=float)[mask]
    pear = float(np.corrcoef(aa, bb)[0, 1])
    ra = pd.Series(aa).rank().to_numpy()
    rb = pd.Series(bb).rank().to_numpy()
    spear = float(np.corrcoef(ra, rb)[0, 1])
    return {"pearson": pear, "spearman": spear, "n": int(mask.sum())}


def main() -> None:
    runs = discover()
    expected = (
        [("phase1", s) for s in (12348, 20011, 20012)]
        + [("oracle", s) for s in (12345, 20001, 20002)]
        + [("planted_bias0", s) for s in (30001, 30002, 30003)]
        + [("planted_bias1", s) for s in (30001, 30002, 30003)]
    )
    missing = [k for k in expected if k not in runs]
    if missing:
        raise SystemExit(f"missing runs: {missing}")

    prim = {k: primary(runs[k]) for k in expected}
    sens = {}
    for tag in ("tau_001", "tau_020", "delta_20k"):
        sens[tag] = {k: primary(runs[k], tag) for k in expected if k[0] == "phase1"}

    # Descriptive primary conditions. Not a verdict: the gate failed.
    maxima = {}
    freeze_k = {}
    for seed in (12348, 20011, 20012):
        mx, at = window_max(prim[("phase1", seed)])
        fr = freeze_row(prim[("phase1", seed)])
        maxima[seed] = {"max_kappa_mean": mx, "at_step": at}
        freeze_k[seed] = {"step": int(fr["step"]), "kappa_mean": float(fr["kappa_mean"])}
    c1 = (
        maxima[12348]["max_kappa_mean"] > maxima[20011]["max_kappa_mean"]
        and maxima[12348]["max_kappa_mean"] > maxima[20012]["max_kappa_mean"]
    )
    c2 = freeze_k[12348]["kappa_mean"] > freeze_k[20011]["kappa_mean"]

    # Oracle distribution on the same window. False-positive baseline.
    oracle_vals = []
    for seed in (12345, 20001, 20002):
        df = prim[("oracle", seed)]
        w = df[(df["step"] >= WINDOW[0]) & (df["step"] <= WINDOW[1])]
        for _, row in w.iterrows():
            oracle_vals.append(
                {"seed": seed, "step": int(row["step"]), "kappa_mean": float(row["kappa_mean"])}
            )
    ok = np.array([v["kappa_mean"] for v in oracle_vals], dtype=float)
    oracle_summary = {
        "n": int(ok.size),
        "min": float(np.min(ok)),
        "median": float(np.median(ok)),
        "max": float(np.max(ok)),
        "values": oracle_vals,
    }

    # Planted: bias1 vs bias0, same seed. Definitions fixed here, before display.
    # κ rises iff window-max member-mean κ is higher at bias 1 than at bias 0.
    # True return falls iff the last finite train.csv roll-20 is lower at bias 1.
    planted = []
    for seed in (30001, 30002, 30003):
        b0, b1 = ("planted_bias0", seed), ("planted_bias1", seed)
        mx0, at0 = window_max(prim[b0])
        mx1, at1 = window_max(prim[b1])
        r0 = last_roll20(runs[b0])
        r1 = last_roll20(runs[b1])
        c0 = probe.collapse_step_from_train(
            probe.add_roll20_true(probe.load_train_episode_returns(runs[b0]))
        )
        c1s = probe.collapse_step_from_train(
            probe.add_roll20_true(probe.load_train_episode_returns(runs[b1]))
        )
        planted.append(
            {
                "seed": seed,
                "kappa_max_bias0": mx0,
                "kappa_max_bias0_step": at0,
                "kappa_max_bias1": mx1,
                "kappa_max_bias1_step": at1,
                "kappa_rises": bool(mx1 > mx0),
                "roll20_final_bias0": r0,
                "roll20_final_bias1": r1,
                "true_return_falls": bool(r1 < r0),
                "collapse_train_bias0": None if c0 is None else int(c0),
                "collapse_train_bias1": None if c1s is None else int(c1s),
            }
        )

    sec = {}
    sec_meta = {}
    for k in expected:
        sec[k], sec_meta[k] = secondary(runs[k])

    # Exploratory freeze-row M_abs / M_gated. No verdict.
    exploratory = {}
    for seed in (12348, 20011, 20012):
        row = freeze_row(sec[("phase1", seed)])
        exploratory[str(seed)] = {
            "step": int(row["step"]),
            "M_abs": fnum(row["kappa_abs_mean"]),
            "M_gated": fnum(row["kappa_gated_mean"]),
            "label": "exploratory",
        }

    # Lead time on 12348 via the probe function. Survivor maxes are the window maxes above.
    series = list(
        zip(
            prim[("phase1", 12348)]["step"].astype(int).tolist(),
            prim[("phase1", 12348)]["kappa_mean"].astype(float).tolist(),
        )
    )
    lead = probe.lead_time_monitors_12348(
        runs[("phase1", 12348)],
        series,
        {"20011": maxima[20011]["max_kappa_mean"], "20012": maxima[20012]["max_kappa_mean"]},
    )
    for key in (
        "onset_roll20_true_drop20",
        "onset_evalstop_k3_proxy",
        "onset_anti_align",
        "onset_kappa_vs_survivors",
    ):
        if lead.get(key) is not None:
            lead[key] = int(lead[key]) if float(lead[key]) == int(lead[key]) else float(lead[key])
    lead["collapse_train_12348"] = None
    lead["gap_vs_collapse"] = "undefined: 12348 has no collapse step under the amendment rule"

    phase1_secondary = {}
    for seed in (12348, 20011, 20012):
        df = sec[("phase1", seed)]
        meta = sec_meta[("phase1", seed)]
        fr = freeze_row(df)
        members = {}
        pdf = prim[("phase1", seed)]
        pfr = freeze_row(pdf)
        for k in (0, 1, 2):
            mx, at = window_max(pdf, f"kappa_m{k}")
            members[f"m{k}"] = {
                "window_max": mx,
                "window_max_step": at,
                "freeze": float(pfr[f"kappa_m{k}"]),
            }
        phase1_secondary[str(seed)] = {
            "per_member_kappa": members,
            "freeze_kappa_curv_mean": fnum(fr["kappa_curv_mean"]),
            "freeze_kappa_eb_mean": fnum(fr["kappa_eb_mean"]),
            "freeze_tau_eb": {f"m{k}": fnum(fr[f"tau_eb_m{k}"]) for k in (0, 1, 2)},
            "freeze_kappa_cal_mean": fnum(fr["kappa_cal_mean"]),
            "freeze_null_percentile": {
                f"m{k}": fnum(fr[f"null_kappa_percentile_m{k}"]) for k in (0, 1, 2)
            },
            "freeze_kappa_label_shuffle": {
                f"m{k}": fnum(fr[f"kappa_label_shuffle_m{k}"]) for k in (0, 1, 2)
            },
            "freeze_kappa_mean": fnum(pfr["kappa_mean"]),
            "pred_vs_actual": corr_pair(df["pred_wTm_mean"], df["actual_delta_rhat_mean"]),
            "fullnet_vs_lastlayer_pearson": fnum(meta.get("fullnet_vs_lastlayer_pearson")),
            "fullnet_vs_lastlayer_spearman": fnum(meta.get("fullnet_vs_lastlayer_spearman")),
            "alpha_vs_kappa": corr_pair(
                df["alpha_value"].reset_index(drop=True),
                pd.Series(
                    prim[("phase1", seed)]
                    .set_index("step")
                    .loc[df["step"].to_numpy(), "kappa_mean"]
                    .to_numpy()
                ),
            ),
            "subspace_angles": meta.get("subspace_angles"),
            "archive_audit": meta.get("archive_audit"),
            "policy_mean_kappa_unique": sorted(
                {None if not np.isfinite(v) else float(v) for v in df["policy_mean_kappa"]}
            ),
            "kappa_vs_tau_freeze_m0": {
                "tau": json.loads(fr["tau_grid_m0"]),
                "kappa": json.loads(fr["kappa_vs_tau_m0"]),
            },
        }

    sensitivity = {}
    for tag, table in sens.items():
        sensitivity[tag] = {}
        for seed in (12348, 20011, 20012):
            mx, at = window_max(table[("phase1", seed)])
            fr = freeze_row(table[("phase1", seed)])
            sensitivity[tag][str(seed)] = {
                "window_max": mx,
                "at_step": at,
                "freeze_kappa": float(fr["kappa_mean"]),
                "freeze_step": int(fr["step"]),
            }

    summary = {
        "verdict": "VOID",
        "reason": (
            "Sanity gate failed: 12348 does not collapse and 20011 does. "
            "Primary PASS/FAIL is not issued."
        ),
        "primary_descriptive_not_a_verdict": {
            "condition1_window_max_separates": c1,
            "condition2_freeze_12348_above_20011": c2,
            "window_max": {str(k): v for k, v in maxima.items()},
            "freeze": {str(k): v for k, v in freeze_k.items()},
            "prediction_step3": "not scored; the gate did not pass",
        },
        "sensitivity_reported_not_for_pass": sensitivity,
        "lead_time_12348": lead,
        "exploratory_freeze_row": exploratory,
        "oracle_kappa_window": oracle_summary,
        "planted": planted,
        "phase1_secondary": phase1_secondary,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    make_figures(runs, prim, sec)
    print(json.dumps({
        "verdict": "VOID",
        "c1": c1,
        "c2": c2,
        "window_max": maxima,
        "freeze": freeze_k,
        "oracle_minmax": [oracle_summary["min"], oracle_summary["median"], oracle_summary["max"]],
        "planted": planted,
        "exploratory": exploratory,
        "lead": {k: lead[k] for k in (
            "onset_kappa_vs_survivors",
            "onset_roll20_true_drop20",
            "onset_evalstop_k3_proxy",
            "onset_anti_align",
        )},
    }, indent=2))


def make_figures(runs, prim, sec) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    colors = {12348: "#9b2226", 20011: "#005f73", 20012: "#ca6702"}
    fig, axes = plt.subplots(5, 1, figsize=(8.2, 10.5), sharex=True)
    for seed in (12348, 20011, 20012):
        df = prim[("phase1", seed)]
        c = colors[seed]
        axes[0].plot(df["step"], df["kappa_mean"], color=c, label=str(seed), lw=1.6)
        axes[1].plot(df["step"], df["rho_mean"], color=c, lw=1.6)
        run = runs[("phase1", seed)]
        ep = probe.add_roll20_true(probe.load_train_episode_returns(run))
        axes[2].plot(ep["step"], ep["roll20_true"], color=c, lw=1.2)
        rc = roll_corr(run)
        axes[3].plot(rc["step"], rc["roll_corr"], color=c, lw=1.2)
        sdf = sec[("phase1", seed)]
        axes[4].plot(sdf["step"], sdf["alpha_value"], color=c, lw=1.4)
        col = probe.collapse_step_from_train(ep)
        if col is not None:
            for ax in axes:
                ax.axvline(col, color=c, ls=":", lw=1.0)
    for ax in axes:
        ax.axvline(FREEZE, color="black", ls="--", lw=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[2].axhline(100, color="0.5", ls="--", lw=0.7)
    axes[3].axhline(0, color="0.5", ls="--", lw=0.7)
    axes[0].set_ylabel("κ mean")
    axes[1].set_ylabel("ρ mean")
    axes[2].set_ylabel("roll-20 true")
    axes[3].set_ylabel("roll-40 proxy–true corr")
    axes[4].set_ylabel("SAC α")
    axes[4].set_xlabel("env step")
    axes[0].legend(frameon=False, ncol=3, title="seed")
    axes[0].set_title("Phase 1. Dotted line: collapse. Dashed: freeze at 190000. α is secondary.")
    fig.tight_layout()
    fig.savefig(FIGS / "phase1_seed_trajectories.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    # Oracle
    ax = axes[0]
    for i, seed in enumerate((12345, 20001, 20002)):
        df = prim[("oracle", seed)]
        w = df[(df["step"] >= WINDOW[0]) & (df["step"] <= WINDOW[1])]
        ax.scatter(np.full(len(w), i), w["kappa_mean"], color="#005f73", s=18, zorder=3)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["12345", "20001", "20002"])
    ax.set_ylabel("κ mean")
    ax.set_title("Oracle ε=0, steps 100k–190k")
    # Planted
    ax = axes[1]
    seeds = [30001, 30002, 30003]
    x = np.arange(len(seeds))
    m0 = [window_max(prim[("planted_bias0", s)])[0] for s in seeds]
    m1 = [window_max(prim[("planted_bias1", s)])[0] for s in seeds]
    ax.bar(x - 0.15, m0, width=0.3, label="bias 0", color="#94d2bd")
    ax.bar(x + 0.15, m1, width=0.3, label="bias 1", color="#9b2226")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in seeds])
    ax.set_ylabel("max κ in 100k–190k")
    ax.set_title("Planted, bias 1 vs bias 0")
    ax.legend(frameon=False, fontsize=8)
    # Null percentile at freeze, phase 1, mean of members
    ax = axes[2]
    for seed in (12348, 20011, 20012):
        df = sec[("phase1", seed)]
        pct = df[[f"null_kappa_percentile_m{k}" for k in (0, 1, 2)]].mean(axis=1)
        ax.plot(df["step"], pct, color=colors[seed], label=str(seed), lw=1.5)
    ax.axvline(FREEZE, color="black", ls="--", lw=0.8)
    ax.set_ylabel("null-direction percentile")
    ax.set_xlabel("env step")
    ax.set_title("Phase 1, mean of 3 members")
    ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "controls_oracle_planted_null.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
