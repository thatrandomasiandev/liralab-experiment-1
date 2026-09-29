#!/usr/bin/env python3
"""Exp1 — answer Ruiqi's three follow-ups from existing artifacts (no new CARC jobs).

Q1 Timing: when does episode-level anti-alignment appear vs policy divergence?
Q2 Predictor: freeze-time proxy↔true alignment vs held-out across ε=0.2 seeds.
Q3 Lit map: what properties make a preference RM useful for downstream RL?

Primary timing signal = training-log rolling episode correlation (causal_window.csv).
Offline checkpoint Pearson is reported as a secondary, noisier probe
(see pair_checkpoint_timing.json).

Outputs:
  ruiqi_three_asks_summary.json
  figures/ruiqi_three_asks.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BASE = (
    ROOT
    / "raw/multiseed/H1024_L2_lr0.0005/teacher_b-1_g1_m0.2_s0_e0/"
    / "label_smooth_0.0/schedule_0"
)
SEEDS = [12348, 20011, 20012]
LABELS = {12348: "fail_12348", 20011: "ok_20011", 20012: "ok_20012"}
COLORS = {12348: "#c0392b", 20011: "#2980b9", 20012: "#27ae60"}
FREEZE = 190_000
ROLL = 40
COLLAPSE_THR = 100.0


def run_dir(seed: int) -> Path:
    return BASE / (
        "PEBBLE_causal_multiseed_m0.2_init1000_unsup9000_inter20000_"
        f"maxfeed1000_seg50_acttanh_Rlr0.0003_Rbatch100_Rupdate50_"
        f"en3_sample0_large_batch10_seed{seed}"
    )


def load_window(seed: int) -> pd.DataFrame:
    w = pd.read_csv(run_dir(seed) / "causal_window.csv")
    w = w[w["step"] > 0].copy().reset_index(drop=True)
    w["roll_corr"] = (
        w["proxy_return"]
        .rolling(ROLL, min_periods=max(10, ROLL // 2))
        .corr(w["true_return"])
    )
    w["roll20_true"] = w["true_return"].rolling(20, min_periods=10).mean()
    return w


def load_reward_metrics(seed: int) -> pd.DataFrame:
    return pd.read_csv(run_dir(seed) / "reward_update_metrics.csv")


def block_corr(w: pd.DataFrame, lo: float, hi: float | None) -> float:
    m = w["step"] >= lo
    if hi is not None:
        m &= w["step"] < hi
    g = w.loc[m]
    if len(g) < 5 or g["proxy_return"].std() < 1e-8 or g["true_return"].std() < 1e-8:
        return float("nan")
    return float(g["proxy_return"].corr(g["true_return"]))


def first_neg_after(w: pd.DataFrame, after: float) -> float | None:
    late = w[w["step"] >= after]
    neg = late[late["roll_corr"] < 0]
    if neg.empty:
        return None
    return float(neg["step"].iloc[0])


def collapse_step(w: pd.DataFrame) -> float | None:
    late = w[w["step"] >= 150_000]
    hit = late[late["roll20_true"] < COLLAPSE_THR]
    if hit.empty:
        return None
    return float(hit["step"].iloc[0])


def metrics_at(rm: pd.DataFrame, step: int) -> dict:
    row = rm[rm["step"] == step]
    if row.empty:
        return {
            "heldout": float("nan"),
            "onpolicy": float("nan"),
            "fixed_ref": float("nan"),
            "train": float("nan"),
        }
    r = row.iloc[0]
    return {
        "heldout": float(r["acc_heldout"]),
        "onpolicy": float(r["acc_onpolicy"]),
        "fixed_ref": float(r["acc_fixed_ref"]),
        "train": float(r["acc_train"]),
    }


def fixed_ref_drift(rm: pd.DataFrame) -> float:
    """first − last held fixed-ref accuracy (positive => got worse)."""
    if rm.empty:
        return float("nan")
    return float(rm["acc_fixed_ref"].iloc[0] - rm["acc_fixed_ref"].iloc[-1])


def main() -> None:
    q1_timing = {}
    q2_rows = []
    series = {}

    for seed in SEEDS:
        w = load_window(seed)
        rm = load_reward_metrics(seed)
        series[seed] = w
        col = collapse_step(w)
        first_neg_100k = first_neg_after(w, 100_000)
        after_100 = w[w["step"] >= 100_000]
        frac_neg = float((after_100["roll_corr"] < 0).mean()) if len(after_100) else float("nan")

        q1_timing[str(seed)] = {
            "label": LABELS[seed],
            "first_neg_roll_corr_after_100k": first_neg_100k,
            "frac_neg_roll_corr_after_100k": frac_neg,
            "corr_block_100_190": block_corr(w, 100_000, FREEZE),
            "corr_block_150_190": block_corr(w, 150_000, FREEZE),
            "corr_post_freeze": block_corr(w, FREEZE, None),
            "collapse_step_roll20_lt100": col,
            "anti_align_precedes_collapse": (
                first_neg_100k is not None and col is not None and first_neg_100k < col
            ),
            "gap_collapse_minus_first_neg": (
                None if first_neg_100k is None or col is None else float(col - first_neg_100k)
            ),
        }

        freeze = metrics_at(rm, FREEZE)
        q2_rows.append(
            {
                "seed": seed,
                "label": LABELS[seed],
                "pre_freeze_corr_150_190": block_corr(w, 150_000, FREEZE),
                **{f"freeze_{k}": v for k, v in freeze.items()},
                "fixed_ref_drift_first_minus_last": fixed_ref_drift(rm),
                "final_true_last20": float(w["true_return"].tail(20).mean()),
            }
        )

    fr = pd.DataFrame(q2_rows)
    pred = {}
    for col in [
        "pre_freeze_corr_150_190",
        "freeze_heldout",
        "freeze_onpolicy",
        "freeze_fixed_ref",
        "fixed_ref_drift_first_minus_last",
    ]:
        if fr[col].std(ddof=0) < 1e-12:
            pred[col] = None
        else:
            pred[col] = float(np.corrcoef(fr[col], fr["final_true_last20"])[0, 1])

    # Offline checkpoint probe caveats (from prior run)
    ckpt_path = ROOT / "pair_checkpoint_timing.json"
    ckpt_note = None
    if ckpt_path.exists():
        ckpt = json.loads(ckpt_path.read_text())
        ckpt_note = {
            "source": str(ckpt_path.name),
            "summary": ckpt.get("timing_summary"),
            "takeaway": (
                "Offline N=30 checkpoint episode Pearson did not flip negative for "
                "fail before collapse; log rolling corr did. Prefer logs for Q1."
            ),
        }

    lit = {
        "question": "What makes a preference-learned RM useful for downstream RL?",
        "schools": [
            {
                "name": "Misidentification / accuracy ≠ optimizable ranking",
                "refs": [
                    "Tien et al. 2023 https://arxiv.org/abs/2204.06601",
                    "Kim et al. 2025 https://arxiv.org/abs/2505.12763",
                ],
                "mechanism": (
                    "Pairwise fit can look fine while the scalar field ranks "
                    "behaviors wrong under optimization."
                ),
                "maps_to_walker": (
                    "Freeze: held-out ~0.597 vs 0.598 but episode Σˆr↔Σr opposite; "
                    "cross-RM score corr ~0; similar visitation."
                ),
            },
            {
                "name": "Overoptimization / query–policy mismatch",
                "refs": [
                    "Gao et al. 2023 https://arxiv.org/abs/2210.10760",
                    "Hu et al. 2024 https://arxiv.org/abs/2305.17400",
                ],
                "mechanism": (
                    "Optimizing a flawed proxy harder (or under shifted d^π) "
                    "can drop gold performance."
                ),
                "maps_to_walker": (
                    "Post-freeze fail: proxy climbs while true collapses; "
                    "~310k SAC steps after feedback ends."
                ),
            },
        ],
        "not_supported_here": [
            "Average ensemble disagreement as separator (fail lower than ok at freeze).",
            "Causal/spurious feature ablations (not measured).",
        ],
        "paper_thesis": (
            "Pairwise preference accuracy can hide opposite return rankings; "
            "SAC amplifies that after freeze — not merely 'noise hurts PEBBLE'."
        ),
    }

    out = {
        "claim": (
            "Similarly accurate preference RMs can induce opposite episode-level "
            "proxy–true rankings; that gap precedes collapse on the failing seed "
            "and tracks finals better than held-out in this n=3 ε=0.2 set."
        ),
        "q1_timing": q1_timing,
        "q2_freeze_predictors": q2_rows,
        "q2_corr_with_final_n3": pred,
        "q3_lit_map": lit,
        "offline_checkpoint_probe": ckpt_note,
        "protocol": {
            "env": "walker-walk",
            "teacher": "Mistake ε=0.2",
            "seeds": SEEDS,
            "freeze_step": FREEZE,
            "roll_window_episodes": ROLL,
            "collapse_rule": f"roll20_true < {COLLAPSE_THR} after 150k",
            "evidence_rung": "diagnostic",
        },
    }
    out_path = ROOT / "ruiqi_three_asks_summary.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"wrote {out_path}")
    print(json.dumps({"q1": q1_timing, "q2_pred": pred}, indent=2))

    # Figure: timing curves + predictor scatter
    fig = plt.figure(figsize=(11, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1])

    ax0 = fig.add_subplot(gs[0, :])
    for seed in SEEDS:
        w = series[seed]
        ax0.plot(
            w["step"],
            w["roll_corr"],
            color=COLORS[seed],
            alpha=0.85,
            label=LABELS[seed],
        )
        col = q1_timing[str(seed)]["collapse_step_roll20_lt100"]
        if col is not None:
            ax0.axvline(col, color=COLORS[seed], ls=":", alpha=0.6)
    ax0.axhline(0, color="black", lw=0.8)
    ax0.axvline(FREEZE, color="gray", ls="--", label="freeze")
    ax0.set_ylabel(f"rolling-{ROLL} proxy↔true corr")
    ax0.set_xlabel("env step")
    ax0.set_title("Q1: anti-alignment vs collapse (training logs)")
    ax0.legend(fontsize=8, ncol=4)
    ax0.grid(True, alpha=0.3)
    ax0.set_xlim(0, 500_000)

    ax1 = fig.add_subplot(gs[1, 0])
    for _, r in fr.iterrows():
        ax1.scatter(
            r["pre_freeze_corr_150_190"],
            r["final_true_last20"],
            s=90,
            color=COLORS[int(r["seed"])],
            label=r["label"],
        )
    ax1.set_xlabel("pre-freeze episode corr [150k,190k]")
    ax1.set_ylabel("final true return (last 20)")
    ax1.set_title(f"Q2: alignment vs final (r={pred['pre_freeze_corr_150_190']:.2f})")
    ax1.legend(fontsize=7)
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[1, 1])
    for _, r in fr.iterrows():
        ax2.scatter(
            r["freeze_heldout"],
            r["final_true_last20"],
            s=90,
            color=COLORS[int(r["seed"])],
            label=r["label"],
        )
    ax2.set_xlabel("held-out pref acc @ freeze")
    ax2.set_ylabel("final true return (last 20)")
    ax2.set_title(f"Q2: held-out vs final (r={pred['freeze_heldout']:.2f})")
    ax2.legend(fontsize=7)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig_path = FIG / "ruiqi_three_asks.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)
    print(f"wrote {fig_path}")


if __name__ == "__main__":
    main()
