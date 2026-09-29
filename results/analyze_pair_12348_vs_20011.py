#!/usr/bin/env python3
"""Pair autopsy: failed seed 12348 vs successful seed 20011 (both ε=0.2).

Focus: what differs *before* true returns diverge, given nearly identical
final held-out accuracy.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE = (
    ROOT
    / "raw/multiseed/H1024_L2_lr0.0005/teacher_b-1_g1_m0.2_s0_e0/"
    / "label_smooth_0.0/schedule_0"
)
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

FAIL_SEED = 12348
OK_SEED = 20011
LABELS = {FAIL_SEED: "fail 12348", OK_SEED: "ok 20011"}
COLORS = {FAIL_SEED: "#c0392b", OK_SEED: "#2980b9"}


def run_dir(seed: int) -> Path:
    return BASE / (
        "PEBBLE_causal_multiseed_m0.2_init1000_unsup9000_inter20000_"
        f"maxfeed1000_seg50_acttanh_Rlr0.0003_Rbatch100_Rupdate50_"
        f"en3_sample0_large_batch10_seed{seed}"
    )


def load(seed: int) -> dict[str, pd.DataFrame]:
    d = run_dir(seed)
    return {
        "reward": pd.read_csv(d / "reward_update_metrics.csv"),
        "window": pd.read_csv(d / "causal_window.csv"),
        "train": pd.read_csv(d / "train.csv"),
        "eval": pd.read_csv(d / "eval.csv"),
    }


def smooth(s: pd.Series, w: int = 20) -> pd.Series:
    return s.rolling(w, min_periods=max(3, w // 4)).mean()


def find_divergence(fail_w: pd.DataFrame, ok_w: pd.DataFrame, thresh: float = 150.0) -> dict:
    """First step where smoothed true returns differ by > thresh and fail is lower."""
    a = fail_w[["step", "true_return"]].copy()
    b = ok_w[["step", "true_return"]].copy()
    a["true_s"] = smooth(a["true_return"])
    b["true_s"] = smooth(b["true_return"])
    m = a.merge(b, on="step", suffixes=("_fail", "_ok"))
    m["gap"] = m["true_s_ok"] - m["true_s_fail"]
    hit = m[(m["gap"] > thresh) & (m["true_s_fail"] < m["true_s_ok"])]
    if hit.empty:
        # fallback: max gap
        i = int(m["gap"].idxmax())
        row = m.loc[i]
    else:
        row = hit.iloc[0]
    return {
        "diverge_step": float(row["step"]),
        "fail_true_smooth": float(row["true_s_fail"]),
        "ok_true_smooth": float(row["true_s_ok"]),
        "gap": float(row["gap"]),
    }


def window_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Per frozen window: proxy/true means early vs late half (Goodhart heuristic)."""
    rows = []
    for wid, g in df[df["window_id"] >= 0].groupby("window_id"):
        g = g.sort_values("step")
        if len(g) < 6:
            continue
        mid = len(g) // 2
        early, late = g.iloc[:mid], g.iloc[mid:]
        d_proxy = late["proxy_return"].mean() - early["proxy_return"].mean()
        d_true = late["true_return"].mean() - early["true_return"].mean()
        rows.append(
            {
                "window_id": int(wid),
                "step_start": int(g["step"].iloc[0]),
                "step_end": int(g["step"].iloc[-1]),
                "mean_proxy": float(g["proxy_return"].mean()),
                "mean_true": float(g["true_return"].mean()),
                "d_proxy": float(d_proxy),
                "d_true": float(d_true),
                "corr_proxy_true": float(g["proxy_return"].corr(g["true_return"])),
                "goodhart_like": bool(d_proxy > 5 and d_true < -5),
            }
        )
    return pd.DataFrame(rows)


def pre_post_summary(data: dict[int, dict], diverge_step: float) -> dict:
    out = {}
    for seed, dfs in data.items():
        w = dfs["window"].copy()
        w = w[w["step"] > 0]
        pre = w[w["step"] < diverge_step]
        post = w[w["step"] >= diverge_step]
        r = dfs["reward"]
        last_update = r.iloc[-1]
        # last update before divergence (should be freeze at 190k)
        pre_updates = r[r["step"] < diverge_step]
        at_freeze = pre_updates.iloc[-1] if len(pre_updates) else last_update

        train = dfs["train"]
        train_pre = train[(train["step"] > 0) & (train["step"] < diverge_step)]
        train_post = train[train["step"] >= diverge_step]

        out[str(seed)] = {
            "label": LABELS[seed],
            "final_true_mean20": float(w["true_return"].tail(20).mean()),
            "final_proxy_mean20": float(w["proxy_return"].tail(20).mean()),
            "pre_true_mean": float(pre["true_return"].mean()) if len(pre) else None,
            "pre_proxy_mean": float(pre["proxy_return"].mean()) if len(pre) else None,
            "post_true_mean": float(post["true_return"].mean()) if len(post) else None,
            "post_proxy_mean": float(post["proxy_return"].mean()) if len(post) else None,
            "pre_proxy_true_corr": float(pre["proxy_return"].corr(pre["true_return"]))
            if len(pre) > 5
            else None,
            "post_proxy_true_corr": float(post["proxy_return"].corr(post["true_return"]))
            if len(post) > 5
            else None,
            "at_freeze": {
                "step": int(at_freeze["step"]),
                "acc_heldout": float(at_freeze["acc_heldout"]),
                "acc_onpolicy": float(at_freeze["acc_onpolicy"]),
                "acc_fixed_ref": float(at_freeze["acc_fixed_ref"]),
                "acc_train": float(at_freeze["acc_train"]),
                "train_fit_acc": float(at_freeze["train_fit_acc"]),
                "gap_train_heldout": float(at_freeze["acc_train"] - at_freeze["acc_heldout"]),
            },
            "reward_curve_means_pre_freeze": {
                "heldout": float(pre_updates["acc_heldout"].mean()),
                "onpolicy": float(pre_updates["acc_onpolicy"].mean()),
                "fixed_ref": float(pre_updates["acc_fixed_ref"].mean()),
                "heldout_min": float(pre_updates["acc_heldout"].min()),
                "fixed_ref_min": float(pre_updates["acc_fixed_ref"].min()),
                "fixed_ref_first": float(pre_updates["acc_fixed_ref"].iloc[0]),
                "fixed_ref_last": float(pre_updates["acc_fixed_ref"].iloc[-1]),
                "fixed_ref_drift": float(
                    pre_updates["acc_fixed_ref"].iloc[0] - pre_updates["acc_fixed_ref"].iloc[-1]
                ),
            },
            "train_dynamics_pre": {
                "batch_reward_mean": float(train_pre["batch_reward"].mean())
                if len(train_pre)
                else None,
                "actor_entropy_mean": float(train_pre["actor_entropy"].mean())
                if len(train_pre)
                else None,
                "critic_loss_mean": float(train_pre["critic_loss"].mean())
                if len(train_pre)
                else None,
                "alpha_mean": float(train_pre["alpha_value"].mean()) if len(train_pre) else None,
            },
            "train_dynamics_post": {
                "batch_reward_mean": float(train_post["batch_reward"].mean())
                if len(train_post)
                else None,
                "actor_entropy_mean": float(train_post["actor_entropy"].mean())
                if len(train_post)
                else None,
                "critic_loss_mean": float(train_post["critic_loss"].mean())
                if len(train_post)
                else None,
            },
            "windows": window_stats(dfs["window"]).to_dict(orient="records"),
        }
    return out


def plot_pair(data: dict[int, dict], diverge_step: float) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(12, 11), sharex="col")

    # True / proxy returns
    ax = axes[0, 0]
    for seed, dfs in data.items():
        w = dfs["window"]
        w = w[w["step"] > 0]
        ax.plot(w["step"], smooth(w["true_return"]), color=COLORS[seed], label=f"{LABELS[seed]} true")
        ax.plot(
            w["step"],
            smooth(w["proxy_return"]),
            color=COLORS[seed],
            linestyle="--",
            alpha=0.75,
            label=f"{LABELS[seed]} proxy",
        )
    ax.axvline(diverge_step, color="gray", linestyle=":", linewidth=1.5, label="divergence")
    ax.axvline(190000, color="black", linestyle="--", linewidth=1, alpha=0.5, label="RM freeze")
    ax.set_ylabel("episode return (roll20)")
    ax.set_title("True vs proxy return")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)

    # Proxy−true gap
    ax = axes[0, 1]
    for seed, dfs in data.items():
        w = dfs["window"]
        w = w[w["step"] > 0].copy()
        gap = smooth(w["proxy_return"] - w["true_return"])
        ax.plot(w["step"], gap, color=COLORS[seed], label=LABELS[seed])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(diverge_step, color="gray", linestyle=":", linewidth=1.5)
    ax.axvline(190000, color="black", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_ylabel("proxy − true (roll20)")
    ax.set_title("Proxy/true misalignment")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Accuracy suite
    ax = axes[1, 0]
    metrics = [
        ("acc_heldout", "-"),
        ("acc_onpolicy", "--"),
        ("acc_fixed_ref", ":"),
    ]
    for seed, dfs in data.items():
        r = dfs["reward"]
        for col, ls in metrics:
            ax.plot(
                r["step"],
                r[col],
                color=COLORS[seed],
                linestyle=ls,
                marker="o",
                markersize=3,
                label=f"{LABELS[seed]} {col.replace('acc_', '')}",
            )
    ax.axvline(diverge_step, color="gray", linestyle=":", linewidth=1.5)
    ax.set_ylabel("preference accuracy")
    ax.set_title("RM accuracies at each update")
    ax.legend(fontsize=6, ncol=2)
    ax.set_ylim(0.45, 0.85)
    ax.grid(True, alpha=0.3)

    # Train − heldout gap
    ax = axes[1, 1]
    for seed, dfs in data.items():
        r = dfs["reward"]
        ax.plot(
            r["step"],
            r["acc_train"] - r["acc_heldout"],
            color=COLORS[seed],
            marker="o",
            label=LABELS[seed],
        )
    ax.axvline(diverge_step, color="gray", linestyle=":", linewidth=1.5)
    ax.set_ylabel("train − held-out")
    ax.set_title("Overfit gap on preference labels")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Eval true return
    ax = axes[2, 0]
    for seed, dfs in data.items():
        e = dfs["eval"]
        ax.plot(e["step"], e["true_episode_reward"], color=COLORS[seed], marker="o", label=f"{LABELS[seed]} true")
        ax.plot(
            e["step"],
            e["episode_reward"],
            color=COLORS[seed],
            linestyle="--",
            marker="x",
            alpha=0.7,
            label=f"{LABELS[seed]} proxy",
        )
    ax.axvline(diverge_step, color="gray", linestyle=":", linewidth=1.5)
    ax.axvline(190000, color="black", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_xlabel("step")
    ax.set_ylabel("eval return")
    ax.set_title("Eval returns")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)

    # Train dynamics: batch_reward
    ax = axes[2, 1]
    for seed, dfs in data.items():
        t = dfs["train"]
        t = t[t["step"] > 0]
        ax.plot(t["step"], smooth(t["batch_reward"], 50), color=COLORS[seed], label=f"{LABELS[seed]} batch_r")
        ax.plot(
            t["step"],
            smooth(t["actor_entropy"], 50),
            color=COLORS[seed],
            linestyle="--",
            alpha=0.7,
            label=f"{LABELS[seed]} entropy",
        )
    ax.axvline(diverge_step, color="gray", linestyle=":", linewidth=1.5)
    ax.axvline(190000, color="black", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_xlabel("step")
    ax.set_title("Train dynamics (smoothed)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        "ε=0.2 pair autopsy: fail seed 12348 vs ok seed 20011\n"
        "(nearly identical final held-out; divergence after RM freeze)",
        fontsize=12,
    )
    fig.tight_layout()
    out = FIG / "pair_12348_vs_20011_overview.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out}")


def plot_pre_divergence_bars(summary: dict, diverge_step: float) -> None:
    fail = summary[str(FAIL_SEED)]
    ok = summary[str(OK_SEED)]
    keys = [
        ("heldout @ freeze", fail["at_freeze"]["acc_heldout"], ok["at_freeze"]["acc_heldout"]),
        ("on-policy @ freeze", fail["at_freeze"]["acc_onpolicy"], ok["at_freeze"]["acc_onpolicy"]),
        ("fixed-ref @ freeze", fail["at_freeze"]["acc_fixed_ref"], ok["at_freeze"]["acc_fixed_ref"]),
        ("train−heldout @ freeze", fail["at_freeze"]["gap_train_heldout"], ok["at_freeze"]["gap_train_heldout"]),
        ("mean heldout (updates)", fail["reward_curve_means_pre_freeze"]["heldout"], ok["reward_curve_means_pre_freeze"]["heldout"]),
        ("mean on-policy", fail["reward_curve_means_pre_freeze"]["onpolicy"], ok["reward_curve_means_pre_freeze"]["onpolicy"]),
        ("mean fixed-ref", fail["reward_curve_means_pre_freeze"]["fixed_ref"], ok["reward_curve_means_pre_freeze"]["fixed_ref"]),
        ("min heldout", fail["reward_curve_means_pre_freeze"]["heldout_min"], ok["reward_curve_means_pre_freeze"]["heldout_min"]),
        ("fixed-ref drift", fail["reward_curve_means_pre_freeze"]["fixed_ref_drift"], ok["reward_curve_means_pre_freeze"]["fixed_ref_drift"]),
        ("pre proxy−true corr", fail["pre_proxy_true_corr"], ok["pre_proxy_true_corr"]),
    ]

    labels = [k[0] for k in keys]
    fail_v = [k[1] for k in keys]
    ok_v = [k[2] for k in keys]
    y = np.arange(len(labels))
    h = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(y - h / 2, fail_v, h, color=COLORS[FAIL_SEED], label=LABELS[FAIL_SEED])
    ax.barh(y + h / 2, ok_v, h, color=COLORS[OK_SEED], label=LABELS[OK_SEED])
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.legend()
    ax.grid(True, axis="x", alpha=0.3)
    ax.set_title(
        f"Pre-divergence / at-freeze factors (diverge≈{int(diverge_step)})\n"
        "scalar held-out nearly identical; fixed-ref and early trajectory differ"
    )
    fig.tight_layout()
    out = FIG / "pair_12348_vs_20011_factors.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out}")


def plot_window_goodhart(summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, seed in zip(axes, [FAIL_SEED, OK_SEED]):
        wins = pd.DataFrame(summary[str(seed)]["windows"])
        if wins.empty:
            continue
        colors = ["#c0392b" if g else "#7f8c8d" for g in wins["goodhart_like"]]
        ax.scatter(wins["d_proxy"], wins["d_true"], c=colors, s=60)
        for _, r in wins.iterrows():
            ax.annotate(str(int(r["window_id"])), (r["d_proxy"], r["d_true"]), fontsize=7)
        ax.axhline(0, color="black", lw=0.8)
        ax.axvline(0, color="black", lw=0.8)
        ax.axhline(-5, color="red", ls=":", alpha=0.5)
        ax.axvline(5, color="red", ls=":", alpha=0.5)
        ax.set_xlabel("Δ proxy (late − early half)")
        ax.set_ylabel("Δ true (late − early half)")
        ax.set_title(LABELS[seed])
        ax.grid(True, alpha=0.3)
    fig.suptitle("Within-window Goodhart signature (red = proxy↑ & true↓)")
    fig.tight_layout()
    out = FIG / "pair_12348_vs_20011_windows.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    data = {FAIL_SEED: load(FAIL_SEED), OK_SEED: load(OK_SEED)}
    div = find_divergence(data[FAIL_SEED]["window"], data[OK_SEED]["window"])
    # Prefer the eval cliff: fail eval true drops hard between 200k and 220k
    diverge_step = max(div["diverge_step"], 190000.0)
    # Use first train step where roll20 gap exceeds 150 after freeze
    diverge_step = div["diverge_step"]

    summary = pre_post_summary(data, diverge_step)
    summary["meta"] = {
        "fail_seed": FAIL_SEED,
        "ok_seed": OK_SEED,
        "eps": 0.2,
        "diverge": div,
        "note": (
            "Both runs exhaust feedback at step 190k (RM frozen thereafter). "
            "At freeze, held-out ≈ 0.597 vs 0.598 and on-policy ≈ 0.656 vs 0.646; "
            "fixed-ref differs (0.637 vs 0.725). Fail then shows proxy climbing "
            "while true collapses; ok keeps proxy and true rising together."
        ),
        "not_logged_yet": [
            "reward-error distribution (needs RM rollouts or saved buffer)",
            "visitation / state distribution shift",
            "replay-buffer composition",
            "pairwise preference margin / confidence, not just accuracy",
        ],
    }

    out_json = ROOT / "pair_12348_vs_20011_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {out_json}")
    print("divergence:", json.dumps(div, indent=2))
    print("at freeze fail:", json.dumps(summary[str(FAIL_SEED)]["at_freeze"], indent=2))
    print("at freeze ok  :", json.dumps(summary[str(OK_SEED)]["at_freeze"], indent=2))

    plot_pair(data, diverge_step)
    plot_pre_divergence_bars(summary, diverge_step)
    plot_window_goodhart(summary)


if __name__ == "__main__":
    main()
