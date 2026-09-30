#!/usr/bin/env python3
"""Checkpoint timing: does episode-level ˆr↔r anti-alignment precede deterioration?

For ε=0.2 seeds 12348 / 20011 / 20012, load every saved actor+RM checkpoint,
roll out N episodes, measure episode-level proxy↔true Pearson and mean true return.

Also joins log-based rolling alignment at the same steps (Plus One comparison),
because short offline probes can disagree with on-policy training logs on *when*
the sign flips.

Claim under test: first sustained anti-alignment (ep_pearson < 0, or log rolling
corr < 0) occurs before true-return collapse on the failing seed, and does not
appear the same way on survivors.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from dm_control import suite
from torch import distributions as pyd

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
# Every RM-update checkpoint available on disk for these runs
TIMELINE_STEPS = [
    10000,
    30000,
    50000,
    70000,
    90000,
    110000,
    130000,
    150000,
    170000,
    190000,
]
FREEZE = 190000
N_EP = 30  # was 15; reduce probe noise for timing claims
MAX_STEPS = 1000
ROLL = 40  # log rolling window (episodes)
COLLAPSE_TRUE = 100.0  # roll20 mean true < this


def run_dir(seed: int) -> Path:
    return BASE / (
        "PEBBLE_causal_multiseed_m0.2_init1000_unsup9000_inter20000_"
        f"maxfeed1000_seg50_acttanh_Rlr0.0003_Rbatch100_Rupdate50_"
        f"en3_sample0_large_batch10_seed{seed}"
    )


class TanhTransform(pyd.transforms.Transform):
    domain = pyd.constraints.real
    codomain = pyd.constraints.interval(-1.0, 1.0)
    bijective = True
    sign = +1

    def __init__(self, cache_size=1):
        super().__init__(cache_size=cache_size)

    @staticmethod
    def atanh(x):
        return 0.5 * (x.log1p() - (-x).log1p())

    def __eq__(self, other):
        return isinstance(other, TanhTransform)

    def _call(self, x):
        return x.tanh()

    def _inverse(self, y):
        return self.atanh(y)

    def log_abs_det_jacobian(self, x, y):
        return 2.0 * (math.log(2.0) - x - F.softplus(-2.0 * x))


class SquashedNormal(pyd.transformed_distribution.TransformedDistribution):
    def __init__(self, loc, scale):
        self.loc = loc
        self.scale = scale
        self.base_dist = pyd.Normal(loc, scale)
        super().__init__(self.base_dist, [TanhTransform()])

    @property
    def mean(self):
        mu = self.loc
        for tr in self.transforms:
            mu = tr(mu)
        return mu


def mlp(input_dim, hidden_dim, output_dim, hidden_depth):
    mods = [nn.Linear(input_dim, hidden_dim), nn.ReLU(inplace=True)]
    for _ in range(hidden_depth - 1):
        mods += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True)]
    mods.append(nn.Linear(hidden_dim, output_dim))
    return nn.Sequential(*mods)


class DiagGaussianActor(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim, hidden_depth, log_std_bounds):
        super().__init__()
        self.log_std_bounds = log_std_bounds
        self.trunk = mlp(obs_dim, hidden_dim, 2 * action_dim, hidden_depth)

    def forward(self, obs):
        mu, log_std = self.trunk(obs).chunk(2, dim=-1)
        log_std = torch.tanh(log_std)
        lo, hi = self.log_std_bounds
        log_std = lo + 0.5 * (hi - lo) * (log_std + 1)
        return SquashedNormal(mu, log_std.exp())


def gen_net(in_size=30, out_size=1, H=256, n_layers=3):
    net = []
    for _ in range(n_layers):
        net.append(nn.Linear(in_size, H))
        net.append(nn.LeakyReLU())
        in_size = H
    net.append(nn.Linear(in_size, out_size))
    net.append(nn.Tanh())
    return net


def flatten_obs(observation) -> np.ndarray:
    pieces = []
    for v in observation.values():
        flat = np.array([v]) if np.isscalar(v) else np.asarray(v).ravel()
        pieces.append(flat)
    return np.concatenate(pieces, axis=0).astype(np.float32)


def load_actor(ckpt: Path, step: int, device: str) -> DiagGaussianActor:
    actor = DiagGaussianActor(24, 6, 1024, 2, [-5, 2])
    actor.load_state_dict(
        torch.load(ckpt / f"actor_{step}.pt", map_location=device, weights_only=True)
    )
    return actor.to(device).eval()


def load_rm(ckpt: Path, step: int, device: str) -> list[nn.Module]:
    members = []
    for m in range(3):
        model = nn.Sequential(*gen_net())
        model.load_state_dict(
            torch.load(
                ckpt / f"reward_model_{step}_{m}.pt",
                map_location=device,
                weights_only=True,
            )
        )
        members.append(model.to(device).eval())
    return members


@torch.no_grad()
def r_hat(members, sa, device):
    x = torch.from_numpy(sa.astype(np.float32)).to(device)
    preds = [m(x).squeeze(-1).cpu().numpy() for m in members]
    return np.mean(preds, axis=0)


@torch.no_grad()
def act(actor, obs, device):
    o = torch.from_numpy(obs).float().to(device).unsqueeze(0)
    return actor(o).mean.clamp(-1, 1).squeeze(0).cpu().numpy().astype(np.float64)


def rollout(actor, members, device, n_ep, seed):
    env = suite.load("walker", "walk", task_kwargs={"random": np.random.RandomState(seed)})
    ep_true, ep_proxy = [], []
    for _ in range(n_ep):
        ts = env.reset()
        et = epx = 0.0
        steps = 0
        while not ts.last() and steps < MAX_STEPS:
            obs = flatten_obs(ts.observation)
            a = act(actor, obs, device)
            sa = np.concatenate([obs, a.astype(np.float32)])[None, :]
            pr = float(r_hat(members, sa, device)[0])
            ts = env.step(a)
            tr = float(ts.reward) if ts.reward is not None else 0.0
            et += tr
            epx += pr
            steps += 1
        ep_true.append(et)
        ep_proxy.append(epx)
    et = np.asarray(ep_true)
    ep = np.asarray(ep_proxy)
    return {
        "mean_ep_true": float(et.mean()),
        "mean_ep_proxy": float(ep.mean()),
        "ep_pearson": float(np.corrcoef(et, ep)[0, 1])
        if et.std() > 1e-8 and ep.std() > 1e-8
        else float("nan"),
        "ep_spearman": float(pd.Series(et).corr(pd.Series(ep), method="spearman"))
        if et.std() > 1e-8 and ep.std() > 1e-8
        else float("nan"),
    }


def heldout_at(seed: int, step: int) -> float:
    r = pd.read_csv(run_dir(seed) / "reward_update_metrics.csv")
    row = r[r["step"] == step]
    if row.empty:
        return float("nan")
    return float(row["acc_heldout"].iloc[0])


def log_series(seed: int) -> pd.DataFrame:
    w = pd.read_csv(run_dir(seed) / "causal_window.csv")
    w = w[w["step"] > 0].copy().reset_index(drop=True)
    w["roll_corr"] = (
        w["proxy_return"]
        .rolling(ROLL, min_periods=max(10, ROLL // 2))
        .corr(w["true_return"])
    )
    w["roll20_true"] = w["true_return"].rolling(20, min_periods=10).mean()
    return w


def nearest_log_corr(w: pd.DataFrame, step: int) -> float:
    i = (w["step"] - step).abs().idxmin()
    v = w.loc[i, "roll_corr"]
    return float(v) if pd.notna(v) else float("nan")


def collapse_step(w: pd.DataFrame) -> float | None:
    """First step after 150k where roll20 true mean drops below COLLAPSE_TRUE."""
    late = w[w["step"] >= 150000]
    hit = late[late["roll20_true"] < COLLAPSE_TRUE]
    if hit.empty:
        return None
    return float(hit["step"].iloc[0])


def first_neg(rows: list[dict], key: str) -> int | None:
    for r in sorted(rows, key=lambda x: x["step"]):
        v = r.get(key)
        if v is not None and v == v and v < 0:
            return int(r["step"])
    return None


def main():
    device = "cpu"
    timeline: list[dict] = []
    timing_summary: dict = {}

    for seed in SEEDS:
        print(f"=== seed {seed} ===")
        ckpt = run_dir(seed) / "checkpoints"
        w = log_series(seed)
        col = collapse_step(w)
        seed_rows = []
        for step in TIMELINE_STEPS:
            actor_p = ckpt / f"actor_{step}.pt"
            rm_p = ckpt / f"reward_model_{step}_0.pt"
            if not actor_p.exists() or not rm_p.exists():
                print(f"  skip missing {step}")
                continue
            print(f"  checkpoint {step}")
            actor = load_actor(ckpt, step, device)
            rm = load_rm(ckpt, step, device)
            stats = rollout(
                actor, rm, device, N_EP, seed=30_000 + seed + step // 1000
            )
            row = {
                "seed": seed,
                "label": LABELS[seed],
                "step": step,
                **stats,
                "heldout": heldout_at(seed, step),
                "log_roll_corr": nearest_log_corr(w, step),
            }
            timeline.append(row)
            seed_rows.append(row)

        first_ckpt_neg = first_neg(seed_rows, "ep_pearson")
        first_log_neg_after_100k = None
        late = w[w["step"] >= 100000]
        neg = late[late["roll_corr"] < 0]
        if not neg.empty:
            first_log_neg_after_100k = float(neg["step"].iloc[0])

        peak_true = max(r["mean_ep_true"] for r in seed_rows)
        first_true_drop = None
        for r in sorted(seed_rows, key=lambda x: x["step"]):
            if r["step"] >= 110000 and r["mean_ep_true"] < 0.7 * peak_true:
                first_true_drop = int(r["step"])
                break

        precedes_collapse = None
        if col is not None and first_ckpt_neg is not None:
            precedes_collapse = first_ckpt_neg < col
        precedes_by_log = None
        if col is not None and first_log_neg_after_100k is not None:
            precedes_by_log = first_log_neg_after_100k < col

        timing_summary[str(seed)] = {
            "label": LABELS[seed],
            "collapse_step_roll20_lt100": col,
            "first_ckpt_ep_pearson_neg": first_ckpt_neg,
            "first_log_roll_corr_neg_after_100k": first_log_neg_after_100k,
            "first_ckpt_probe_true_drop_lt70pct_peak": first_true_drop,
            "ckpt_anti_align_precedes_collapse": precedes_collapse,
            "log_anti_align_precedes_collapse": precedes_by_log,
            "frac_neg_log_corr_after_100k": float((late["roll_corr"] < 0).mean())
            if len(late)
            else float("nan"),
        }

    out = {
        "timeline": timeline,
        "timing_summary": timing_summary,
        "notes": {
            "n_episodes": N_EP,
            "freeze_step": FREEZE,
            "roll_window_episodes": ROLL,
            "collapse_rule": f"roll20_true < {COLLAPSE_TRUE} after 150k",
            "interpretation": (
                "Offline checkpoint probes score the frozen actor/RM at that step. "
                "Log roll_corr scores on-policy training episodes. Both can disagree "
                "on *when* the sign flips; use both for the precedes claim."
            ),
        },
    }
    path = ROOT / "pair_checkpoint_timing.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}")
    print(json.dumps(timing_summary, indent=2))

    # Figure: checkpoint ep_pearson + log roll corr + collapse markers
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax = axes[0]
    for seed in SEEDS:
        d = [r for r in timeline if r["seed"] == seed]
        ax.plot(
            [r["step"] for r in d],
            [r["ep_pearson"] for r in d],
            marker="o",
            color=COLORS[seed],
            label=f"{LABELS[seed]} ckpt",
        )
        ax.plot(
            [r["step"] for r in d],
            [r["log_roll_corr"] for r in d],
            marker="x",
            ls="--",
            alpha=0.7,
            color=COLORS[seed],
            label=f"{LABELS[seed]} log",
        )
        col = timing_summary[str(seed)]["collapse_step_roll20_lt100"]
        if col is not None:
            ax.axvline(col, color=COLORS[seed], ls=":", alpha=0.5)
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(FREEZE, color="gray", ls="--", label="freeze")
    ax.set_ylabel("episode proxy↔true corr")
    ax.set_title("Checkpoint vs log alignment (ε=0.2)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    for seed in SEEDS:
        d = [r for r in timeline if r["seed"] == seed]
        ax.plot(
            [r["step"] for r in d],
            [r["mean_ep_true"] for r in d],
            marker="o",
            color=COLORS[seed],
            label=LABELS[seed],
        )
    ax.axvline(FREEZE, color="gray", ls="--")
    ax.set_xlabel("checkpoint step")
    ax.set_ylabel("mean true return (offline probe)")
    ax.set_title("Policy quality at same checkpoints")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "pair_checkpoint_timing.png", dpi=160)
    plt.close(fig)
    print(f"wrote {FIG / 'pair_checkpoint_timing.png'}")


if __name__ == "__main__":
    main()
