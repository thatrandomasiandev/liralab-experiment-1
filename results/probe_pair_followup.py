#!/usr/bin/env python3
"""Multi-checkpoint / multi-seed probe for ε=0.2 pair follow-up.

1) Timeline: at each RM-update checkpoint, measure episode-level proxy↔true
   Pearson for fail 12348 and ok 20011 (own actor + own RM), plus mean true return.
2) Predictor: at freeze (190k), compare episode-level alignment vs held-out as
   predictors of final return across seeds 12348, 20011, 20012.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dm_control import suite
from torch import distributions as pyd
import math
import pandas as pd

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BASE = (
    ROOT
    / "raw/multiseed/H1024_L2_lr0.0005/teacher_b-1_g1_m0.2_s0_e0/"
    / "label_smooth_0.0/schedule_0"
)

FAIL, OK, OK2 = 12348, 20011, 20012
LABELS = {FAIL: "fail_12348", OK: "ok_20011", OK2: "ok_20012"}
COLORS = {FAIL: "#c0392b", OK: "#2980b9", OK2: "#27ae60"}
TIMELINE_STEPS = [50000, 90000, 110000, 130000, 150000, 170000, 190000]
FREEZE = 190000
N_EP = 15
MAX_STEPS = 1000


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
    step_true, step_proxy = [], []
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
            step_true.append(tr)
            step_proxy.append(pr)
            steps += 1
        ep_true.append(et)
        ep_proxy.append(epx)
    et = np.asarray(ep_true)
    ep = np.asarray(ep_proxy)
    st = np.asarray(step_true)
    sp = np.asarray(step_proxy)
    return {
        "mean_ep_true": float(et.mean()),
        "mean_ep_proxy": float(ep.mean()),
        "ep_pearson": float(np.corrcoef(et, ep)[0, 1]) if et.std() > 1e-8 and ep.std() > 1e-8 else float("nan"),
        "step_pearson": float(np.corrcoef(st, sp)[0, 1]) if st.std() > 1e-8 and sp.std() > 1e-8 else float("nan"),
        "err_mae": float(np.abs(sp - st).mean()),
    }


def final_true(seed: int) -> float:
    w = pd.read_csv(run_dir(seed) / "causal_window.csv")
    w = w[w["step"] > 0]
    return float(w["true_return"].tail(20).mean())


def heldout_at(seed: int, step: int) -> float:
    r = pd.read_csv(run_dir(seed) / "reward_update_metrics.csv")
    row = r[r["step"] == step]
    if row.empty:
        return float("nan")
    return float(row["acc_heldout"].iloc[0])


def main():
    device = "cpu"
    timeline = []
    for seed in [FAIL, OK]:
        ckpt = run_dir(seed) / "checkpoints"
        for step in TIMELINE_STEPS:
            print(f"timeline seed={seed} step={step}")
            actor = load_actor(ckpt, step, device)
            rm = load_rm(ckpt, step, device)
            stats = rollout(actor, rm, device, N_EP, seed=10_000 + seed + step // 1000)
            timeline.append(
                {
                    "seed": seed,
                    "label": LABELS[seed],
                    "step": step,
                    **stats,
                    "heldout": heldout_at(seed, step),
                }
            )

    freeze_rows = []
    for seed in [FAIL, OK, OK2]:
        print(f"freeze seed={seed}")
        ckpt = run_dir(seed) / "checkpoints"
        actor = load_actor(ckpt, FREEZE, device)
        rm = load_rm(ckpt, FREEZE, device)
        stats = rollout(actor, rm, device, N_EP, seed=20_000 + seed)
        freeze_rows.append(
            {
                "seed": seed,
                "label": LABELS[seed],
                "step": FREEZE,
                **stats,
                "heldout_freeze": heldout_at(seed, FREEZE),
                "final_true": final_true(seed),
            }
        )

    # predictor correlations (n=3)
    fr = pd.DataFrame(freeze_rows)
    pred = {}
    for col in ["ep_pearson", "step_pearson", "heldout_freeze", "mean_ep_true"]:
        if fr[col].std() < 1e-12:
            pred[col] = {"pearson_with_final": None}
        else:
            pred[col] = {
                "pearson_with_final": float(np.corrcoef(fr[col], fr["final_true"])[0, 1])
            }

    out = {
        "timeline": timeline,
        "freeze_predictor": freeze_rows,
        "predictor_correlations_n3": pred,
        "notes": {
            "n_episodes": N_EP,
            "diverge_approx_from_logs": 222000,
            "freeze_step": FREEZE,
        },
    }
    path = ROOT / "pair_followup_timeline_summary.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}")
    print(json.dumps({"freeze": freeze_rows, "pred": pred}, indent=2))

    # plot timeline
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    for seed in [FAIL, OK]:
        d = [r for r in timeline if r["seed"] == seed]
        ax.plot(
            [r["step"] for r in d],
            [r["ep_pearson"] for r in d],
            marker="o",
            color=COLORS[seed],
            label=LABELS[seed],
        )
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(FREEZE, color="gray", ls="--", label="freeze")
    ax.axvline(222000, color="gray", ls=":", label="~diverge")
    ax.set_xlabel("checkpoint step")
    ax.set_ylabel("episode proxy↔true Pearson")
    ax.set_title("When does anti-alignment appear?")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    for seed in [FAIL, OK]:
        d = [r for r in timeline if r["seed"] == seed]
        ax.plot(
            [r["step"] for r in d],
            [r["mean_ep_true"] for r in d],
            marker="o",
            color=COLORS[seed],
            label=LABELS[seed],
        )
    ax.axvline(FREEZE, color="gray", ls="--")
    ax.axvline(222000, color="gray", ls=":")
    ax.set_xlabel("checkpoint step")
    ax.set_ylabel("mean true return (probe)")
    ax.set_title("Policy quality at same checkpoints")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "pair_alignment_timeline.png", dpi=160)
    plt.close(fig)

    # freeze predictor scatter
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for _, r in fr.iterrows():
        ax.scatter(
            r["ep_pearson"],
            r["final_true"],
            s=80,
            color=COLORS[int(r["seed"])],
            label=f"{r['label']} (heldout={r['heldout_freeze']:.3f})",
        )
    ax.set_xlabel("freeze episode proxy↔true Pearson")
    ax.set_ylabel("final true return (last 20)")
    ax.set_title("Freeze alignment vs final return (ε=0.2, n=3)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "pair_freeze_alignment_vs_final.png", dpi=160)
    plt.close(fig)
    print("wrote figures")


if __name__ == "__main__":
    main()
