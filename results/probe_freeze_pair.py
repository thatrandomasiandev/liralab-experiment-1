#!/usr/bin/env python3
"""Offline freeze-checkpoint probe for fail 12348 vs ok 20011.

Loads actor + RM at a given step (default 190k = last RM update / freeze),
rolls out each policy in dm_control walker-walk, and compares:
  - proxy vs true reward alignment / error distribution
  - ensemble disagreement
  - visitation (state feature means + pairwise distances)
  - cross-scoring (fail policy under ok RM and vice versa)

Standalone: does not import BPref.utils (avoids gym dependency).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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
FAIL, OK = 12348, 20011
LABELS = {FAIL: "fail_12348", OK: "ok_20011"}
COLORS = {FAIL: "#c0392b", OK: "#2980b9"}
STEP = 190000
N_EPISODES = 20
MAX_STEPS = 1000  # dmc walker default episode length


def run_dir(seed: int) -> Path:
    return BASE / (
        "PEBBLE_causal_multiseed_m0.2_init1000_unsup9000_inter20000_"
        f"maxfeed1000_seg50_acttanh_Rlr0.0003_Rbatch100_Rupdate50_"
        f"en3_sample0_large_batch10_seed{seed}"
    )


# --- minimal actor (copied from BPref, no gym) ---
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
    if hidden_depth == 0:
        mods = [nn.Linear(input_dim, output_dim)]
    else:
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


def gen_net(in_size=1, out_size=1, H=256, n_layers=3, activation="tanh"):
    net = []
    for _ in range(n_layers):
        net.append(nn.Linear(in_size, H))
        net.append(nn.LeakyReLU())
        in_size = H
    net.append(nn.Linear(in_size, out_size))
    if activation == "tanh":
        net.append(nn.Tanh())
    return net


def flatten_obs(observation) -> np.ndarray:
    pieces = []
    for v in observation.values():
        flat = np.array([v]) if np.isscalar(v) else np.asarray(v).ravel()
        pieces.append(flat)
    return np.concatenate(pieces, axis=0).astype(np.float32)


def load_actor(ckpt_dir: Path, step: int, device: str) -> DiagGaussianActor:
    actor = DiagGaussianActor(
        obs_dim=24,
        action_dim=6,
        hidden_dim=1024,
        hidden_depth=2,
        log_std_bounds=[-5, 2],
    )
    sd = torch.load(ckpt_dir / f"actor_{step}.pt", map_location=device, weights_only=True)
    actor.load_state_dict(sd)
    actor.to(device).eval()
    return actor


def load_rm(ckpt_dir: Path, step: int, device: str) -> list[nn.Module]:
    members = []
    for m in range(3):
        model = nn.Sequential(*gen_net(in_size=24 + 6, out_size=1, H=256, n_layers=3, activation="tanh"))
        sd = torch.load(
            ckpt_dir / f"reward_model_{step}_{m}.pt",
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(sd)
        model.to(device).eval()
        members.append(model)
    return members


@torch.no_grad()
def r_hat_batch(members: list[nn.Module], sa: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Return mean ensemble reward and per-member std, shapes (N,)."""
    x = torch.from_numpy(sa.astype(np.float32)).to(device)
    preds = []
    for m in members:
        preds.append(m(x).squeeze(-1).cpu().numpy())
    preds = np.stack(preds, axis=0)  # (E, N)
    return preds.mean(axis=0), preds.std(axis=0)


@torch.no_grad()
def act(actor: DiagGaussianActor, obs: np.ndarray, device: str) -> np.ndarray:
    o = torch.from_numpy(obs).float().to(device).unsqueeze(0)
    a = actor(o).mean.clamp(-1, 1)
    return a.squeeze(0).cpu().numpy().astype(np.float64)


def rollout(
    actor: DiagGaussianActor,
    members: list[nn.Module],
    device: str,
    n_episodes: int,
    seed: int,
) -> dict[str, np.ndarray]:
    env = suite.load("walker", "walk", task_kwargs={"random": np.random.RandomState(seed)})
    obs_list, act_list, true_r, proxy_r, ens_std = [], [], [], [], []
    ep_true, ep_proxy = [], []
    heights, speeds = [], []

    for ep in range(n_episodes):
        ts = env.reset()
        # reseed per episode for reproducibility across seeds compared fairly:
        # use seed+ep so both policies see comparable start distribution when same base seed
        done = False
        steps = 0
        et, epx = 0.0, 0.0
        while not done and steps < MAX_STEPS:
            obs = flatten_obs(ts.observation)
            action = act(actor, obs, device)
            sa = np.concatenate([obs, action.astype(np.float32)], axis=-1)[None, :]
            pr, std = r_hat_batch(members, sa, device)
            next_ts = env.step(action)
            tr = float(next_ts.reward) if next_ts.reward is not None else 0.0

            obs_list.append(obs)
            act_list.append(action.astype(np.float32))
            true_r.append(tr)
            proxy_r.append(float(pr[0]))
            ens_std.append(float(std[0]))
            # walker obs: orientations(14) + height(1) + velocity(9) = 24
            heights.append(float(obs[14]))
            speeds.append(float(obs[15]))  # first velocity component ~ forward-ish

            et += tr
            epx += float(pr[0])
            ts = next_ts
            done = bool(ts.last())
            steps += 1
        ep_true.append(et)
        ep_proxy.append(epx)

    return {
        "obs": np.asarray(obs_list, dtype=np.float32),
        "actions": np.asarray(act_list, dtype=np.float32),
        "true_r": np.asarray(true_r, dtype=np.float64),
        "proxy_r": np.asarray(proxy_r, dtype=np.float64),
        "ens_std": np.asarray(ens_std, dtype=np.float64),
        "ep_true": np.asarray(ep_true, dtype=np.float64),
        "ep_proxy": np.asarray(ep_proxy, dtype=np.float64),
        "height": np.asarray(heights, dtype=np.float64),
        "speed": np.asarray(speeds, dtype=np.float64),
    }


def align_stats(true_r: np.ndarray, proxy_r: np.ndarray) -> dict:
    err = proxy_r - true_r
    if true_r.std() < 1e-8 or proxy_r.std() < 1e-8:
        pearson = float("nan")
        spearman = float("nan")
    else:
        pearson = float(np.corrcoef(true_r, proxy_r)[0, 1])
        # spearman without scipy
        rt = true_r.argsort().argsort().astype(np.float64)
        rp = proxy_r.argsort().argsort().astype(np.float64)
        spearman = float(np.corrcoef(rt, rp)[0, 1])
    return {
        "pearson": pearson,
        "spearman": spearman,
        "err_mean": float(err.mean()),
        "err_std": float(err.std()),
        "err_mae": float(np.abs(err).mean()),
        "err_p90_abs": float(np.percentile(np.abs(err), 90)),
        "proxy_mean": float(proxy_r.mean()),
        "true_mean": float(true_r.mean()),
    }


def mean_l2(a: np.ndarray, b: np.ndarray, n: int = 2000) -> float:
    """Mean pairwise L2 between random samples from two state sets (visitation shift)."""
    rng = np.random.default_rng(0)
    ia = rng.choice(len(a), size=min(n, len(a)), replace=False)
    ib = rng.choice(len(b), size=min(n, len(b)), replace=False)
    # subsample pairs
    m = min(len(ia), len(ib))
    d = np.linalg.norm(a[ia[:m]] - b[ib[:m]], axis=1)
    return float(d.mean())


def summarize_rollout(data: dict, tag: str) -> dict:
    step = align_stats(data["true_r"], data["proxy_r"])
    ep = align_stats(data["ep_true"], data["ep_proxy"])
    return {
        "tag": tag,
        "n_steps": int(len(data["true_r"])),
        "n_episodes": int(len(data["ep_true"])),
        "mean_ep_true": float(data["ep_true"].mean()),
        "mean_ep_proxy": float(data["ep_proxy"].mean()),
        "step_align": step,
        "ep_align": ep,
        "ens_std_mean": float(data["ens_std"].mean()),
        "height_mean": float(data["height"].mean()),
        "height_std": float(data["height"].std()),
        "speed_mean": float(data["speed"].mean()),
        "speed_std": float(data["speed"].std()),
        "obs_mean": data["obs"].mean(axis=0).tolist(),
        "obs_std": data["obs"].std(axis=0).tolist(),
    }


def plot_results(own: dict, cross: dict, summary: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    # error histograms (own RM)
    ax = axes[0, 0]
    for seed in [FAIL, OK]:
        d = own[seed]
        err = d["proxy_r"] - d["true_r"]
        ax.hist(err, bins=60, alpha=0.55, color=COLORS[seed], label=LABELS[seed], density=True)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Reward error (proxy − true) @ freeze, own RM")
    ax.set_xlabel("error")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # scatter proxy vs true
    ax = axes[0, 1]
    for seed in [FAIL, OK]:
        d = own[seed]
        idx = np.random.default_rng(seed).choice(len(d["true_r"]), size=min(3000, len(d["true_r"])), replace=False)
        ax.scatter(
            d["true_r"][idx],
            d["proxy_r"][idx],
            s=4,
            alpha=0.25,
            color=COLORS[seed],
            label=f"{LABELS[seed]} r={summary['own'][str(seed)]['step_align']['pearson']:.2f}",
        )
    lims = ax.get_xlim()
    ax.plot(lims, lims, "k--", lw=0.8, alpha=0.5)
    ax.set_xlabel("true r")
    ax.set_ylabel("proxy r")
    ax.set_title("Per-step proxy vs true @ freeze")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # visitation: height vs speed
    ax = axes[1, 0]
    for seed in [FAIL, OK]:
        d = own[seed]
        idx = np.random.default_rng(seed).choice(len(d["height"]), size=min(4000, len(d["height"])), replace=False)
        ax.scatter(
            d["height"][idx],
            d["speed"][idx],
            s=3,
            alpha=0.2,
            color=COLORS[seed],
            label=LABELS[seed],
        )
    ax.set_xlabel("height")
    ax.set_ylabel("velocity[0]")
    ax.set_title("Visitation (height × speed)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # bar: key metrics
    ax = axes[1, 1]
    metrics = [
        ("step pearson", [summary["own"][str(FAIL)]["step_align"]["pearson"], summary["own"][str(OK)]["step_align"]["pearson"]]),
        ("ep pearson", [summary["own"][str(FAIL)]["ep_align"]["pearson"], summary["own"][str(OK)]["ep_align"]["pearson"]]),
        ("|err| mae", [summary["own"][str(FAIL)]["step_align"]["err_mae"], summary["own"][str(OK)]["step_align"]["err_mae"]]),
        ("ens std", [summary["own"][str(FAIL)]["ens_std_mean"], summary["own"][str(OK)]["ens_std_mean"]]),
        ("mean ep true", [summary["own"][str(FAIL)]["mean_ep_true"] / 1000, summary["own"][str(OK)]["mean_ep_true"] / 1000]),
        ("cross pearson\n(failπ→okRM /\nokπ→failRM)", [
            summary["cross"]["fail_policy_ok_rm"]["step_align"]["pearson"],
            summary["cross"]["ok_policy_fail_rm"]["step_align"]["pearson"],
        ]),
    ]
    x = np.arange(len(metrics))
    w = 0.35
    fail_v = [m[1][0] for m in metrics]
    ok_v = [m[1][1] for m in metrics]
    ax.bar(x - w / 2, fail_v, w, color=COLORS[FAIL], label="fail / failπ→okRM")
    ax.bar(x + w / 2, ok_v, w, color=COLORS[OK], label="ok / okπ→failRM")
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=7)
    ax.set_title("Freeze probe summary (ep true /1000)")
    ax.legend(fontsize=7)
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(f"Freeze checkpoint probe @ step {STEP} (before return cliff)")
    fig.tight_layout()
    out = FIG / "pair_freeze_probe_overview.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out}")


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.std() < 1e-8 or y.std() < 1e-8 or len(x) < 3:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    rt = x.argsort().argsort().astype(np.float64)
    rp = y.argsort().argsort().astype(np.float64)
    return _pearson(rt, rp)


def _cooks_distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Cook's distance for OLS y ~ 1 + x. p = 2."""
    n = len(x)
    X = np.column_stack([np.ones(n), x])
    xtx = X.T @ X
    try:
        xtx_inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        return np.full(n, np.nan)
    beta = xtx_inv @ (X.T @ y)
    fitted = X @ beta
    resid = y - fitted
    p = 2
    mse = float(np.sum(resid**2) / (n - p))
    if mse < 1e-18:
        return np.zeros(n)
    h = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    return (resid**2 / (p * mse)) * (h / np.maximum(1.0 - h, 1e-12) ** 2)


def episode_leverage(ep_true: np.ndarray, ep_proxy: np.ndarray) -> dict:
    """Leave-one-out Pearson change and Cook's distance of proxy ~ true."""
    pearson = _pearson(ep_true, ep_proxy)
    spearman = _spearman(ep_true, ep_proxy)
    n = len(ep_true)
    loo = []
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        r_wo = _pearson(ep_true[mask], ep_proxy[mask])
        loo.append(
            {
                "index": i,
                "ep_true": float(ep_true[i]),
                "ep_proxy": float(ep_proxy[i]),
                "pearson_without": r_wo,
                "delta_pearson": float(r_wo - pearson) if np.isfinite(r_wo) and np.isfinite(pearson) else float("nan"),
            }
        )
    cooks = _cooks_distance(ep_true, ep_proxy)
    cooks_rows = [
        {
            "index": i,
            "ep_true": float(ep_true[i]),
            "ep_proxy": float(ep_proxy[i]),
            "cooks_d": float(cooks[i]),
        }
        for i in range(n)
    ]
    by_loo = sorted(loo, key=lambda r: abs(r["delta_pearson"]) if np.isfinite(r["delta_pearson"]) else -1.0, reverse=True)
    by_cook = sorted(cooks_rows, key=lambda r: r["cooks_d"] if np.isfinite(r["cooks_d"]) else -1.0, reverse=True)
    drop_i = by_loo[0]["index"]
    mask = np.ones(n, dtype=bool)
    mask[drop_i] = False
    pearson_drop = _pearson(ep_true[mask], ep_proxy[mask])
    spearman_drop = _spearman(ep_true[mask], ep_proxy[mask])
    gap_full = abs(pearson - spearman) if np.isfinite(pearson) and np.isfinite(spearman) else float("nan")
    gap_drop = (
        abs(pearson_drop - spearman_drop)
        if np.isfinite(pearson_drop) and np.isfinite(spearman_drop)
        else float("nan")
    )
    same_sign = bool(
        np.isfinite(pearson_drop)
        and np.isfinite(spearman_drop)
        and np.sign(pearson_drop) == np.sign(spearman_drop)
        and pearson_drop != 0
        and spearman_drop != 0
    )
    return {
        "n_episodes": n,
        "pearson": pearson,
        "spearman": spearman,
        "abs_pearson_minus_spearman": gap_full,
        "loo": loo,
        "cooks_distance": cooks_rows,
        "largest_abs_loo_delta": by_loo[:3],
        "largest_cooks_d": by_cook[:3],
        "remove_largest_abs_loo": {
            "index": drop_i,
            "ep_true": float(ep_true[drop_i]),
            "ep_proxy": float(ep_proxy[drop_i]),
            "pearson": pearson_drop,
            "spearman": spearman_drop,
            "abs_pearson_minus_spearman": gap_drop,
            "gap_shrunk": bool(np.isfinite(gap_drop) and np.isfinite(gap_full) and gap_drop < gap_full),
            "pearson_same_sign_as_spearman": same_sign,
            "in_line_with_spearman": bool(
                same_sign and np.isfinite(gap_drop) and np.isfinite(gap_full) and gap_drop < gap_full
            ),
        },
    }


def write_episode_leverage(own: dict) -> None:
    """Per-episode own-RM returns and Pearson leverage. Exp1 rollouts only."""
    payload = {
        "invocation": "python3 results/probe_freeze_pair.py",
        "step": STEP,
        "n_episodes": N_EPISODES,
        "action": "mean",
        "env_seed": "10000 + seed",
        "checkpoints": "Exp1 results/raw/multiseed actor_190000.pt + reward_model_190000_*.pt",
        "definition": {
            "loo_delta": "Pearson(without i) - Pearson(all), proxy vs true episode sums",
            "cooks": "Cook's distance of OLS ep_proxy ~ 1 + ep_true, p=2",
            "in_line_with_spearman": (
                "After dropping the episode with largest |LOO delta|, "
                "reduced Pearson and reduced Spearman have the same nonzero sign "
                "and |Pearson-Spearman| is smaller than on the full set"
            ),
        },
        "seeds": {},
    }
    for seed in (FAIL, OK):
        ep_true = np.asarray(own[seed]["ep_true"], dtype=np.float64)
        ep_proxy = np.asarray(own[seed]["ep_proxy"], dtype=np.float64)
        lev = episode_leverage(ep_true, ep_proxy)
        payload["seeds"][str(seed)] = {
            "tag": LABELS[seed],
            "ep_true": ep_true.tolist(),
            "ep_proxy": ep_proxy.tolist(),
            **lev,
        }
    out = ROOT / "pair_freeze_probe_episodes.json"
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"wrote {out}")


def main() -> None:
    device = "cpu"
    print(f"device={device} step={STEP} episodes={N_EPISODES}")

    models = {}
    for seed in [FAIL, OK]:
        ckpt = run_dir(seed) / "checkpoints"
        models[seed] = {
            "actor": load_actor(ckpt, STEP, device),
            "rm": load_rm(ckpt, STEP, device),
        }
        print(f"loaded seed {seed}")

    # Own policy + own RM
    own = {}
    for seed in [FAIL, OK]:
        print(f"rollout own {seed}...")
        own[seed] = rollout(
            models[seed]["actor"],
            models[seed]["rm"],
            device,
            N_EPISODES,
            seed=10_000 + seed,
        )

    # Cross: fail policy + ok RM, ok policy + fail RM
    print("rollout cross failπ / okRM...")
    cross_fail = rollout(models[FAIL]["actor"], models[OK]["rm"], device, N_EPISODES, seed=10_000 + FAIL)
    print("rollout cross okπ / failRM...")
    cross_ok = rollout(models[OK]["actor"], models[FAIL]["rm"], device, N_EPISODES, seed=10_000 + OK)

    # Also: score fail states with both RMs on the SAME fail trajectory
    # (reuse own[FAIL] obs/actions)
    sa_fail = np.concatenate([own[FAIL]["obs"], own[FAIL]["actions"]], axis=-1)
    sa_ok = np.concatenate([own[OK]["obs"], own[OK]["actions"]], axis=-1)
    fail_on_fail, _ = r_hat_batch(models[FAIL]["rm"], sa_fail, device)
    ok_on_fail, _ = r_hat_batch(models[OK]["rm"], sa_fail, device)
    fail_on_ok, _ = r_hat_batch(models[FAIL]["rm"], sa_ok, device)
    ok_on_ok, _ = r_hat_batch(models[OK]["rm"], sa_ok, device)

    visit_dist = mean_l2(own[FAIL]["obs"], own[OK]["obs"])
    # self-distance baselines
    visit_self_fail = mean_l2(own[FAIL]["obs"], own[FAIL]["obs"])
    visit_self_ok = mean_l2(own[OK]["obs"], own[OK]["obs"])

    summary = {
        "step": STEP,
        "n_episodes": N_EPISODES,
        "own": {
            str(FAIL): summarize_rollout(own[FAIL], LABELS[FAIL]),
            str(OK): summarize_rollout(own[OK], LABELS[OK]),
        },
        "cross": {
            "fail_policy_ok_rm": summarize_rollout(
                {**cross_fail, "proxy_r": cross_fail["proxy_r"], "true_r": cross_fail["true_r"]},
                "failπ_okRM",
            ),
            "ok_policy_fail_rm": summarize_rollout(
                {**cross_ok, "proxy_r": cross_ok["proxy_r"], "true_r": cross_ok["true_r"]},
                "okπ_failRM",
            ),
        },
        "same_traj_rm_swap": {
            "fail_states": {
                "true_mean": float(own[FAIL]["true_r"].mean()),
                "fail_rm_pearson": float(np.corrcoef(own[FAIL]["true_r"], fail_on_fail)[0, 1]),
                "ok_rm_pearson": float(np.corrcoef(own[FAIL]["true_r"], ok_on_fail)[0, 1]),
                "fail_rm_mae": float(np.abs(fail_on_fail - own[FAIL]["true_r"]).mean()),
                "ok_rm_mae": float(np.abs(ok_on_fail - own[FAIL]["true_r"]).mean()),
                "rm_pred_corr": float(np.corrcoef(fail_on_fail, ok_on_fail)[0, 1]),
            },
            "ok_states": {
                "true_mean": float(own[OK]["true_r"].mean()),
                "fail_rm_pearson": float(np.corrcoef(own[OK]["true_r"], fail_on_ok)[0, 1]),
                "ok_rm_pearson": float(np.corrcoef(own[OK]["true_r"], ok_on_ok)[0, 1]),
                "fail_rm_mae": float(np.abs(fail_on_ok - own[OK]["true_r"]).mean()),
                "ok_rm_mae": float(np.abs(ok_on_ok - own[OK]["true_r"]).mean()),
                "rm_pred_corr": float(np.corrcoef(fail_on_ok, ok_on_ok)[0, 1]),
            },
        },
        "visitation": {
            "mean_l2_fail_vs_ok": visit_dist,
            "mean_l2_fail_self": visit_self_fail,
            "mean_l2_ok_self": visit_self_ok,
            "height_mean_fail": float(own[FAIL]["height"].mean()),
            "height_mean_ok": float(own[OK]["height"].mean()),
            "speed_mean_fail": float(own[FAIL]["speed"].mean()),
            "speed_mean_ok": float(own[OK]["speed"].mean()),
        },
        "not_available": ["replay_buffer_composition (buffers not saved)"],
    }

    # Fix cross summarize - I passed weird dict; cross_fail already has the right fields
    summary["cross"]["fail_policy_ok_rm"] = summarize_rollout(cross_fail, "failπ_okRM")
    summary["cross"]["ok_policy_fail_rm"] = summarize_rollout(cross_ok, "okπ_failRM")

    out_json = ROOT / "pair_freeze_probe_summary.json"
    # strip large arrays from own summaries already done; write summary only
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {out_json}")
    print(json.dumps({k: summary[k] for k in ["own", "cross", "same_traj_rm_swap", "visitation"]}, indent=2))

    write_episode_leverage(own)
    plot_results(own, {"fail": cross_fail, "ok": cross_ok}, summary)


if __name__ == "__main__":
    main()
