#!/usr/bin/env python3
"""Calibrate B-Pref Stoc (teacher_beta > 0) label accuracy vs Mistake ε=0.2 on Walker.

Data source
-----------
Fresh short rollouts of Exp1 multiseed actors (ε=0.2 development seeds 20011 / 20012),
loaded from checkpoints under results/raw/multiseed/... — NOT Phase 1 / base-rate /
held-out runs. Also an untrained uniform-action stage for the early-policy end.

Segment pairs are drawn the way PEBBLE's RewardModel.get_queries does
(size_segment=50; random episode pair + random start offsets within equal-length
trajs). Teacher labels follow reward_model.get_label (Stoc BT softmax / Mistake flips).

Ground-truth label = argmax of true segment-sum rewards (same as rational_labels).

Outputs
-------
results/calib/stoc_beta_calibration.json
results/calib/stoc_beta_calibration.csv
results/calib/figures/stoc_acc_vs_beta.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
BPRef = REPO / "BPref"
sys.path.insert(0, str(BPRef))

from agent.actor import DiagGaussianActor  # noqa: E402

SIZE_SEGMENT = 50
EP_LEN = 1000
MAX_SIZE = 100  # PEBBLE reward_model max_size (recent episodes kept)

MULTISEED_ROOT = (
    REPO
    / "results/raw/multiseed/H1024_L2_lr0.0005"
    / "teacher_b-1_g1_m0.2_s0_e0/label_smooth_0.0/schedule_0"
)

# Stages spanning the labeling window (feedback ~10k–190k under Exp1 schedule).
DEFAULT_STAGES = [
    ("untrained", None, None),  # uniform actions
    ("early_30k", 20011, 30000),
    ("mid_90k", 20011, 90000),
    ("late_190k", 20011, 190000),
]

DEFAULT_BETAS = [
    0.05,
    0.1,
    0.25,
    0.5,
    0.75,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    5.0,
    8.0,
    16.0,
]


def _run_dir(seed: int) -> Path:
    matches = sorted(MULTISEED_ROOT.glob(f"PEBBLE_causal_multiseed_m0.2_*_seed{seed}"))
    if not matches:
        raise FileNotFoundError(f"No multiseed run dir for seed {seed} under {MULTISEED_ROOT}")
    return matches[0]


def make_env(seed: int):
    import os

    os.environ.setdefault("MUJOCO_GL", "disable")
    import dmc2gym

    env = dmc2gym.make(
        domain_name="walker",
        task_name="walk",
        seed=seed,
        visualize_reward=False,
        from_pixels=False,
        episode_length=EP_LEN,
    )
    env.seed(seed)
    return env


def load_actor(ckpt: Path, obs_dim: int, action_dim: int, device: torch.device):
    actor = DiagGaussianActor(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dim=1024,
        hidden_depth=2,
        log_std_bounds=[-5, 2],
    ).to(device)
    sd = torch.load(str(ckpt), map_location=device)
    actor.load_state_dict(sd)
    actor.eval()
    return actor


def rollout_episodes(env, actor, n_eps: int, seed: int, device: torch.device):
    """Return lists of (T, ds+da) and (T, 1) arrays — PEBBLE inputs/targets shape."""
    rng = np.random.RandomState(seed)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    inputs, targets = [], []
    for ep in range(n_eps):
        o = env.reset()
        sa_list, r_list = [], []
        done = False
        while not done:
            if actor is None:
                a = rng.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)
            else:
                with torch.no_grad():
                    ot = torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0)
                    a = actor(ot).sample().cpu().numpy()[0]
            o2, r, done, _ = env.step(a)
            sa_list.append(np.concatenate([np.asarray(o, dtype=np.float32), a.astype(np.float32)]))
            r_list.append([float(r)])
            o = o2
        inputs.append(np.stack(sa_list, axis=0))
        targets.append(np.asarray(r_list, dtype=np.float32))
        assert inputs[-1].shape[0] == EP_LEN, (inputs[-1].shape, obs_dim, act_dim)
    return inputs, targets


def get_queries(inputs, targets, mb_size: int, size_segment: int, rng: np.random.RandomState):
    """Mirror RewardModel.get_queries (equal-length traj assumption)."""
    len_traj = len(inputs[0])
    max_len = len(inputs)
    if len(inputs[-1]) < len_traj:
        max_len = max_len - 1
    train_inputs = np.array(inputs[:max_len])
    train_targets = np.array(targets[:max_len])

    batch_index_2 = rng.choice(max_len, size=mb_size, replace=True)
    batch_index_1 = rng.choice(max_len, size=mb_size, replace=True)
    sa_t_2 = train_inputs[batch_index_2]
    r_t_2 = train_targets[batch_index_2]
    sa_t_1 = train_inputs[batch_index_1]
    r_t_1 = train_targets[batch_index_1]

    sa_t_1 = sa_t_1.reshape(-1, sa_t_1.shape[-1])
    r_t_1 = r_t_1.reshape(-1, r_t_1.shape[-1])
    sa_t_2 = sa_t_2.reshape(-1, sa_t_2.shape[-1])
    r_t_2 = r_t_2.reshape(-1, r_t_2.shape[-1])

    time_index = np.array(
        [list(range(i * len_traj, i * len_traj + size_segment)) for i in range(mb_size)]
    )
    off2 = rng.choice(len_traj - size_segment, size=mb_size, replace=True).reshape(-1, 1)
    off1 = rng.choice(len_traj - size_segment, size=mb_size, replace=True).reshape(-1, 1)
    time_index_2 = time_index + off2
    time_index_1 = time_index + off1

    sa_t_1 = np.take(sa_t_1, time_index_1, axis=0)
    r_t_1 = np.take(r_t_1, time_index_1, axis=0)
    sa_t_2 = np.take(sa_t_2, time_index_2, axis=0)
    r_t_2 = np.take(r_t_2, time_index_2, axis=0)
    return sa_t_1, sa_t_2, r_t_1, r_t_2


def teacher_labels(r_t_1, r_t_2, teacher_beta: float, eps_mistake: float, rng: np.random.RandomState):
    """Mirror get_label with gamma=1, thres_skip=0, thres_equal=0."""
    sum_r_t_1 = np.sum(r_t_1, axis=1)
    sum_r_t_2 = np.sum(r_t_2, axis=1)
    rational = (1 * (sum_r_t_1 < sum_r_t_2)).reshape(-1, 1)
    if teacher_beta > 0:
        r_hat = torch.cat(
            [torch.Tensor(sum_r_t_1), torch.Tensor(sum_r_t_2)], axis=-1
        )
        r_hat = r_hat * teacher_beta
        ent = F.softmax(r_hat, dim=-1)[:, 1]
        # bernoulli with numpy RNG for reproducibility (torch.bernoulli uses torch RNG)
        labels = (rng.rand(len(ent)) < ent.detach().numpy()).astype(np.int64).reshape(-1, 1)
        p_pref2 = ent.detach().numpy()
    else:
        labels = rational.copy()
        p_pref2 = rational.reshape(-1).astype(np.float64)
    if eps_mistake > 0:
        noise = rng.rand(labels.shape[0]) <= eps_mistake
        labels = labels.copy()
        labels[noise] = 1 - labels[noise]
    return labels, rational, p_pref2, sum_r_t_1.reshape(-1), sum_r_t_2.reshape(-1)


def accuracy_vs_gt(labels, rational):
    labels = labels.reshape(-1)
    rational = rational.reshape(-1)
    # Drop exact ties in GT (sum equal → rational uses < so rare floats)
    return float(np.mean(labels == rational))


def expected_stoc_accuracy(p_pref2, rational):
    """E[accuracy | margins] under BT without resampling labels."""
    gt = rational.reshape(-1)
    p = np.asarray(p_pref2).reshape(-1)
    # P(correct) = p if gt==1 else 1-p
    return float(np.mean(np.where(gt == 1, p, 1.0 - p)))


def calibrate_stage(
    stage_name: str,
    inputs,
    targets,
    betas,
    n_pairs: int,
    pair_seed: int,
    label_seed: int,
    eps_mistake: float,
):
    rng_pairs = np.random.RandomState(pair_seed)
    sa1, sa2, r1, r2 = get_queries(inputs, targets, n_pairs, SIZE_SEGMENT, rng_pairs)
    # Fixed pair set for all teachers within a stage
    sum1 = np.sum(r1, axis=1).reshape(-1)
    sum2 = np.sum(r2, axis=1).reshape(-1)
    margins = np.abs(sum1 - sum2)
    ep_returns = [float(np.sum(t)) for t in targets]

    rows = []
    # Mistake baseline
    rng_m = np.random.RandomState(label_seed)
    lab_m, rat, _, _, _ = teacher_labels(r1, r2, teacher_beta=-1, eps_mistake=eps_mistake, rng=rng_m)
    mist_acc = accuracy_vs_gt(lab_m, rat)
    mist_row = {
        "stage": stage_name,
        "teacher": "mistake",
        "teacher_beta": -1.0,
        "eps_mistake": eps_mistake,
        "n_pairs": n_pairs,
        "acc_mc": mist_acc,
        "acc_expected": mist_acc,  # Bernoulli flip expectation = 1-eps on non-ties
        "mean_abs_margin": float(np.mean(margins)),
        "median_abs_margin": float(np.median(margins)),
        "mean_ep_return": float(np.mean(ep_returns)),
    }
    rows.append(mist_row)

    for beta in betas:
        rng_b = np.random.RandomState(label_seed + 17)
        lab, rat, p2, _, _ = teacher_labels(r1, r2, teacher_beta=float(beta), eps_mistake=0.0, rng=rng_b)
        acc_mc = accuracy_vs_gt(lab, rat)
        acc_exp = expected_stoc_accuracy(p2, rat)
        rows.append(
            {
                "stage": stage_name,
                "teacher": "stoc",
                "teacher_beta": float(beta),
                "eps_mistake": 0.0,
                "n_pairs": n_pairs,
                "acc_mc": acc_mc,
                "acc_expected": acc_exp,
                "mean_abs_margin": float(np.mean(margins)),
                "median_abs_margin": float(np.median(margins)),
                "mean_ep_return": float(np.mean(ep_returns)),
            }
        )
    return rows, mist_acc


def choose_beta(rows, stage: str, target: float, tol: float, metric: str = "acc_expected"):
    """Largest β with |acc - target| ≤ tol at `stage`; else nearest to target."""
    stoc = [r for r in rows if r["teacher"] == "stoc" and r["stage"] == stage]
    in_band = [r for r in stoc if abs(r[metric] - target) <= tol]
    if in_band:
        chosen = max(in_band, key=lambda r: r["teacher_beta"])
        rule = f"largest β with |{metric}-{target}|≤{tol} at {stage}"
    else:
        chosen = min(stoc, key=lambda r: abs(r[metric] - target))
        rule = f"nearest β to {target} on {metric} at {stage} (no grid point within tol={tol})"
    return chosen, rule


def plot_curves(rows, out_path: Path, mist_by_stage: dict, beta_match: float, beta_high: float):
    stages = []
    for r in rows:
        if r["stage"] not in stages:
            stages.append(r["stage"])
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for stage in stages:
        xs = [r["teacher_beta"] for r in rows if r["teacher"] == "stoc" and r["stage"] == stage]
        ys = [r["acc_expected"] for r in rows if r["teacher"] == "stoc" and r["stage"] == stage]
        ax.plot(xs, ys, marker="o", label=stage)
        ax.axhline(mist_by_stage[stage], linestyle=":", alpha=0.5)
    ax.axhline(0.80, color="gray", linestyle="--", linewidth=1, label="target 0.80")
    ax.axhline(0.90, color="gray", linestyle="-.", linewidth=1, label="target 0.90")
    ax.axvline(beta_match, color="C3", linestyle="--", linewidth=1, label=f"β_match={beta_match:g}")
    ax.axvline(beta_high, color="C4", linestyle="--", linewidth=1, label=f"β_high={beta_high:g}")
    ax.set_xscale("log")
    ax.set_xlabel("teacher_beta (Stoc)")
    ax.set_ylabel("label accuracy vs GT (expected)")
    ax.set_title("Walker Stoc accuracy vs β (PEBBLE segments, size=50)")
    ax.set_ylim(0.45, 1.02)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-eps", type=int, default=40, help="episodes per stage (≤ PEBBLE max_size=100)")
    p.add_argument("--n-pairs", type=int, default=4000, help="segment pairs per stage")
    p.add_argument("--eps-mistake", type=float, default=0.2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=20260928)
    p.add_argument("--match-stage", default="mid_90k", help="stage used for conservative β pick")
    p.add_argument("--tol", type=float, default=0.02)
    p.add_argument("--out-dir", type=Path, default=REPO / "results/calib")
    args = p.parse_args()

    device = torch.device(args.device)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    betas = DEFAULT_BETAS
    all_rows = []
    mist_by_stage = {}
    stage_meta = []

    for i, (stage_name, seed, step) in enumerate(DEFAULT_STAGES):
        env_seed = args.seed + 1000 * i
        env = make_env(env_seed)
        obs_dim = env.observation_space.shape[0]
        act_dim = env.action_space.shape[0]
        if seed is None:
            actor = None
            ckpt = None
            mean_note = "uniform random actions in [-1,1]"
        else:
            ckpt = _run_dir(seed) / "checkpoints" / f"actor_{step}.pt"
            if not ckpt.exists():
                raise FileNotFoundError(ckpt)
            actor = load_actor(ckpt, obs_dim, act_dim, device)
            mean_note = f"Exp1 multiseed actor seed={seed} step={step}"
        print(f"[stage {stage_name}] rolling out {args.n_eps} eps — {mean_note}")
        inputs, targets = rollout_episodes(
            env, actor, n_eps=args.n_eps, seed=args.seed + 10 * i, device=device
        )
        # Keep at most max_size (already ≤)
        inputs = inputs[-MAX_SIZE:]
        targets = targets[-MAX_SIZE:]
        rows, mist_acc = calibrate_stage(
            stage_name,
            inputs,
            targets,
            betas,
            n_pairs=args.n_pairs,
            pair_seed=args.seed + 100 * i,
            label_seed=args.seed + 200 * i,
            eps_mistake=args.eps_mistake,
        )
        all_rows.extend(rows)
        mist_by_stage[stage_name] = mist_acc
        stage_meta.append(
            {
                "stage": stage_name,
                "policy": mean_note,
                "ckpt": str(ckpt) if ckpt else None,
                "n_eps": args.n_eps,
                "mean_ep_return": float(np.mean([np.sum(t) for t in targets])),
                "mistake_acc_mc": mist_acc,
            }
        )
        print(
            f"  mean_ep_return={stage_meta[-1]['mean_ep_return']:.1f}  "
            f"Mistake ε={args.eps_mistake} acc={mist_acc:.4f}"
        )

    match_stage = args.match_stage
    if match_stage not in mist_by_stage:
        raise SystemExit(f"match-stage {match_stage} not in {list(mist_by_stage)}")

    mist_target = mist_by_stage[match_stage]
    # Prefer matching the empirical Mistake accuracy at that stage (~0.80 by design).
    target_match = mist_target
    beta_match_row, rule_match = choose_beta(
        all_rows, match_stage, target=target_match, tol=args.tol, metric="acc_expected"
    )
    beta_high_row, rule_high = choose_beta(
        all_rows, match_stage, target=0.90, tol=args.tol, metric="acc_expected"
    )
    beta_match = float(beta_match_row["teacher_beta"])
    beta_high = float(beta_high_row["teacher_beta"])

    # Honesty table: Stoc acc at chosen β across stages
    def acc_at(beta, stage):
        for r in all_rows:
            if r["teacher"] == "stoc" and r["stage"] == stage and r["teacher_beta"] == beta:
                return r["acc_expected"], r["acc_mc"]
        return None, None

    cross = {}
    for stage in mist_by_stage:
        e_m, m_m = acc_at(beta_match, stage)
        e_h, m_h = acc_at(beta_high, stage)
        cross[stage] = {
            "mistake_acc_mc": mist_by_stage[stage],
            "stoc_beta_match_acc_expected": e_m,
            "stoc_beta_match_acc_mc": m_m,
            "stoc_beta_high_acc_expected": e_h,
            "stoc_beta_high_acc_mc": m_h,
        }

    conservative_rule = (
        f"Match on stage '{match_stage}' (mid labeling window). "
        f"{rule_match}. "
        "Among grid β with expected accuracy within tol of Mistake's empirical accuracy "
        f"({target_match:.4f}), take the LARGEST β (hardest / most discriminating Stoc still "
        "matched). This is conservative for H1 (rate(Stoc)>rate(Mistake)): a harder Stoc makes "
        "extra collapses harder to obtain. "
        f"β_high: {rule_high}."
    )

    summary = {
        "protocol": {
            "env": "walker_walk",
            "size_segment": SIZE_SEGMENT,
            "n_eps_per_stage": args.n_eps,
            "n_pairs_per_stage": args.n_pairs,
            "query_scheme": "PEBBLE RewardModel.get_queries (uniform episode + time offsets)",
            "teacher_code": "BPref/reward_model.py get_label (Stoc: beta>0 BT; Mistake: beta=-1 + eps)",
            "data_source": (
                "Fresh rollouts of Exp1 multiseed actors (seeds 20011 checkpoints) + untrained "
                "uniform policy. Not Phase 1 / base-rate / held-out outputs."
            ),
            "seed": args.seed,
            "eps_mistake_ref": args.eps_mistake,
            "match_stage": match_stage,
            "tol": args.tol,
            "metric": "acc_expected (BT probability; MC labels also logged)",
        },
        "stages": stage_meta,
        "beta_match": beta_match,
        "beta_high": beta_high,
        "beta_match_acc_expected_at_match_stage": beta_match_row["acc_expected"],
        "beta_high_acc_expected_at_match_stage": beta_high_row["acc_expected"],
        "mistake_acc_at_match_stage": mist_target,
        "conservative_rule": conservative_rule,
        "cross_stage_at_chosen_betas": cross,
        "rows": all_rows,
    }

    json_path = out_dir / "stoc_beta_calibration.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    csv_path = out_dir / "stoc_beta_calibration.csv"
    import csv

    fieldnames = [
        "stage",
        "teacher",
        "teacher_beta",
        "eps_mistake",
        "n_pairs",
        "acc_mc",
        "acc_expected",
        "mean_abs_margin",
        "median_abs_margin",
        "mean_ep_return",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r[k] for k in fieldnames})

    fig_path = out_dir / "figures" / "stoc_acc_vs_beta.png"
    plot_curves(all_rows, fig_path, mist_by_stage, beta_match, beta_high)

    print("\n=== CALIBRATION RESULT ===")
    print(f"Mistake ε={args.eps_mistake} acc @ {match_stage}: {mist_target:.4f}")
    print(
        f"β_match = {beta_match:g}  (acc_expected={beta_match_row['acc_expected']:.4f}, "
        f"acc_mc={beta_match_row['acc_mc']:.4f})"
    )
    print(
        f"β_high  = {beta_high:g}  (acc_expected={beta_high_row['acc_expected']:.4f}, "
        f"acc_mc={beta_high_row['acc_mc']:.4f})"
    )
    print("Rule:", conservative_rule)
    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {fig_path}")


if __name__ == "__main__":
    main()
