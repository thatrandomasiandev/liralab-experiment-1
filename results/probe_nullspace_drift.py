#!/usr/bin/env python3
"""Offline null-space drift diagnostic (Fork A, NULLSPACE_DRIFT_PLAN §4).

For each episode archive checkpoint, loads the latest RM + preference buffer at
or before that step, builds Fisher F from train pairs, and reports ρ, κ, and
ensemble spread of directional proxy gain.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

PHI_DIM = 256
PENULT_MODULES = 6  # three Linear+LeakyReLU blocks in gen_net (n_layers=3)


def build_rm_member(state_dict: dict) -> nn.Sequential:
    layers = []
    in_size = state_dict["0.weight"].shape[1]
    for block in range(3):
        idx = block * 2
        out_size = state_dict[f"{idx}.weight"].shape[0]
        layers.append(nn.Linear(in_size, out_size))
        layers.append(nn.LeakyReLU())
        in_size = out_size
    layers.append(nn.Linear(in_size, 1))
    layers.append(nn.Tanh())
    model = nn.Sequential(*layers)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_ensemble(ckpt_dir: Path, step: int, n_members: int = 3) -> list[nn.Sequential]:
    members = []
    for k in range(n_members):
        path = ckpt_dir / f"reward_model_{step}_{k}.pt"
        members.append(build_rm_member(torch.load(path, map_location="cpu", weights_only=True)))
    return members


def penultimate_and_z(model: nn.Sequential, sa: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.from_numpy(sa).float()
    h = x
    for i in range(PENULT_MODULES):
        h = model[i](h)
    phi = h
    z = model[PENULT_MODULES](phi).squeeze(-1)
    return phi, z


def segment_g(model: nn.Sequential, segment: np.ndarray) -> np.ndarray:
    """g(σ) = Σ_t tanh'(z_t) φ(s_t, a_t) for one segment (T, d_sa)."""
    phi, z = penultimate_and_z(model, segment)
    tanh_deriv = 1.0 - torch.tanh(z).pow(2)
    g = (tanh_deriv.unsqueeze(-1) * phi).sum(dim=0)
    return g.detach().cpu().numpy()


def episode_g(model: nn.Sequential, sa_ep: np.ndarray) -> np.ndarray:
    return segment_g(model, sa_ep)


def pair_delta_g(model: nn.Sequential, seg1: np.ndarray, seg2: np.ndarray) -> np.ndarray:
    return segment_g(model, seg1) - segment_g(model, seg2)


def fisher_from_prefbuf(model: nn.Sequential, pref: dict) -> np.ndarray:
    seg1 = pref["buffer_seg1"]
    seg2 = pref["buffer_seg2"]
    f = np.zeros((PHI_DIM, PHI_DIM), dtype=np.float64)
    for i in range(seg1.shape[0]):
        dg = pair_delta_g(model, seg1[i], seg2[i])
        f += np.outer(dg, dg)
    return f


def unchecked_operator(f: np.ndarray, tau: float) -> np.ndarray:
    """Soft uncheckedness: τ (F + τI)⁻¹ (plan §3.4)."""
    d = f.shape[0]
    return tau * np.linalg.inv(f + tau * np.eye(d, dtype=np.float64))


def w_vector(model: nn.Sequential) -> np.ndarray:
    w = model[PENULT_MODULES].weight.detach().cpu().numpy().reshape(-1)
    return w


def mean_episode_g(model: nn.Sequential, archive: dict) -> np.ndarray:
    n = int(archive["n_episodes"])
    if n == 0:
        return np.zeros(PHI_DIM, dtype=np.float64)
    starts = archive["episode_starts"]
    lengths = archive["episode_lengths"]
    sa_flat = archive["sa_flat"]
    gs = []
    for i in range(n):
        s = int(starts[i])
        e = s + int(lengths[i])
        gs.append(episode_g(model, sa_flat[s:e]))
    return np.mean(np.stack(gs, axis=0), axis=0)


def episode_true_returns(archive: dict) -> np.ndarray:
    n = int(archive["n_episodes"])
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    starts = archive["episode_starts"]
    lengths = archive["episode_lengths"]
    r_flat = archive["r_flat"]
    out = []
    for i in range(n):
        s = int(starts[i])
        e = s + int(lengths[i])
        out.append(float(r_flat[s:e].sum()))
    return np.asarray(out, dtype=np.float64)


def parse_step(path: Path, prefix: str) -> int:
    m = re.match(rf"{prefix}_(\d+)(?:_\d+)?\.(?:npz|pt)", path.name)
    if not m:
        raise ValueError(f"unexpected filename {path}")
    return int(m.group(1))


def latest_at_or_before(steps: list[int], t: int) -> int | None:
    eligible = [s for s in steps if s <= t]
    return max(eligible) if eligible else None


def metrics_at_step(
    models: list[nn.Sequential],
    pref: dict,
    archive_t: dict,
    archive_prev: dict | None,
    tau_scale: float,
) -> dict:
    ref = models[0]
    f = fisher_from_prefbuf(ref, pref)
    eig = np.linalg.eigvalsh(f)
    eig_pos = eig[eig > 0]
    mean_eig = float(np.mean(eig_pos)) if eig_pos.size else 1.0
    tau = tau_scale * mean_eig
    u = unchecked_operator(f, tau)

    m = mean_episode_g(ref, archive_t)
    if archive_prev is not None:
        m = m - mean_episode_g(ref, archive_prev)

    m_norm = float(np.linalg.norm(m))
    um = u @ m
    rho = float(np.linalg.norm(um) / m_norm) if m_norm > 1e-12 else float("nan")

    row: dict = {
        "tau": tau,
        "mean_eig_f": mean_eig,
        "m_norm": m_norm,
    }

    wtm = []
    kappas = []
    for k, model in enumerate(models):
        w = w_vector(model)
        denom = float(w @ m)
        kappa = float(w @ um / denom) if abs(denom) > 1e-12 else float("nan")
        kappas.append(kappa)
        wtm.append(denom)
        row[f"rho_m{k}"] = float(np.linalg.norm(um) / m_norm) if m_norm > 1e-12 else float("nan")
        row[f"kappa_m{k}"] = kappa
        row[f"wTm_m{k}"] = denom

    row["kappa_mean"] = float(np.nanmean(kappas))
    row["rho_mean"] = rho
    row["ens_spread_wTm"] = float(np.std(wtm)) if wtm else float("nan")
    return row


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    if len(x) < window:
        return np.full_like(x, np.nan, dtype=np.float64)
    out = np.convolve(x, np.ones(window) / window, mode="valid")
    pad = np.full(window - 1, np.nan, dtype=np.float64)
    return np.concatenate([pad, out])


def run_probe(
    run_dir: Path,
    delta: int,
    tau_scale: float,
    tag: str,
) -> tuple[list[dict], Path, Path]:
    ckpt = run_dir / "checkpoints"
    archives = sorted(ckpt.glob("archive_*.npz"), key=lambda p: parse_step(p, "archive"))
    rm_steps = sorted(
        {parse_step(p, "reward_model") for p in ckpt.glob("reward_model_*.pt")}
    )
    pref_steps = sorted({parse_step(p, "prefbuf") for p in ckpt.glob("prefbuf_*.npz")})

    rows: list[dict] = []
    for arch_path in archives:
        t = parse_step(arch_path, "archive")
        rm_step = latest_at_or_before(rm_steps, t)
        if rm_step is None:
            continue
        pref_step = latest_at_or_before(pref_steps, t)
        if pref_step is None:
            continue

        models = load_ensemble(ckpt, rm_step)
        pref = dict(np.load(ckpt / f"prefbuf_{pref_step}.npz"))
        archive_t = dict(np.load(arch_path))

        t_prev = t - delta
        prev_path = ckpt / f"archive_{t_prev}.npz"
        archive_prev = dict(np.load(prev_path)) if prev_path.exists() else None

        mrow = metrics_at_step(models, pref, archive_t, archive_prev, tau_scale)
        true_ret = episode_true_returns(archive_t)
        true_mean = float(np.mean(true_ret)) if true_ret.size else float("nan")

        prev_true = float("nan")
        if archive_prev is not None:
            prev_tr = episode_true_returns(archive_prev)
            prev_true = float(np.mean(prev_tr)) if prev_tr.size else float("nan")

        rows.append(
            {
                "step": t,
                "rm_step": rm_step,
                "pref_step": pref_step,
                "delta": delta,
                "tau_scale": tau_scale,
                "tag": tag,
                "true_return_mean": true_mean,
                "true_return_change": true_mean - prev_true,
                **mrow,
            }
        )

    out_csv = run_dir / f"nullspace_drift_{tag}.csv"
    out_json = run_dir / f"nullspace_drift_{tag}.json"
    if rows:
        import csv

        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        with open(out_json, "w") as f:
            json.dump({"run_dir": str(run_dir), "rows": rows}, f, indent=2)

        steps = np.array([r["step"] for r in rows])
        kappa = np.array([r["kappa_mean"] for r in rows], dtype=np.float64)
        rho = np.array([r["rho_mean"] for r in rows], dtype=np.float64)
        tr = np.array([r["true_return_mean"] for r in rows], dtype=np.float64)
        roll_tr = rolling_mean(tr, 20)

        fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        axes[0].plot(steps, kappa, label="κ mean")
        axes[0].set_ylabel("κ")
        axes[0].legend()
        axes[1].plot(steps, rho, label="ρ mean", color="tab:orange")
        axes[1].set_ylabel("ρ")
        axes[1].legend()
        axes[2].plot(steps, roll_tr, label="roll-20 true return", color="tab:green")
        axes[2].set_xlabel("env step")
        axes[2].set_ylabel("true return")
        axes[2].legend()
        fig.suptitle(f"Null-space drift ({tag})")
        fig.tight_layout()
        fig_path = run_dir / f"nullspace_drift_{tag}.png"
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
    return rows, out_csv, out_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path, help="Hydra run directory with checkpoints/")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()

    configs = [
        ("primary", 40000, 0.05),
        ("tau_001", 40000, 0.01),
        ("tau_020", 40000, 0.20),
        ("delta_20k", 20000, 0.05),
    ]
    for tag, delta, tau_scale in configs:
        run_probe(run_dir, delta=delta, tau_scale=tau_scale, tag=tag)
        print(f"wrote {tag} for {run_dir}")


if __name__ == "__main__":
    main()
