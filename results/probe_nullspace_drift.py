#!/usr/bin/env python3
"""Offline null-space drift diagnostic (Fork A, NULLSPACE_DRIFT_PLAN §4).

Per ensemble member k, builds F_k / U_k / m_k in that member's feature space,
then reports κ_k = (w_kᵀ U_k m_k) / (w_kᵀ m_k) and ρ_k = ‖U_k m_k‖ / ‖m_k‖.

Collapse uses train.csv roll-20 over training episodes (Exp1 definition), not
archive means. Lagged archives use nearest step to t−Δ within ±num_interact/2.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

PHI_DIM = 256
PENULT_MODULES = 6  # three Linear+LeakyReLU blocks in gen_net (n_layers=3)
COLLAPSE_THR = 100.0
COLLAPSE_AFTER = 150_000
ROLL20 = 20
MIN_PRIMARY_ROWS = 5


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
    return model[PENULT_MODULES].weight.detach().cpu().numpy().reshape(-1)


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


def nearest_within(steps: list[int], target: int, tol: float) -> int | None:
    """Nearest step to target with |step − target| ≤ tol. Ties → smaller |diff|, then lower step."""
    if not steps:
        return None
    eligible = [s for s in steps if abs(s - target) <= tol]
    if not eligible:
        return None
    return min(eligible, key=lambda s: (abs(s - target), s))


def load_hydra_cfg(run_dir: Path) -> dict:
    cfg_path = run_dir / ".hydra" / "config.yaml"
    if not cfg_path.exists():
        return {}
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def load_num_interact(run_dir: Path, override: int | None = None) -> int:
    if override is not None:
        return int(override)
    cfg = load_hydra_cfg(run_dir)
    if "num_interact" in cfg:
        return int(cfg["num_interact"])
    # Infer from archive spacing if config missing.
    ckpt = run_dir / "checkpoints"
    arch_steps = sorted(parse_step(p, "archive") for p in ckpt.glob("archive_*.npz"))
    if len(arch_steps) >= 2:
        gaps = np.diff(arch_steps)
        return int(np.median(gaps))
    raise ValueError(
        f"cannot determine num_interact for {run_dir}; pass --num-interact"
    )


def is_full_run(run_dir: Path, max_arch: int, delta: int, num_interact: int) -> bool:
    """Full run ≈ paper-scale training, not a local smoke.

    Prefer Hydra num_train_steps ≥ 100k. Fallback: enough archives that
    ≥5 lagged pairs are geometrically possible.
    """
    cfg = load_hydra_cfg(run_dir)
    if "num_train_steps" in cfg:
        return int(cfg["num_train_steps"]) >= 100_000
    return max_arch >= delta + 5 * num_interact


def member_metrics(
    model: nn.Sequential,
    pref: dict,
    archive_t: dict,
    archive_prev: dict | None,
    tau_scale: float,
) -> dict:
    """Per-member F, τ, U, m, κ, ρ in that member's own feature space."""
    f = fisher_from_prefbuf(model, pref)
    eig = np.linalg.eigvalsh(f)
    eig_pos = eig[eig > 0]
    mean_eig = float(np.mean(eig_pos)) if eig_pos.size else 1.0
    tau = tau_scale * mean_eig
    u = unchecked_operator(f, tau)

    m = mean_episode_g(model, archive_t)
    if archive_prev is not None:
        m = m - mean_episode_g(model, archive_prev)

    m_norm = float(np.linalg.norm(m))
    um = u @ m
    rho = float(np.linalg.norm(um) / m_norm) if m_norm > 1e-12 else float("nan")

    w = w_vector(model)
    wtm = float(w @ m)
    kappa = float(w @ um / wtm) if abs(wtm) > 1e-12 else float("nan")

    return {
        "tau": tau,
        "mean_eig_f": mean_eig,
        "m_norm": m_norm,
        "rho": rho,
        "kappa": kappa,
        "wTm": wtm,
    }


def metrics_at_step(
    models: list[nn.Sequential],
    pref: dict,
    archive_t: dict,
    archive_prev: dict | None,
    tau_scale: float,
) -> dict:
    """Per-member κ/ρ in each member's feature space; means and ens_spread."""
    row: dict = {}
    kappas: list[float] = []
    rhos: list[float] = []
    wtms: list[float] = []

    for k, model in enumerate(models):
        mk = member_metrics(model, pref, archive_t, archive_prev, tau_scale)
        kappas.append(mk["kappa"])
        rhos.append(mk["rho"])
        wtms.append(mk["wTm"])
        row[f"rho_m{k}"] = mk["rho"]
        row[f"kappa_m{k}"] = mk["kappa"]
        row[f"wTm_m{k}"] = mk["wTm"]
        row[f"tau_m{k}"] = mk["tau"]
        row[f"mean_eig_f_m{k}"] = mk["mean_eig_f"]
        row[f"m_norm_m{k}"] = mk["m_norm"]
        if k == 0:
            # Keep member-0 scalars under the historical column names too.
            row["tau"] = mk["tau"]
            row["mean_eig_f"] = mk["mean_eig_f"]
            row["m_norm"] = mk["m_norm"]

    row["kappa_mean"] = float(np.nanmean(kappas))
    row["rho_mean"] = float(np.nanmean(rhos))
    row["ens_spread_wTm"] = float(np.std(wtms)) if wtms else float("nan")
    return row


def load_train_episode_returns(run_dir: Path) -> pd.DataFrame:
    """Training-episode true returns for roll-20 collapse (Exp1 definition).

    Prefer train.csv column true_episode_reward (BPref logger). If empty/missing,
    fall back to causal_window.csv column true_return (same stream when
    enable_causal_metrics=true; used by results/exp1_ruiqi_three_asks.py).
    """
    train_path = run_dir / "train.csv"
    if train_path.exists() and train_path.stat().st_size > 0:
        df = pd.read_csv(train_path)
        if "true_episode_reward" in df.columns and "step" in df.columns:
            out = df[["step", "true_episode_reward"]].copy()
            out = out.rename(columns={"true_episode_reward": "true_return"})
            out = out[out["step"] > 0].reset_index(drop=True)
            if len(out) > 0:
                return out

    cw_path = run_dir / "causal_window.csv"
    if cw_path.exists() and cw_path.stat().st_size > 0:
        w = pd.read_csv(cw_path)
        if "true_return" in w.columns and "step" in w.columns:
            out = w[["step", "true_return"]].copy()
            out = out[out["step"] > 0].reset_index(drop=True)
            if len(out) > 0:
                return out

    return pd.DataFrame(columns=["step", "true_return"])


def add_roll20_true(episodes: pd.DataFrame) -> pd.DataFrame:
    """Rolling mean over the last 20 training episodes (not archives)."""
    ep = episodes.copy()
    if ep.empty:
        ep["roll20_true"] = pd.Series(dtype=np.float64)
        return ep
    ep["roll20_true"] = ep["true_return"].rolling(ROLL20, min_periods=ROLL20).mean()
    return ep


def collapse_step_from_train(episodes: pd.DataFrame) -> float | None:
    """First step ≥150k where roll20 training-episode true return < 100."""
    if episodes.empty or "roll20_true" not in episodes.columns:
        return None
    late = episodes[episodes["step"] >= COLLAPSE_AFTER]
    hit = late[late["roll20_true"] < COLLAPSE_THR]
    if hit.empty:
        return None
    return float(hit["step"].iloc[0])


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    if len(x) < window:
        return np.full_like(x, np.nan, dtype=np.float64)
    out = np.convolve(x, np.ones(window) / window, mode="valid")
    pad = np.full(window - 1, np.nan, dtype=np.float64)
    return np.concatenate([pad, out])


def list_artifact_steps(ckpt: Path) -> dict[str, list[int]]:
    archives = sorted(parse_step(p, "archive") for p in ckpt.glob("archive_*.npz"))
    pref_steps = sorted({parse_step(p, "prefbuf") for p in ckpt.glob("prefbuf_*.npz")})
    rm_steps = sorted({parse_step(p, "reward_model") for p in ckpt.glob("reward_model_*.pt")})
    return {"archive": archives, "prefbuf": pref_steps, "reward_model": rm_steps}


def run_probe(
    run_dir: Path,
    delta: int,
    tau_scale: float,
    tag: str,
    num_interact: int,
    min_rows: int = MIN_PRIMARY_ROWS,
) -> tuple[list[dict], Path, Path]:
    ckpt = run_dir / "checkpoints"
    artifact_steps = list_artifact_steps(ckpt)
    archives = artifact_steps["archive"]
    rm_steps = artifact_steps["reward_model"]
    pref_steps = artifact_steps["prefbuf"]

    print(f"[{tag}] archive steps: {archives}")
    print(f"[{tag}] prefbuf steps: {pref_steps}")
    print(f"[{tag}] reward_model steps: {rm_steps}")
    print(f"[{tag}] num_interact={num_interact}, delta={delta}, tol=±{num_interact / 2}")

    train_eps = add_roll20_true(load_train_episode_returns(run_dir))
    collapse = collapse_step_from_train(train_eps)
    print(f"[{tag}] train episodes loaded: {len(train_eps)}; collapse_step={collapse}")

    tol = num_interact / 2.0
    rows: list[dict] = []
    skipped_no_rm = 0
    skipped_no_pref = 0
    skipped_no_prev = 0

    for t in archives:
        rm_step = latest_at_or_before(rm_steps, t)
        if rm_step is None:
            skipped_no_rm += 1
            continue
        pref_step = latest_at_or_before(pref_steps, t)
        if pref_step is None:
            skipped_no_pref += 1
            continue

        target_prev = t - delta
        prev_step = nearest_within(archives, target_prev, tol)
        if prev_step is None:
            skipped_no_prev += 1
            continue

        models = load_ensemble(ckpt, rm_step)
        pref = dict(np.load(ckpt / f"prefbuf_{pref_step}.npz"))
        archive_t = dict(np.load(ckpt / f"archive_{t}.npz"))
        archive_prev = dict(np.load(ckpt / f"archive_{prev_step}.npz"))

        mrow = metrics_at_step(models, pref, archive_t, archive_prev, tau_scale)
        true_ret = episode_true_returns(archive_t)
        true_mean = float(np.mean(true_ret)) if true_ret.size else float("nan")
        prev_tr = episode_true_returns(archive_prev)
        prev_true = float(np.mean(prev_tr)) if prev_tr.size else float("nan")

        # train.csv roll20 at this archive step (nearest episode ≤ t)
        roll20_at_t = float("nan")
        if not train_eps.empty:
            eligible = train_eps[train_eps["step"] <= t]
            if not eligible.empty:
                roll20_at_t = float(eligible["roll20_true"].iloc[-1])

        actual_lag = t - prev_step
        rows.append(
            {
                "step": t,
                "rm_step": rm_step,
                "pref_step": pref_step,
                "prev_archive_step": prev_step,
                "target_prev_step": target_prev,
                "actual_lag": actual_lag,
                "delta": delta,
                "num_interact": num_interact,
                "tau_scale": tau_scale,
                "tag": tag,
                "true_return_mean_archive": true_mean,
                "true_return_change_archive": true_mean - prev_true,
                "roll20_true_train": roll20_at_t,
                "collapse_step_train": collapse,
                **mrow,
            }
        )

    print(
        f"[{tag}] rows={len(rows)} "
        f"(skipped no_rm={skipped_no_rm} no_pref={skipped_no_pref} no_prev={skipped_no_prev})"
    )

    max_arch = max(archives) if archives else 0
    full = is_full_run(run_dir, max_arch, delta, num_interact)
    if full and len(rows) < min_rows:
        raise RuntimeError(
            f"[{tag}] full run produced only {len(rows)} probe rows "
            f"(need ≥{min_rows}). archive={archives} prefbuf={pref_steps} "
            f"rm={rm_steps}. Refusing silent under-coverage."
        )
    if not full and len(rows) < min_rows:
        print(
            f"[{tag}] WARNING: short/smoke run with {len(rows)} rows "
            f"(full-run min {min_rows} not enforced; max_arch={max_arch})"
        )

    out_csv = run_dir / f"nullspace_drift_{tag}.csv"
    out_json = run_dir / f"nullspace_drift_{tag}.json"
    meta = {
        "run_dir": str(run_dir),
        "artifact_steps": artifact_steps,
        "num_interact": num_interact,
        "delta": delta,
        "tau_scale": tau_scale,
        "tag": tag,
        "n_rows": len(rows),
        "collapse_step_train": collapse,
        "n_train_episodes": int(len(train_eps)),
        "is_full_run": full,
    }

    if rows:
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        with open(out_json, "w") as f:
            json.dump({**meta, "rows": rows}, f, indent=2)

        steps = np.array([r["step"] for r in rows])
        kappa = np.array([r["kappa_mean"] for r in rows], dtype=np.float64)
        rho = np.array([r["rho_mean"] for r in rows], dtype=np.float64)

        fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        axes[0].plot(steps, kappa, label="κ mean")
        axes[0].set_ylabel("κ")
        axes[0].legend()
        axes[1].plot(steps, rho, label="ρ mean", color="tab:orange")
        axes[1].set_ylabel("ρ")
        axes[1].legend()

        # Plot roll20 from train.csv (Exp1), not archive means.
        if not train_eps.empty:
            axes[2].plot(
                train_eps["step"].to_numpy(),
                train_eps["roll20_true"].to_numpy(),
                label="roll-20 true (train.csv)",
                color="tab:green",
            )
            axes[2].axhline(COLLAPSE_THR, color="gray", ls="--", lw=0.8)
            if collapse is not None:
                axes[2].axvline(collapse, color="red", ls=":", lw=1.0, label=f"collapse@{int(collapse)}")
        axes[2].set_xlabel("env step")
        axes[2].set_ylabel("true return")
        axes[2].legend()
        fig.suptitle(f"Null-space drift ({tag})")
        fig.tight_layout()
        fig_path = run_dir / f"nullspace_drift_{tag}.png"
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)
    else:
        with open(out_json, "w") as f:
            json.dump({**meta, "rows": []}, f, indent=2)
        # Still write an empty CSV header for tooling.
        with open(out_csv, "w", newline="") as f:
            f.write("")

    return rows, out_csv, out_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path, help="Hydra run directory with checkpoints/")
    parser.add_argument("--num-interact", type=int, default=None)
    parser.add_argument("--min-rows", type=int, default=MIN_PRIMARY_ROWS)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    num_interact = load_num_interact(run_dir, args.num_interact)

    configs = [
        ("primary", 40000, 0.05),
        ("tau_001", 40000, 0.01),
        ("tau_020", 40000, 0.20),
        ("delta_20k", 20000, 0.05),
    ]
    for tag, delta, tau_scale in configs:
        run_probe(
            run_dir,
            delta=delta,
            tau_scale=tau_scale,
            tag=tag,
            num_interact=num_interact,
            min_rows=args.min_rows,
        )
        print(f"wrote {tag} for {run_dir}")


if __name__ == "__main__":
    main()
