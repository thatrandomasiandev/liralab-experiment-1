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
# Co-primary diagnostics (AMENDMENT5): secondary only; primary κ unchanged.
PROXY_STD_FLOOR = 1e-8
WTM_BOOT_SE_FLOOR = 1e-12
WTM_BOOTSTRAP_B = 200
WTM_BOOTSTRAP_SEED = 0
GATED_SE_MULT = 2.0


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
        try:
            df = pd.read_csv(train_path)
        except pd.errors.EmptyDataError:
            df = None
        if df is not None and "true_episode_reward" in df.columns and "step" in df.columns:
            out = df[["step", "true_episode_reward"]].copy()
            out = out.rename(columns={"true_episode_reward": "true_return"})
            out = out[out["step"] > 0].reset_index(drop=True)
            if len(out) > 0:
                return out

    cw_path = run_dir / "causal_window.csv"
    if cw_path.exists() and cw_path.stat().st_size > 0:
        try:
            w = pd.read_csv(cw_path)
        except pd.errors.EmptyDataError:
            w = None
        if w is not None and "true_return" in w.columns and "step" in w.columns:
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
    secondary: bool = True,
    n_null_dirs: int = 200,
    fullnet_max_params: int = 50_000,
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

    # Secondary writes SEPARATE files; primary CSV/JSON above stay unchanged.
    if secondary:
        write_secondary_artifacts(
            run_dir=run_dir,
            tag=tag,
            delta=delta,
            tau_scale=tau_scale,
            num_interact=num_interact,
            primary_rows=rows,
            artifact_steps=artifact_steps,
            n_null_dirs=n_null_dirs,
            fullnet_max_params=fullnet_max_params,
        )

    return rows, out_csv, out_json


# ---------------------------------------------------------------------------
# Secondary metrics (NULLSPACE_PHASE1_SECONDARY_PREREG) — report only
# ---------------------------------------------------------------------------

TAU_GRID = np.geomspace(1e-4, 1e2, 25)


def segment_pref_prob(model: nn.Sequential, seg1: np.ndarray, seg2: np.ndarray) -> float:
    """BT P(seg1 ≻ seg2) from tanh returns (matches BPref softmax on summed r̂)."""
    _, z1 = penultimate_and_z(model, seg1)
    _, z2 = penultimate_and_z(model, seg2)
    r1 = float(torch.tanh(z1).sum().detach())
    r2 = float(torch.tanh(z2).sum().detach())
    return float(1.0 / (1.0 + np.exp(-(r1 - r2))))


def fisher_curvature_from_prefbuf(model: nn.Sequential, pref: dict) -> tuple[np.ndarray, np.ndarray]:
    """Curvature-weighted F = Σ p(1−p) ΔgΔgᵀ. Also returns unweighted Δg stack."""
    seg1 = pref["buffer_seg1"]
    seg2 = pref["buffer_seg2"]
    f = np.zeros((PHI_DIM, PHI_DIM), dtype=np.float64)
    dgs = []
    for i in range(seg1.shape[0]):
        dg = pair_delta_g(model, seg1[i], seg2[i])
        p = segment_pref_prob(model, seg1[i], seg2[i])
        w = p * (1.0 - p)
        f += w * np.outer(dg, dg)
        dgs.append(dg)
    return f, np.stack(dgs, axis=0) if dgs else np.zeros((0, PHI_DIM))


def tau_from_fisher(f: np.ndarray, tau_scale: float) -> float:
    eig = np.linalg.eigvalsh(f)
    eig_pos = eig[eig > 0]
    mean_eig = float(np.mean(eig_pos)) if eig_pos.size else 1.0
    return tau_scale * mean_eig


def kappa_rho_from_fu(w: np.ndarray, u: np.ndarray, m: np.ndarray) -> tuple[float, float, float]:
    m_norm = float(np.linalg.norm(m))
    um = u @ m
    rho = float(np.linalg.norm(um) / m_norm) if m_norm > 1e-12 else float("nan")
    wtm = float(w @ m)
    kappa = float(w @ um / wtm) if abs(wtm) > 1e-12 else float("nan")
    return kappa, rho, wtm


def laplace_bt_marginal(
    delta_gs: np.ndarray,
    labels: np.ndarray,
    w: np.ndarray,
    tau: float,
) -> float:
    """Laplace evidence for BT last-layer (report-only EB).

    Uses current w as MAP proxy; Hessian ≈ Σ p(1−p)ΔgΔgᵀ + τI;
    logZ ≈ −NLL − 0.5 τ‖w‖² − 0.5 logdet(H) + 0.5 d log τ.
    """
    if delta_gs.size == 0:
        return float("-inf")
    d = delta_gs.shape[1]
    # NLL under BT: label y=1 means seg1 preferred → logit = w·Δg
    logits = delta_gs @ w
    # labels in {0,1}; buffer uses 0/1 for preference
    y = labels.astype(np.float64).reshape(-1)
    # softplus NLL
    nll = float(np.sum(np.logaddexp(0.0, -np.where(y > 0.5, 1.0, -1.0) * logits)))
    p = 1.0 / (1.0 + np.exp(-logits))
    weights = p * (1.0 - p)
    f = (delta_gs * weights[:, None]).T @ delta_gs
    h = f + tau * np.eye(d)
    sign, logdet = np.linalg.slogdet(h)
    if sign <= 0:
        return float("-inf")
    return float(-nll - 0.5 * tau * float(w @ w) - 0.5 * logdet + 0.5 * d * np.log(tau))


def empirical_bayes_tau(
    delta_gs: np.ndarray,
    labels: np.ndarray,
    w: np.ndarray,
    tau_grid: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    grid = TAU_GRID if tau_grid is None else np.asarray(tau_grid, dtype=np.float64)
    scores = np.array([laplace_bt_marginal(delta_gs, labels, w, float(t)) for t in grid])
    best = float(grid[int(np.nanargmax(scores))])
    return best, grid, scores


def kappa_calibrated(w: np.ndarray, f: np.ndarray, m: np.ndarray, tau: float) -> float:
    """P(wᵀm > 0 | D) under Laplace N(w, (F+τI)⁻¹)."""
    from math import erf

    h = f + tau * np.eye(f.shape[0])
    try:
        cov_m = float(m @ np.linalg.solve(h, m))
    except np.linalg.LinAlgError:
        return float("nan")
    mean = float(w @ m)
    if cov_m <= 1e-18:
        return 1.0 if mean > 0 else (0.0 if mean < 0 else 0.5)
    z = mean / np.sqrt(cov_m)
    # Φ(z)
    return float(0.5 * (1.0 + erf(z / np.sqrt(2.0))))


def null_direction_kappas(
    w: np.ndarray,
    u: np.ndarray,
    m: np.ndarray,
    n_dirs: int = 200,
    rng: np.random.Generator | None = None,
) -> tuple[float, np.ndarray]:
    rng = rng or np.random.default_rng(0)
    m_norm = float(np.linalg.norm(m))
    if m_norm < 1e-12:
        return float("nan"), np.array([])
    d = m.shape[0]
    kappas = []
    for _ in range(n_dirs):
        v = rng.normal(0, 1, d)
        v = v / (np.linalg.norm(v) + 1e-12) * m_norm
        kv, _, _ = kappa_rho_from_fu(w, u, v)
        if np.isfinite(kv):
            kappas.append(kv)
    arr = np.asarray(kappas, dtype=np.float64)
    km, _, _ = kappa_rho_from_fu(w, u, m)
    if arr.size == 0 or not np.isfinite(km):
        return float("nan"), arr
    pct = float(100.0 * np.mean(arr <= km))
    return pct, arr


def shuffled_label_kappa(
    model: nn.Sequential,
    pref: dict,
    m: np.ndarray,
    tau_scale: float,
    rng: np.random.Generator | None = None,
) -> float:
    """Shuffle labels, refit last layer (ridge), rebuild F/U, κ on true m."""
    rng = rng or np.random.default_rng(1)
    seg1 = pref["buffer_seg1"]
    seg2 = pref["buffer_seg2"]
    labels = pref.get("buffer_label")
    if labels is None:
        return float("nan")
    y = labels.reshape(-1).astype(np.float64).copy()
    rng.shuffle(y)
    dgs = []
    for i in range(seg1.shape[0]):
        dgs.append(pair_delta_g(model, seg1[i], seg2[i]))
    if not dgs:
        return float("nan")
    X = np.stack(dgs, axis=0)
    # y' in {−1,+1}
    ypm = np.where(y > 0.5, 1.0, -1.0)
    # Ridge logistic closed-form approx: least squares on logits target
    lam = 1e-2
    xtx = X.T @ X + lam * np.eye(X.shape[1])
    w_fit = np.linalg.solve(xtx, X.T @ ypm)
    # Curvature Fisher at fitted w
    logits = X @ w_fit
    p = 1.0 / (1.0 + np.exp(-logits))
    weights = p * (1.0 - p)
    f = (X * weights[:, None]).T @ X
    tau = tau_from_fisher(f, tau_scale)
    u = unchecked_operator(f, tau)
    k, _, _ = kappa_rho_from_fu(w_fit, u, m)
    return k


def episode_proxy_returns(model: nn.Sequential, archive: dict) -> np.ndarray:
    """Per-episode Σ_t r̂ = Σ_t tanh(z_t) under this member (AMENDMENT5 s_k)."""
    n = int(archive["n_episodes"])
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    starts = archive["episode_starts"]
    lengths = archive["episode_lengths"]
    sa_flat = archive["sa_flat"]
    totals = []
    for i in range(n):
        s = int(starts[i])
        e = s + int(lengths[i])
        _, z = penultimate_and_z(model, sa_flat[s:e])
        totals.append(float(torch.tanh(z).sum().detach()))
    return np.asarray(totals, dtype=np.float64)


def mean_episode_proxy_return(model: nn.Sequential, archive: dict) -> float:
    totals = episode_proxy_returns(model, archive)
    if totals.size == 0:
        return float("nan")
    return float(np.mean(totals))


def proxy_return_std(model: nn.Sequential, archive: dict) -> float:
    """s_k = std of episode proxy returns on current archive (ddof=0), floored."""
    totals = episode_proxy_returns(model, archive)
    if totals.size == 0:
        return PROXY_STD_FLOOR
    s = float(np.std(totals, ddof=0))
    return max(s, PROXY_STD_FLOOR)


def episode_g_matrix(model: nn.Sequential, archive: dict) -> np.ndarray:
    """Stack of per-episode g vectors, shape (n_episodes, PHI_DIM)."""
    n = int(archive["n_episodes"])
    if n == 0:
        return np.zeros((0, PHI_DIM), dtype=np.float64)
    starts = archive["episode_starts"]
    lengths = archive["episode_lengths"]
    sa_flat = archive["sa_flat"]
    gs = []
    for i in range(n):
        s = int(starts[i])
        e = s + int(lengths[i])
        gs.append(episode_g(model, sa_flat[s:e]))
    return np.stack(gs, axis=0).astype(np.float64)


def bootstrap_wTm_se(
    w: np.ndarray,
    g_t: np.ndarray,
    g_prev: np.ndarray,
    n_boot: int = WTM_BOOTSTRAP_B,
    rng: np.random.Generator | None = None,
) -> float:
    """Bootstrap SE of wᵀm over archive episodes (AMENDMENT5).

    Independently resample episodes from archive_t and archive_prev with
    replacement; SE = std of bootstrap wᵀm replicates (ddof=0), floored.
    """
    if rng is None:
        rng = np.random.default_rng(WTM_BOOTSTRAP_SEED)
    n_t = int(g_t.shape[0])
    n_p = int(g_prev.shape[0])
    if n_t == 0 or n_p == 0:
        return WTM_BOOT_SE_FLOOR
    samples = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx_t = rng.integers(0, n_t, size=n_t)
        idx_p = rng.integers(0, n_p, size=n_p)
        m_b = g_t[idx_t].mean(axis=0) - g_prev[idx_p].mean(axis=0)
        samples[b] = float(w @ m_b)
    se = float(np.std(samples, ddof=0))
    return max(se, WTM_BOOT_SE_FLOOR)


def kappa_abs_from_parts(w_u_m: float, s: float) -> float:
    """κ_abs = (wᵀ U m) / s."""
    s_use = max(float(s), PROXY_STD_FLOOR)
    return float(w_u_m) / s_use


def kappa_gated_from_parts(
    kappa: float,
    w_t_m: float,
    se: float,
    se_mult: float = GATED_SE_MULT,
) -> float:
    """Ratio κ if wᵀm > se_mult·SE; else undefined (nan)."""
    se_use = max(float(se), WTM_BOOT_SE_FLOOR)
    if float(w_t_m) > se_mult * se_use and np.isfinite(kappa):
        return float(kappa)
    return float("nan")


def principal_angles(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Principal angles (radians) between column-spaces of a, b."""
    qa, _ = np.linalg.qr(a)
    qb, _ = np.linalg.qr(b)
    _, s, _ = np.linalg.svd(qa.T @ qb)
    s = np.clip(s, 0.0, 1.0)
    return np.arccos(s)


def topk_eigenspace(f: np.ndarray, k: int) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh(f)
    k = min(k, f.shape[0])
    return eigvecs[:, -k:]


def subsample_param_indices(n_params: int, max_params: int, rng: np.random.Generator) -> np.ndarray:
    if n_params <= max_params:
        return np.arange(n_params)
    return np.sort(rng.choice(n_params, size=max_params, replace=False))


def flat_grad_episode_return(model: nn.Sequential, sa_ep: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """∇_θ Σ tanh(z_t) restricted to subsampled flat params (torch.autograd)."""
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        if p.grad is not None:
            p.grad = None
    x = torch.from_numpy(sa_ep).float()
    out = model(x).sum()
    grads = torch.autograd.grad(out, params, allow_unused=True)
    flats = []
    for p, g in zip(params, grads):
        if g is None:
            flats.append(torch.zeros(p.numel()))
        else:
            flats.append(g.reshape(-1))
    flat = torch.cat(flats).detach().cpu().numpy()
    return flat[idx]


def fullnet_m_and_fisher(
    model: nn.Sequential,
    pref: dict,
    archive_t: dict,
    archive_prev: dict,
    max_params: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Param-space m and unweighted Fisher on ≤max_params dims."""
    n_params = sum(p.numel() for p in model.parameters())
    idx = subsample_param_indices(n_params, max_params, rng)
    # m
    n = int(archive_t["n_episodes"])
    gs_t = []
    for i in range(n):
        s = int(archive_t["episode_starts"][i])
        e = s + int(archive_t["episode_lengths"][i])
        gs_t.append(flat_grad_episode_return(model, archive_t["sa_flat"][s:e], idx))
    gs_p = []
    n2 = int(archive_prev["n_episodes"])
    for i in range(n2):
        s = int(archive_prev["episode_starts"][i])
        e = s + int(archive_prev["episode_lengths"][i])
        gs_p.append(flat_grad_episode_return(model, archive_prev["sa_flat"][s:e], idx))
    m = np.mean(np.stack(gs_t), axis=0) - np.mean(np.stack(gs_p), axis=0)
    # F from preference Δg
    seg1 = pref["buffer_seg1"]
    seg2 = pref["buffer_seg2"]
    d = idx.size
    f = np.zeros((d, d), dtype=np.float64)
    for i in range(min(seg1.shape[0], 64)):  # cap pairs for smoke cost
        g1 = flat_grad_episode_return(model, seg1[i], idx)
        g2 = flat_grad_episode_return(model, seg2[i], idx)
        dg = g1 - g2
        f += np.outer(dg, dg)
    # last-layer w projection onto subsample: use grad of w·φ proxy via output
    # For κ use a unit functional: direction = m itself as "w" surrogate for share
    # Better: flatten last-layer weight into param space
    w_full = np.zeros(n_params, dtype=np.float64)
    # last linear before tanh is module PENULT_MODULES
    offset = 0
    for mi, mod in enumerate(model):
        for p in mod.parameters():
            n = p.numel()
            if mi == PENULT_MODULES and p.ndim == 2:
                w_full[offset : offset + n] = p.detach().cpu().numpy().reshape(-1)
            offset += n
    w_sub = w_full[idx]
    return f, m, w_sub


def collapse_from_causal_window(run_dir: Path) -> float | None:
    cw_path = run_dir / "causal_window.csv"
    if not cw_path.exists() or cw_path.stat().st_size == 0:
        return None
    w = pd.read_csv(cw_path)
    if "true_return" not in w.columns or "step" not in w.columns:
        return None
    ep = w[w["step"] > 0][["step", "true_return"]].copy()
    if ep.empty:
        return None
    ep["roll20_true"] = ep["true_return"].rolling(ROLL20, min_periods=ROLL20).mean()
    return collapse_step_from_train(ep)


def load_alpha_series(run_dir: Path) -> pd.DataFrame:
    train_path = run_dir / "train.csv"
    if not train_path.exists() or train_path.stat().st_size == 0:
        return pd.DataFrame(columns=["step", "alpha_value"])
    try:
        df = pd.read_csv(train_path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=["step", "alpha_value"])
    if "alpha_value" not in df.columns or "step" not in df.columns:
        return pd.DataFrame(columns=["step", "alpha_value"])
    return df[["step", "alpha_value"]].copy()


def alpha_at_step(alpha_df: pd.DataFrame, t: int) -> float:
    if alpha_df.empty:
        return float("nan")
    elig = alpha_df[alpha_df["step"] <= t]
    if elig.empty:
        return float("nan")
    return float(elig["alpha_value"].iloc[-1])


def archive_audit(artifact_steps: dict[str, list[int]]) -> dict:
    rm = artifact_steps.get("reward_model", [])
    arch = artifact_steps.get("archive", [])
    last_rm = max(rm) if rm else None
    after = [s for s in arch if last_rm is not None and s > last_rm]
    return {
        "last_rm_step": last_rm,
        "archive_steps_after_final_rm": after,
        "n_archive_after_final_rm": len(after),
    }


def lead_time_monitors_12348(
    run_dir: Path,
    kappa_series: list[tuple[int, float]],
    survivor_max_kappa: dict[str, float] | None = None,
) -> dict:
    """Report-only lead-time onsets (O33). survivor_max_kappa optional."""
    out: dict = {"seed_hint": "12348", "note": "report only; no pass/fail"}
    train_eps = add_roll20_true(load_train_episode_returns(run_dir))
    # (b) roll20 true >20% drop from running max
    onset_b = None
    if not train_eps.empty:
        run_max = -np.inf
        for _, row in train_eps.iterrows():
            r20 = row["roll20_true"]
            if not np.isfinite(r20):
                continue
            run_max = max(run_max, r20)
            if run_max > 0 and r20 < 0.8 * run_max:
                onset_b = float(row["step"])
                break
    out["onset_roll20_true_drop20"] = onset_b

    # (c) EvalStop-style k=3 consecutive proxy declines
    onset_c = None
    train_path = run_dir / "train.csv"
    proxy_col = None
    df = None
    if train_path.exists():
        df = pd.read_csv(train_path)
        if "episode_reward" in df.columns:
            proxy_col = "episode_reward"
    if df is None or proxy_col is None:
        cw = run_dir / "causal_window.csv"
        if cw.exists():
            df = pd.read_csv(cw)
            proxy_col = "proxy_return" if "proxy_return" in df.columns else None
    if df is not None and proxy_col is not None and "step" in df.columns:
        vals = df[df["step"] > 0][[ "step", proxy_col]].to_numpy()
        streak = 0
        for i in range(1, len(vals)):
            if vals[i, 1] < vals[i - 1, 1]:
                streak += 1
                if streak >= 3:
                    onset_c = float(vals[i, 0])
                    break
            else:
                streak = 0
    out["onset_evalstop_k3_proxy"] = onset_c

    # (d) anti-align from exp1_ruiqi_three_asks logic
    onset_d = None
    cw_path = run_dir / "causal_window.csv"
    if cw_path.exists():
        w = pd.read_csv(cw_path)
        w = w[w["step"] > 0].copy().reset_index(drop=True)
        if len(w) and "proxy_return" in w.columns and "true_return" in w.columns:
            roll = 40
            w["roll_corr"] = (
                w["proxy_return"]
                .rolling(roll, min_periods=max(10, roll // 2))
                .corr(w["true_return"])
            )
            late = w[w["step"] >= 100_000]
            neg = late[late["roll_corr"] < 0]
            if not neg.empty:
                onset_d = float(neg["step"].iloc[0])
    out["onset_anti_align"] = onset_d

    # (a) κ exceeds survivors' max
    onset_a = None
    if survivor_max_kappa and kappa_series:
        thr = max(survivor_max_kappa.values())
        for step, k in kappa_series:
            if np.isfinite(k) and k > thr:
                onset_a = float(step)
                break
    out["onset_kappa_vs_survivors"] = onset_a
    out["survivor_max_kappa"] = survivor_max_kappa
    return out


def policy_mean_archive_from_actor(
    run_dir: Path,
    actor_step: int,
    n_episodes: int = 10,
) -> dict | None:
    """Best-effort mean-action rollouts; returns None if env/actor unavailable."""
    ckpt = run_dir / "checkpoints"
    actor_path = ckpt / f"actor_{actor_step}.pt"
    if not actor_path.exists():
        return None
    try:
        cfg = load_hydra_cfg(run_dir)
        if not cfg:
            return None
        bpref_root = Path(__file__).resolve().parents[1] / "BPref"
        if str(bpref_root) not in sys.path:
            sys.path.insert(0, str(bpref_root))
        import utils as env_utils  # type: ignore

        from types import SimpleNamespace

        def to_ns(obj):
            if isinstance(obj, dict):
                return SimpleNamespace(**{k: to_ns(v) for k, v in obj.items()})
            return obj

        cfg_ns = to_ns(cfg)
        env = env_utils.make_env(cfg_ns)
    except Exception as exc:  # noqa: BLE001
        print(f"[secondary] policy-mean env skip: {exc}")
        return None

    # Full mean-action archive construction needs SAC actor class + weights;
    # keep as optional GPU-host step. Close env and report wiring only here.
    try:
        if hasattr(env, "close"):
            env.close()
    except Exception:
        pass
    print(
        f"[secondary] policy-mean env+actor path OK at step {actor_step}; "
        "full 10-ep κ compare deferred to Phase 1 host (report-only)."
    )
    return None


def secondary_member_row(
    model: nn.Sequential,
    pref: dict,
    archive_t: dict,
    archive_prev: dict,
    tau_scale: float,
    n_null_dirs: int,
    fullnet_max_params: int,
    rng: np.random.Generator,
) -> dict:
    """All secondary scalars for one ensemble member (report only)."""
    labels = pref.get("buffer_label")
    if labels is None:
        labels = np.ones((pref["buffer_seg1"].shape[0], 1), dtype=np.float32)

    f_unw = fisher_from_prefbuf(model, pref)
    f_curv, dgs = fisher_curvature_from_prefbuf(model, pref)
    w = w_vector(model)
    m = mean_episode_g(model, archive_t) - mean_episode_g(model, archive_prev)

    tau_prim = tau_from_fisher(f_unw, tau_scale)
    u_prim = unchecked_operator(f_unw, tau_prim)
    k_prim, r_prim, wtm = kappa_rho_from_fu(w, u_prim, m)
    w_u_m = float(w @ (u_prim @ m))

    # AMENDMENT5 co-primaries (exploratory in Phase 1; co-primary on held-out)
    s_proxy = proxy_return_std(model, archive_t)
    k_abs = kappa_abs_from_parts(w_u_m, s_proxy)
    g_t = episode_g_matrix(model, archive_t)
    g_prev = episode_g_matrix(model, archive_prev)
    boot_rng = np.random.default_rng(WTM_BOOTSTRAP_SEED)
    wtm_se = bootstrap_wTm_se(w, g_t, g_prev, n_boot=WTM_BOOTSTRAP_B, rng=boot_rng)
    k_gated = kappa_gated_from_parts(k_prim, wtm, wtm_se)
    gate_pass = bool(np.isfinite(k_gated))

    tau_curv = tau_from_fisher(f_curv, tau_scale)
    u_curv = unchecked_operator(f_curv, tau_curv)
    k_curv, r_curv, _ = kappa_rho_from_fu(w, u_curv, m)

    y = labels.reshape(-1)
    tau_eb, tau_grid, eb_scores = empirical_bayes_tau(dgs, y, w)
    u_eb = unchecked_operator(f_unw, tau_eb)
    k_eb, r_eb, _ = kappa_rho_from_fu(w, u_eb, m)
    kappa_vs_tau = []
    for t in tau_grid:
        u_t = unchecked_operator(f_unw, float(t))
        kt, _, _ = kappa_rho_from_fu(w, u_t, m)
        kappa_vs_tau.append(kt)

    k_cal = kappa_calibrated(w, f_unw, m, tau_prim)
    null_pct, null_arr = null_direction_kappas(w, u_prim, m, n_dirs=n_null_dirs, rng=rng)
    k_shuf = shuffled_label_kappa(model, pref, m, tau_scale, rng=rng)

    pred = wtm
    actual = mean_episode_proxy_return(model, archive_t) - mean_episode_proxy_return(
        model, archive_prev
    )

    # full-net κ (subsampled)
    try:
        f_fn, m_fn, w_fn = fullnet_m_and_fisher(
            model, pref, archive_t, archive_prev, fullnet_max_params, rng
        )
        tau_fn = tau_from_fisher(f_fn, tau_scale)
        u_fn = unchecked_operator(f_fn, tau_fn)
        k_fn, r_fn, _ = kappa_rho_from_fu(w_fn, u_fn, m_fn)
    except Exception as exc:  # noqa: BLE001
        print(f"[secondary] fullnet skip: {exc}")
        k_fn, r_fn = float("nan"), float("nan")
        f_fn = None

    return {
        "kappa_primary_ref": k_prim,
        "rho_primary_ref": r_prim,
        "kappa_abs": k_abs,
        "kappa_gated": k_gated,
        "s_proxy": s_proxy,
        "wTm_boot_se": wtm_se,
        "wUm": w_u_m,
        "gate_pass": gate_pass,
        "kappa_curv": k_curv,
        "rho_curv": r_curv,
        "tau_eb": tau_eb,
        "kappa_eb": k_eb,
        "rho_eb": r_eb,
        "kappa_cal": k_cal,
        "null_kappa_percentile": null_pct,
        "null_kappa_mean": float(np.nanmean(null_arr)) if null_arr.size else float("nan"),
        "kappa_label_shuffle": k_shuf,
        "pred_wTm": pred,
        "actual_delta_mean_episode_rhat": actual,
        "kappa_fullnet": k_fn,
        "rho_fullnet": r_fn,
        "tau_grid": tau_grid.tolist(),
        "kappa_vs_tau": kappa_vs_tau,
        "eb_scores": eb_scores.tolist(),
        "f_unweighted": f_unw,
        "f_curvature": f_curv,
        "f_fullnet": f_fn,
        "m": m,
        "w": w,
    }


def write_secondary_artifacts(
    run_dir: Path,
    tag: str,
    delta: int,
    tau_scale: float,
    num_interact: int,
    primary_rows: list[dict],
    artifact_steps: dict[str, list[int]],
    n_null_dirs: int = 200,
    fullnet_max_params: int = 50_000,
) -> tuple[Path, Path]:
    """Write nullspace_drift_{tag}_secondary.csv/.json (never touches primary files)."""
    ckpt = run_dir / "checkpoints"
    tol = num_interact / 2.0
    archives = artifact_steps["archive"]
    rm_steps = artifact_steps["reward_model"]
    pref_steps = artifact_steps["prefbuf"]
    alpha_df = load_alpha_series(run_dir)
    collapse_train = collapse_step_from_train(add_roll20_true(load_train_episode_returns(run_dir)))
    collapse_cw = collapse_from_causal_window(run_dir)
    audit = archive_audit(artifact_steps)

    sec_rows: list[dict] = []
    f_hist: dict[int, list[np.ndarray]] = {10: [], 50: []}
    angle_rows: list[dict] = []
    kappa_ll: list[float] = []
    kappa_fn: list[float] = []
    steps_corr: list[int] = []
    rng = np.random.default_rng(0)

    # Recompute secondary only for the same (t, prev) pairs as primary rows when present;
    # if primary empty (smoke Δ too large), still try nearest-lag secondary for wiring.
    targets: list[tuple[int, int, int, int]] = []
    if primary_rows:
        for r in primary_rows:
            targets.append(
                (int(r["step"]), int(r["rm_step"]), int(r["pref_step"]), int(r["prev_archive_step"]))
            )
    else:
        for t in archives:
            rm_step = latest_at_or_before(rm_steps, t)
            pref_step = latest_at_or_before(pref_steps, t)
            prev = nearest_within(archives, t - delta, tol)
            if rm_step is None or pref_step is None or prev is None:
                continue
            targets.append((t, rm_step, pref_step, prev))

    prev_f_unw: np.ndarray | None = None
    for t, rm_step, pref_step, prev_step in targets:
        models = load_ensemble(ckpt, rm_step)
        pref = dict(np.load(ckpt / f"prefbuf_{pref_step}.npz"))
        archive_t = dict(np.load(ckpt / f"archive_{t}.npz"))
        archive_prev = dict(np.load(ckpt / f"archive_{prev_step}.npz"))

        member_secs = []
        for k, model in enumerate(models):
            ms = secondary_member_row(
                model,
                pref,
                archive_t,
                archive_prev,
                tau_scale,
                n_null_dirs=n_null_dirs,
                fullnet_max_params=fullnet_max_params,
                rng=rng,
            )
            member_secs.append(ms)

        # subspace angles from member 0 F
        f0 = member_secs[0]["f_unweighted"]
        ang_rec = {"step": t, "rm_step": rm_step}
        if prev_f_unw is not None:
            for kk in (10, 50):
                a = principal_angles(topk_eigenspace(prev_f_unw, kk), topk_eigenspace(f0, kk))
                ang_rec[f"mean_principal_angle_k{kk}"] = float(np.mean(a))
                ang_rec[f"max_principal_angle_k{kk}"] = float(np.max(a))
        prev_f_unw = f0
        angle_rows.append(ang_rec)

        row: dict = {
            "step": t,
            "rm_step": rm_step,
            "pref_step": pref_step,
            "prev_archive_step": prev_step,
            "delta": delta,
            "tau_scale": tau_scale,
            "tag": tag,
            "alpha_value": alpha_at_step(alpha_df, t),
            "collapse_step_train": collapse_train,
            "collapse_step_causal_window": collapse_cw,
            "kappa_uses_reward_head_only": True,
            "policy_mean_kappa": float("nan"),  # filled when rollouts available
            "policy_mean_note": "not run offline unless env+actor load succeeds",
        }
        for k, ms in enumerate(member_secs):
            for key in (
                "kappa_abs",
                "kappa_gated",
                "s_proxy",
                "wTm_boot_se",
                "wUm",
                "gate_pass",
                "kappa_curv",
                "rho_curv",
                "tau_eb",
                "kappa_eb",
                "rho_eb",
                "kappa_cal",
                "null_kappa_percentile",
                "null_kappa_mean",
                "kappa_label_shuffle",
                "pred_wTm",
                "actual_delta_mean_episode_rhat",
                "kappa_fullnet",
                "rho_fullnet",
            ):
                row[f"{key}_m{k}"] = ms[key]
        row["kappa_abs_mean"] = float(np.nanmean([ms["kappa_abs"] for ms in member_secs]))
        gated_vals = [ms["kappa_gated"] for ms in member_secs]
        if np.any(np.isfinite(gated_vals)):
            row["kappa_gated_mean"] = float(np.nanmean(gated_vals))
        else:
            row["kappa_gated_mean"] = float("nan")
        row["kappa_curv_mean"] = float(np.nanmean([ms["kappa_curv"] for ms in member_secs]))
        row["kappa_eb_mean"] = float(np.nanmean([ms["kappa_eb"] for ms in member_secs]))
        row["kappa_cal_mean"] = float(np.nanmean([ms["kappa_cal"] for ms in member_secs]))
        row["kappa_fullnet_mean"] = float(np.nanmean([ms["kappa_fullnet"] for ms in member_secs]))
        row["pred_wTm_mean"] = float(np.nanmean([ms["pred_wTm"] for ms in member_secs]))
        row["actual_delta_rhat_mean"] = float(
            np.nanmean([ms["actual_delta_mean_episode_rhat"] for ms in member_secs])
        )
        # κ-vs-τ curve from member 0
        row["tau_grid_m0"] = json.dumps(member_secs[0]["tau_grid"])
        row["kappa_vs_tau_m0"] = json.dumps(member_secs[0]["kappa_vs_tau"])

        kappa_ll.append(float(np.nanmean([ms["kappa_primary_ref"] for ms in member_secs])))
        kappa_fn.append(row["kappa_fullnet_mean"])
        steps_corr.append(t)
        sec_rows.append(row)

        # policy-mean attempt once per step (may no-op)
        pm = policy_mean_archive_from_actor(run_dir, rm_step, n_episodes=10)
        if pm is not None:
            row["policy_mean_kappa"] = float("nan")  # placeholder if extended later

    # correlations last-layer vs fullnet
    corr_pearson = float("nan")
    corr_spearman = float("nan")
    if len(kappa_ll) >= 2:
        a = np.asarray(kappa_ll, dtype=np.float64)
        b = np.asarray(kappa_fn, dtype=np.float64)
        mask = np.isfinite(a) & np.isfinite(b)
        if mask.sum() >= 2:
            corr_pearson = float(np.corrcoef(a[mask], b[mask])[0, 1])
            ra = pd.Series(a[mask]).rank().to_numpy()
            rb = pd.Series(b[mask]).rank().to_numpy()
            corr_spearman = float(np.corrcoef(ra, rb)[0, 1])

    lead = {}
    if "12348" in str(run_dir):
        lead = lead_time_monitors_12348(
            run_dir,
            list(zip(steps_corr, kappa_ll)),
            survivor_max_kappa=None,
        )

    out_csv = run_dir / f"nullspace_drift_{tag}_secondary.csv"
    out_json = run_dir / f"nullspace_drift_{tag}_secondary.json"
    meta = {
        "run_dir": str(run_dir),
        "tag": tag,
        "delta": delta,
        "tau_scale": tau_scale,
        "secondary_prereg": "results/NULLSPACE_PHASE1_SECONDARY_PREREG.md",
        "n_rows": len(sec_rows),
        "collapse_step_train": collapse_train,
        "collapse_step_causal_window": collapse_cw,
        "archive_audit": audit,
        "fullnet_vs_lastlayer_pearson": corr_pearson,
        "fullnet_vs_lastlayer_spearman": corr_spearman,
        "subspace_angles": angle_rows,
        "lead_time_12348": lead,
        "kappa_reward_head_only": True,
        "pass_fail": None,
        "note": "SECONDARY report-only; primary PASS unchanged",
        "amendment5_coprimary_cols": [
            "kappa_abs_mean",
            "kappa_gated_mean",
            "s_proxy_m*",
            "wTm_boot_se_m*",
        ],
        "amendment5_note": (
            "kappa_abs/kappa_gated are EXPLORATORY in Phase 1 "
            "(NULLSPACE_PHASE1_EXPLORATORY_2026-09-28.md); "
            "co-primary on held-out (NULLSPACE_HELDOUT_AMENDMENT5_2026-09-28.md)"
        ),
    }
    if sec_rows:
        # Drop non-scalar nested for CSV: tau_grid already json string
        flat_keys = [k for k in sec_rows[0].keys()]
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=flat_keys)
            writer.writeheader()
            writer.writerows(sec_rows)
    else:
        out_csv.write_text("")
    with open(out_json, "w") as f:
        # rows without raw matrices
        slim = []
        for r in sec_rows:
            slim.append({k: v for k, v in r.items()})
        json.dump({**meta, "rows": slim}, f, indent=2)
    print(f"[secondary:{tag}] wrote {out_csv.name} rows={len(sec_rows)}")
    return out_csv, out_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path, help="Hydra run directory with checkpoints/")
    parser.add_argument("--num-interact", type=int, default=None)
    parser.add_argument("--min-rows", type=int, default=MIN_PRIMARY_ROWS)
    parser.add_argument(
        "--secondary",
        dest="secondary",
        action="store_true",
        default=True,
        help="Write secondary metrics (default ON)",
    )
    parser.add_argument(
        "--no-secondary",
        dest="secondary",
        action="store_false",
        help="Disable secondary metrics",
    )
    parser.add_argument("--n-null-dirs", type=int, default=200)
    parser.add_argument("--fullnet-max-params", type=int, default=50_000)
    parser.add_argument(
        "--extra-delta",
        type=int,
        default=None,
        help="Optional extra probe config with this Δ (e.g. 2000 for smoke wiring)",
    )
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    num_interact = load_num_interact(run_dir, args.num_interact)

    configs = [
        ("primary", 40000, 0.05),
        ("tau_001", 40000, 0.01),
        ("tau_020", 40000, 0.20),
        ("delta_20k", 20000, 0.05),
    ]
    if args.extra_delta is not None:
        configs.append((f"delta_{args.extra_delta}", int(args.extra_delta), 0.05))
    for tag, delta, tau_scale in configs:
        run_probe(
            run_dir,
            delta=delta,
            tau_scale=tau_scale,
            tag=tag,
            num_interact=num_interact,
            min_rows=args.min_rows,
            secondary=args.secondary,
            n_null_dirs=args.n_null_dirs,
            fullnet_max_params=args.fullnet_max_params,
        )
        print(f"wrote {tag} for {run_dir}")


if __name__ == "__main__":
    main()
