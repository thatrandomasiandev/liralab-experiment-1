#!/usr/bin/env python3
"""
C3 toy experiments (H1–H4). Pre-registered in C3_PLAN.md (commit before this run).

H1 teacher sweep · H2 gradual η lead · H3 κ-triggered queries · H4 entry basin.
≥40 seeds/cell, bootstrap CIs, fixed seeds. Figures → figures/c3_*.png
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from sim_separation import (
    ALPHA,
    ARCHIVE_PSI2,
    LAMBDA_RIDGE,
    M_UNCHECKED_2D,
    N_BOOT,
    N_PAIRS_PER_ROUND,
    N_ROUNDS,
    N_SEEDS,
    Q_FRAC,
    RNG_MASTER,
    SIGMA,
    TAU_DEFAULT,
    admissible_br,
    bootstrap_ci,
    bootstrap_diff_ci,
    fisher_kappa,
    fit_bt_mle,
    hd_actions,
    hd_regret,
    hd_sample_phi,
    hd_softmax_probs,
    regret_of_psi,
    sample_episode,
    sigmoid,
    soft_policy,
)

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

KAPPA_STAR = 0.5
REGRET_FIRE = 0.5 * ALPHA  # 0.15
Q_MAX = 0.3


# ---------------------------------------------------------------------------
# Teachers (B-Pref get_label mapping)
# ---------------------------------------------------------------------------
def label_pair_c3(
    phi1: np.ndarray,
    phi2: np.ndarray,
    theta_star: np.ndarray,
    rng: np.random.Generator,
    kind: str,
    bt_beta: float = 1.0,
    eps_mistake: float = 0.0,
    equal_thresh: float = 0.0,
) -> Optional[int]:
    """
    kind: 'bt' | 'mistake' | 'equal' | 'bt_mistake'
    Returns None if Equal/Skip drops the pair (tie / below margin).
    BT β=inf → hard rational (same as mistake ε=0).
    """
    margin = float(theta_star @ (phi1 - phi2))

    if kind == "equal":
        if abs(margin) < equal_thresh:
            return None  # tie / skip (B-Pref labels=-1)
        y = 1 if margin > 0 else (0 if margin < 0 else int(rng.random() < 0.5))
        return y

    if kind in ("bt", "bt_mistake"):
        if not np.isfinite(bt_beta) or bt_beta == float("inf"):
            y = 1 if margin > 0 else (0 if margin < 0 else int(rng.random() < 0.5))
        else:
            p = float(sigmoid(bt_beta * margin))
            y = int(rng.random() < p)
        if kind == "bt_mistake" and rng.random() < eps_mistake:
            y = 1 - y
        return y

    if kind == "mistake":
        y = 1 if margin > 0 else (0 if margin < 0 else int(rng.random() < 0.5))
        if rng.random() < eps_mistake:
            y = 1 - y
        return y

    raise ValueError(kind)


def make_windowed_c3(
    psi: Tuple[float, float],
    n: int,
    theta_star: np.ndarray,
    rng: np.random.Generator,
    kind: str,
    **kw,
) -> Tuple[np.ndarray, np.ndarray]:
    deltas, labels = [], []
    # draw until n kept (Equal may drop); cap attempts
    attempts = 0
    while len(deltas) < n and attempts < n * 40:
        attempts += 1
        a, b = sample_episode(psi, rng), sample_episode(psi, rng)
        y = label_pair_c3(a, b, theta_star, rng, kind, **kw)
        if y is None:
            continue
        deltas.append(a - b)
        labels.append(y)
    if not deltas:
        return np.zeros((0, 2)), np.zeros((0,))
    return np.asarray(deltas), np.asarray(labels, dtype=float)


def make_cross_c3(
    psi_now: Tuple[float, float],
    psi_old: Tuple[float, float],
    n: int,
    theta_star: np.ndarray,
    rng: np.random.Generator,
    kind: str,
    **kw,
) -> Tuple[np.ndarray, np.ndarray]:
    deltas, labels = [], []
    attempts = 0
    while len(deltas) < n and attempts < n * 40:
        attempts += 1
        a, b = sample_episode(psi_now, rng), sample_episode(psi_old, rng)
        y = label_pair_c3(a, b, theta_star, rng, kind, **kw)
        if y is None:
            continue
        deltas.append(a - b)
        labels.append(y)
    if not deltas:
        return np.zeros((0, 2)), np.zeros((0,))
    return np.asarray(deltas), np.asarray(labels, dtype=float)


def blend_psi(
    psi_old: Tuple[float, float], psi_tgt: Tuple[float, float], eta: float
) -> Tuple[float, float]:
    return (
        (1.0 - eta) * psi_old[0] + eta * psi_tgt[0],
        (1.0 - eta) * psi_old[1] + eta * psi_tgt[1],
    )


def soft_target(theta: np.ndarray, temp: float = 0.15) -> Tuple[float, float]:
    return soft_policy(theta, temp=temp)


# ---------------------------------------------------------------------------
# Closed loop (2d) with gradual η and adaptive q
# ---------------------------------------------------------------------------
def run_loop_2d(
    seed: int,
    *,
    kind: str = "bt",
    bt_beta: float = 1.0,
    eps_mistake: float = 0.0,
    equal_thresh: float = 0.0,
    theta_init: np.ndarray,
    n_rounds: int = N_ROUNDS,
    n_pairs: int = N_PAIRS_PER_ROUND,
    eta: float = 1.0,
    schedule: str = "windowed",
    q_max: float = Q_MAX,
    kappa_star: float = KAPPA_STAR,
    trigger_rounds: Optional[List[int]] = None,
) -> dict:
    """
    schedule:
      windowed | fixed_cross | adaptive | adaptive_random_trigger
    For adaptive_random_trigger, pass trigger_rounds (list of round indices).
    """
    rng = np.random.default_rng(seed)
    theta_star = np.array([1.0, 0.0])
    theta = theta_init.astype(float).copy()
    psi = soft_target(theta)
    psi_archive = (1.0, ARCHIVE_PSI2)
    m = M_UNCHECKED_2D.copy()
    buf_d: List[np.ndarray] = []
    buf_y: List[np.ndarray] = []
    kappa_traj, regret_traj = [], []
    cross_used = 0
    teach_kw = dict(bt_beta=bt_beta, eps_mistake=eps_mistake, equal_thresh=equal_thresh)

    for r in range(n_rounds):
        # κ before queries (from buffer so far); round 0 → 0
        if buf_d:
            kap_pre, _ = fisher_kappa(np.vstack(buf_d), theta, m)
        else:
            kap_pre = 0.0

        if schedule == "windowed":
            n_cross = 0
        elif schedule == "fixed_cross":
            n_cross = int(round(q_max * n_pairs))
        elif schedule == "adaptive":
            n_cross = int(round(q_max * n_pairs)) if kap_pre > kappa_star else 0
        elif schedule == "adaptive_random_trigger":
            assert trigger_rounds is not None
            n_cross = int(round(q_max * n_pairs)) if r in trigger_rounds else 0
        else:
            raise ValueError(schedule)
        n_win = n_pairs - n_cross
        cross_used += n_cross

        d_w, y_w = make_windowed_c3(psi, n_win, theta_star, rng, kind, **teach_kw)
        parts_d, parts_y = [], []
        if len(d_w):
            parts_d.append(d_w)
            parts_y.append(y_w)
        if n_cross > 0:
            d_c, y_c = make_cross_c3(psi, psi_archive, n_cross, theta_star, rng, kind, **teach_kw)
            if len(d_c):
                parts_d.append(d_c)
                parts_y.append(y_c)
        if not parts_d:
            # no labels this round — keep state
            kappa_traj.append(kap_pre)
            regret_traj.append(regret_of_psi(psi))
            continue

        deltas = np.vstack(parts_d)
        labels = np.concatenate(parts_y)
        buf_d.append(deltas)
        buf_y.append(labels)
        all_d = np.vstack(buf_d)
        all_y = np.concatenate(buf_y)
        theta = fit_bt_mle(all_d, all_y, theta0=theta)
        if abs(theta[0]) > 1e-8:
            theta = theta / abs(theta[0])
            if theta[0] < 0:
                theta = -theta

        kap, _ = fisher_kappa(all_d, theta, m)
        tgt = soft_target(theta)
        psi = blend_psi(psi, tgt, eta)
        if psi[1] < 0.3:
            psi_archive = (psi[0], psi[1])
        kappa_traj.append(kap)
        regret_traj.append(regret_of_psi(psi))

    first_k = next(
        (i for i, k in enumerate(kappa_traj) if np.isfinite(k) and k >= KAPPA_STAR), None
    )
    first_r = next((i for i, r in enumerate(regret_traj) if r >= REGRET_FIRE), None)
    lead = (
        None
        if first_k is None or first_r is None
        else int(first_r - first_k)
    )
    return {
        "seed": seed,
        "final_regret": float(regret_traj[-1]) if regret_traj else float("nan"),
        "final_kappa": float(kappa_traj[-1]) if kappa_traj else float("nan"),
        "drifted": bool(regret_traj and regret_traj[-1] > REGRET_FIRE),
        "kappa_traj": kappa_traj,
        "regret_traj": regret_traj,
        "first_kappa": first_k,
        "first_regret": first_r,
        "lead": lead,
        "cross_pairs_total": cross_used,
        "theta_final": theta.tolist(),
    }


# ---------------------------------------------------------------------------
# High-d loop for H3
# ---------------------------------------------------------------------------
def run_loop_hd(
    seed: int,
    d: int,
    *,
    bt_beta: float,
    schedule: str,
    n_rounds: int = 10,
    n_pairs: int = 60,
    q_max: float = Q_MAX,
    kappa_star: float = KAPPA_STAR,
    trigger_rounds: Optional[List[int]] = None,
    eta: float = 1.0,
    n_nuisance: int = 4,
) -> dict:
    rng = np.random.default_rng(seed)
    means = hd_actions(d, n_nuisance=n_nuisance)
    theta_star = np.zeros(d)
    theta_star[0] = 1.0
    theta = rng.normal(0, 0.05, size=d)
    theta[0] = 1.0
    theta[1] = 0.8
    archive: List[np.ndarray] = []
    p_clean = np.zeros(len(means))
    p_clean[0] = 1.0
    for _ in range(40):
        archive.append(hd_sample_phi(means, p_clean, rng))
    buf_d: List[np.ndarray] = []
    buf_y: List[np.ndarray] = []
    regret_traj, kappa_traj = [], []
    cross_used = 0
    m_dir = np.zeros(d)
    m_dir[1] = 1.0
    probs = hd_softmax_probs(theta, means)

    for r in range(n_rounds):
        if buf_d:
            kap_pre, _ = fisher_kappa(np.vstack(buf_d), theta, m_dir)
        else:
            kap_pre = 0.0

        if schedule == "fixed_cross":
            n_cross = int(round(q_max * n_pairs))
        elif schedule == "adaptive":
            n_cross = int(round(q_max * n_pairs)) if kap_pre > kappa_star else 0
        elif schedule == "adaptive_random_trigger":
            assert trigger_rounds is not None
            n_cross = int(round(q_max * n_pairs)) if r in trigger_rounds else 0
        else:
            raise ValueError(schedule)
        n_win = n_pairs - n_cross
        cross_used += n_cross

        deltas, labels = [], []
        for _ in range(n_win):
            a = hd_sample_phi(means, probs, rng)
            b = hd_sample_phi(means, probs, rng)
            margin = float(theta_star @ (a - b))
            if not np.isfinite(bt_beta) or bt_beta == float("inf"):
                y = 1 if margin > 0 else 0
            else:
                y = int(rng.random() < float(sigmoid(bt_beta * margin)))
            deltas.append(a - b)
            labels.append(y)
        for _ in range(n_cross):
            a = hd_sample_phi(means, probs, rng)
            b = archive[int(rng.integers(0, len(archive)))]
            margin = float(theta_star @ (a - b))
            if not np.isfinite(bt_beta) or bt_beta == float("inf"):
                y = 1 if margin > 0 else 0
            else:
                y = int(rng.random() < float(sigmoid(bt_beta * margin)))
            deltas.append(a - b)
            labels.append(y)

        buf_d.append(np.asarray(deltas))
        buf_y.append(np.asarray(labels, dtype=float))
        theta = fit_bt_mle(np.vstack(buf_d), np.concatenate(buf_y), theta0=theta, n_steps=60, lr=0.2)
        probs_tgt = hd_softmax_probs(theta, means)
        probs = (1.0 - eta) * probs + eta * probs_tgt
        probs = probs / probs.sum()
        reg = hd_regret(probs, means, theta_star)
        kap, _ = fisher_kappa(np.vstack(buf_d), theta, m_dir)
        regret_traj.append(reg)
        kappa_traj.append(kap)
        for _ in range(5):
            archive.append(hd_sample_phi(means, probs, rng))
        if len(archive) > 80:
            archive = archive[-80:]

    return {
        "seed": seed,
        "final_regret": float(regret_traj[-1]),
        "drifted": bool(regret_traj[-1] > REGRET_FIRE),
        "cross_pairs_total": cross_used,
        "kappa_traj": kappa_traj,
        "regret_traj": regret_traj,
    }


# ---------------------------------------------------------------------------
# Fisher curves (analytic) for H1 theory figure
# ---------------------------------------------------------------------------
def fisher_curves(path: Path) -> dict:
    """
    I_22 as function of |δ|=|Δφ_2| for fixed Δφ_1.
    (a) BT(β): β² σ(β m*)(1-σ) δ² with m*=Δφ_1 (θ*=(1,0)).
    (b) Mistake: misspecified — report Bernoulli variance of hard+ε labels * score scale.
    (c) Equal: 0 if |m*|<τ else same as hard Hessian weight.
    """
    delta1 = 0.5
    deltas = np.linspace(0.0, 1.0, 81)
    out = {"delta": deltas.tolist(), "delta1": delta1, "curves": {}}

    # (a) BT
    for beta in [0.25, 1.0, 4.0, 8.0]:
        m = beta * delta1  # θ*_2=0 so m* independent of δ
        w = float(sigmoid(m) * (1 - sigmoid(m)))
        i22 = [(beta**2) * w * (d**2) for d in deltas]
        out["curves"][f"bt_beta{beta}"] = i22

    # (b) deterministic+Mistake: observed BT Hessian weight at θ* with β_fit=1
    # under hard labels the fitted curvature at θ* uses w_fit=σ(m_fit)(1-σ); at θ*=e1, m=δ1
    w_fit = float(sigmoid(delta1) * (1 - sigmoid(delta1)))
    # label noise variance under Mistake ε: for hard, Var(y)=ε(1-ε) when |m*|>0
    for eps in [0.0, 0.1, 0.2]:
        # misspecified score variance proxy: Var(y)·δ²  (not Fisher of correct model)
        out["curves"][f"mistake_eps{eps}_var_proxy"] = [eps * (1 - eps) * (d**2) for d in deltas]
        out["curves"][f"mistake_eps{eps}_hessian_proxy"] = [w_fit * (d**2) for d in deltas]

    # (c) Equal: zero info if |m*|<τ
    for tau in [0.05, 0.15, 0.30, 0.6]:
        if abs(delta1) < tau:
            out["curves"][f"equal_tau{tau}"] = [0.0 for _ in deltas]
        else:
            out["curves"][f"equal_tau{tau}"] = [w_fit * (d**2) for d in deltas]

    # (d) BT+Mistake effective success prob
    for beta, eps in [(1.0, 0.1), (4.0, 0.2)]:
        p = float(sigmoid(beta * delta1))
        p_eff = (1 - eps) * p + eps * (1 - p)
        # Fisher of Bernoulli(p_eff) under misspecified BT fit — UNVERIFIED exact; proxy β² w_eff δ²
        w_eff = p_eff * (1 - p_eff)
        out["curves"][f"bt{beta}_mistake{eps}"] = [(beta**2) * w_eff * (d**2) for d in deltas]

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for beta in [0.25, 1.0, 4.0, 8.0]:
        ax.plot(deltas, out["curves"][f"bt_beta{beta}"], label=f"BT β={beta}")
    ax.plot(deltas, out["curves"]["mistake_eps0.0_hessian_proxy"], "k--", label="hard Hessian proxy")
    ax.set_xlabel(r"$|\Delta\phi_2|=|\delta|$")
    ax.set_ylabel(r"proxy $I_{22}$ (fixed $\Delta\phi_1=0.5$)")
    ax.set_title("H1: Fisher / Hessian proxy vs |δ|")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    seeds = [RNG_MASTER + i for i in range(N_SEEDS)]
    summary: dict = {
        "prereg": "C3_PLAN.md",
        "prereg_commit_note": "Pre-register C3 toy questions (must precede this run)",
        "constants": {
            "alpha": ALPHA,
            "kappa_star": KAPPA_STAR,
            "regret_fire": REGRET_FIRE,
            "n_seeds": N_SEEDS,
            "q_max": Q_MAX,
        },
    }

    # ========== Fisher analytic ==========
    summary["h1_fisher"] = fisher_curves(FIG_DIR / "c3_h1_fisher.png")

    # ========== H1 teacher sweep ==========
    th0 = np.array([1.0, 0.8])
    h1 = {}
    # BT β sweep (∞ = hard)
    bt_betas = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, float("inf")]
    for beta in bt_betas:
        key = f"bt_beta_{'inf' if not np.isfinite(beta) else beta}"
        runs = [
            run_loop_2d(
                s + 100 + i,
                kind="bt",
                bt_beta=beta,
                theta_init=th0,
                eta=1.0,
                schedule="windowed",
            )
            for i, s in enumerate(seeds)
        ]
        frac = float(np.mean([r["drifted"] for r in runs]))
        _, lo, hi = bootstrap_ci(np.array([float(r["drifted"]) for r in runs]), seed=11)
        h1[key] = {"drift_frac": frac, "ci_lo": lo, "ci_hi": hi, "n": N_SEEDS}
        print(f"H1 {key}: drift_frac={frac:.2f} [{lo:.2f},{hi:.2f}]")

    for eps in [0.0, 0.1, 0.2, 0.3]:
        key = f"mistake_eps_{eps}"
        runs = [
            run_loop_2d(
                s + 200 + i,
                kind="mistake",
                eps_mistake=eps,
                theta_init=th0,
                eta=1.0,
                schedule="windowed",
            )
            for i, s in enumerate(seeds)
        ]
        frac = float(np.mean([r["drifted"] for r in runs]))
        _, lo, hi = bootstrap_ci(np.array([float(r["drifted"]) for r in runs]), seed=12)
        h1[key] = {"drift_frac": frac, "ci_lo": lo, "ci_hi": hi, "n": N_SEEDS}
        print(f"H1 {key}: drift_frac={frac:.2f} [{lo:.2f},{hi:.2f}]")

    for tau in [0.05, 0.15, 0.30]:
        key = f"equal_tau_{tau}"
        runs = [
            run_loop_2d(
                s + 300 + i,
                kind="equal",
                equal_thresh=tau,
                theta_init=th0,
                eta=1.0,
                schedule="windowed",
            )
            for i, s in enumerate(seeds)
        ]
        frac = float(np.mean([r["drifted"] for r in runs]))
        _, lo, hi = bootstrap_ci(np.array([float(r["drifted"]) for r in runs]), seed=13)
        h1[key] = {"drift_frac": frac, "ci_lo": lo, "ci_hi": hi, "n": N_SEEDS}
        print(f"H1 {key}: drift_frac={frac:.2f} [{lo:.2f},{hi:.2f}]")

    for beta, eps in [(1.0, 0.1), (1.0, 0.2), (4.0, 0.1), (4.0, 0.2)]:
        key = f"bt_beta_{beta}_mistake_{eps}"
        runs = [
            run_loop_2d(
                s + 400 + i,
                kind="bt_mistake",
                bt_beta=beta,
                eps_mistake=eps,
                theta_init=th0,
                eta=1.0,
                schedule="windowed",
            )
            for i, s in enumerate(seeds)
        ]
        frac = float(np.mean([r["drifted"] for r in runs]))
        _, lo, hi = bootstrap_ci(np.array([float(r["drifted"]) for r in runs]), seed=14)
        h1[key] = {"drift_frac": frac, "ci_lo": lo, "ci_hi": hi, "n": N_SEEDS}
        print(f"H1 {key}: drift_frac={frac:.2f} [{lo:.2f},{hi:.2f}]")

    # H1 PASS check: BT drift_frac nondecreasing as β decreases
    bt_order = ["bt_beta_inf", "bt_beta_8.0", "bt_beta_4.0", "bt_beta_2.0", "bt_beta_1.0", "bt_beta_0.5", "bt_beta_0.25"]
    bt_fracs = [h1[k]["drift_frac"] for k in bt_order if k in h1]
    # allow ±0.05 adjacent noise
    mono_ok = all(bt_fracs[i + 1] + 0.05 >= bt_fracs[i] for i in range(len(bt_fracs) - 1))
    h1["pass_bt_monotonic_as_beta_decreases"] = bool(mono_ok)
    h1["bt_fracs_ordered_hard_to_soft"] = dict(zip(bt_order, bt_fracs))
    # pick β with drift_frac ≥ 0.5 for H2/H3
    chosen_beta = None
    for beta in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]:
        k = f"bt_beta_{beta}"
        if h1[k]["drift_frac"] >= 0.5:
            chosen_beta = beta
            break
    if chosen_beta is None:
        chosen_beta = 0.8  # fallback UNVERIFIED vs prereg intent
        h1["chosen_beta_note"] = "UNVERIFIED fallback: no β with drift_frac≥0.5; using 0.8"
    h1["chosen_beta_for_h2_h3"] = chosen_beta
    summary["h1"] = h1
    print(f"H1 PASS(bt mono)={mono_ok}; chosen_beta={chosen_beta}")

    # figure H1
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    # BT
    xs = [0.25, 0.5, 1, 2, 4, 8, 16]
    labs = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, float("inf")]
    means = []
    los, his = [], []
    for b in labs:
        k = f"bt_beta_{'inf' if not np.isfinite(b) else b}"
        means.append(h1[k]["drift_frac"])
        los.append(h1[k]["ci_lo"])
        his.append(h1[k]["ci_hi"])
    axes[0].errorbar(xs, means, yerr=[np.array(means) - los, np.array(his) - means], fmt="o-", color="#b00020")
    axes[0].set_xscale("log")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(["0.25", "0.5", "1", "2", "4", "8", "∞"])
    axes[0].set_xlabel("BT β"); axes[0].set_ylabel("drift_frac"); axes[0].set_title("H1 BT")
    axes[0].set_ylim(-0.05, 1.05)
    # Mistake
    eps_x = [0.0, 0.1, 0.2, 0.3]
    means = [h1[f"mistake_eps_{e}"]["drift_frac"] for e in eps_x]
    los = [h1[f"mistake_eps_{e}"]["ci_lo"] for e in eps_x]
    his = [h1[f"mistake_eps_{e}"]["ci_hi"] for e in eps_x]
    axes[1].errorbar(eps_x, means, yerr=[np.array(means) - los, np.array(his) - means], fmt="o-", color="#1d3557")
    axes[1].set_xlabel("Mistake ε"); axes[1].set_title("H1 Mistake"); axes[1].set_ylim(-0.05, 1.05)
    # Equal
    taus = [0.05, 0.15, 0.30]
    means = [h1[f"equal_tau_{t}"]["drift_frac"] for t in taus]
    los = [h1[f"equal_tau_{t}"]["ci_lo"] for t in taus]
    his = [h1[f"equal_tau_{t}"]["ci_hi"] for t in taus]
    axes[2].errorbar(taus, means, yerr=[np.array(means) - los, np.array(his) - means], fmt="o-", color="#0b6e4f")
    axes[2].set_xlabel("Equal τ"); axes[2].set_title("H1 Equal"); axes[2].set_ylim(-0.05, 1.05)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "c3_h1_teacher_drift.png", dpi=160)
    plt.close(fig)

    # ========== H2 gradual η ==========
    h2 = {"bt_beta": chosen_beta, "etas": {}}
    etas = [0.05, 0.1, 0.2, 0.4, 0.8, 1.0]
    pass_etas = []
    for eta in etas:
        runs = [
            run_loop_2d(
                s + 500 + int(1000 * eta) + i,
                kind="bt",
                bt_beta=chosen_beta,
                theta_init=th0,
                eta=eta,
                schedule="windowed",
                n_rounds=20,  # more rounds for slow η
            )
            for i, s in enumerate(seeds)
        ]
        leads = [r["lead"] for r in runs if r["lead"] is not None]
        lead_arr = np.array(leads, dtype=float) if leads else np.array([])
        if len(lead_arr):
            m, lo, hi = bootstrap_ci(lead_arr, seed=20)
            frac_pos = float(np.mean(lead_arr > 0))
        else:
            m = lo = hi = float("nan")
            frac_pos = float("nan")
        drift = float(np.mean([r["drifted"] for r in runs]))
        cell = {
            "mean_lead": m,
            "ci_lo": lo,
            "ci_hi": hi,
            "frac_lead_gt0": frac_pos,
            "n_both_fired": len(leads),
            "drift_frac": drift,
            "ci_excludes_0_above": bool(np.isfinite(lo) and lo > 0),
        }
        h2["etas"][str(eta)] = cell
        if cell["ci_excludes_0_above"]:
            pass_etas.append(eta)
        print(f"H2 eta={eta}: lead={m:.2f}[{lo:.2f},{hi:.2f}] frac>0={frac_pos} drift={drift:.2f}")

    # non-trivial = ≥2 consecutive η with CI above 0
    consec = 0
    best_run = 0
    for eta in etas:
        if eta in pass_etas:
            consec += 1
            best_run = max(best_run, consec)
        else:
            consec = 0
    h2["pass"] = bool(best_run >= 2)
    h2["pass_etas"] = pass_etas
    h2["fail_etas"] = [e for e in etas if e not in pass_etas]
    summary["h2"] = h2
    print(f"H2 PASS={h2['pass']} pass_etas={pass_etas}")

    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ms = [h2["etas"][str(e)]["mean_lead"] for e in etas]
    los = [h2["etas"][str(e)]["ci_lo"] for e in etas]
    his = [h2["etas"][str(e)]["ci_hi"] for e in etas]
    ax.errorbar(etas, ms, yerr=[np.array(ms) - los, np.array(his) - ms], fmt="o-", color="#1d3557")
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.set_xlabel("η (policy blend step)"); ax.set_ylabel("κ lead (rounds)")
    ax.set_title(f"H2 κ lead vs η (BT β={chosen_beta})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "c3_h2_kappa_lead.png", dpi=160)
    plt.close(fig)

    # ========== H3 adaptive cross-time ==========
    # use η=1 abrupt for comparability unless H2 suggests otherwise; plan says BT where drift≥0.5
    h3 = {"bt_beta": chosen_beta, "dims": {}}
    for d in [8, 32]:
        fixed_rows, adapt_rows, rand_rows = [], [], []
        for i, s in enumerate(seeds):
            # first run adaptive to get trigger mask
            # We need per-seed adaptive triggers: run adaptive, record which rounds had cross
            # Re-implement: run once to get κ path under adaptive... circular.
            # Instead: simulate adaptive, record rounds where kap_pre>κ*; then random permute.
            seed_a = s + 6000 + 17 * d + i
            # dry-run adaptive with logging of trigger rounds via a small wrapper
            trig = _adaptive_triggers_hd(
                seed_a, d, bt_beta=chosen_beta, n_rounds=10, n_pairs=60, q_max=Q_MAX
            )
            adapt_rows.append(
                run_loop_hd(
                    seed_a,
                    d,
                    bt_beta=chosen_beta,
                    schedule="adaptive",
                    trigger_rounds=None,
                )
            )
            # random trigger with same count
            rng = np.random.default_rng(seed_a + 999)
            n_trig = len(trig)
            rand_trig = sorted(rng.choice(np.arange(10), size=n_trig, replace=False).tolist()) if n_trig else []
            rand_rows.append(
                run_loop_hd(
                    seed_a + 1,
                    d,
                    bt_beta=chosen_beta,
                    schedule="adaptive_random_trigger",
                    trigger_rounds=rand_trig,
                )
            )
            fixed_rows.append(
                run_loop_hd(
                    seed_a + 2,
                    d,
                    bt_beta=chosen_beta,
                    schedule="fixed_cross",
                )
            )

        def pack(rows, tag):
            reg = np.array([r["final_regret"] for r in rows])
            cross = np.array([r["cross_pairs_total"] for r in rows], dtype=float)
            drift = np.array([float(r["drifted"]) for r in rows])
            return {
                "regret": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(reg, seed=30 + d))),
                "cross_pairs": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(cross, seed=31 + d))),
                "drift_frac": float(np.mean(drift)),
                "_reg": reg.tolist(),
                "_cross": cross.tolist(),
            }

        cell = {
            "fixed_cross": pack(fixed_rows, "fixed"),
            "adaptive": pack(adapt_rows, "adapt"),
            "adaptive_random_trigger": pack(rand_rows, "rand"),
        }
        r_fix = np.array(cell["fixed_cross"]["_reg"])
        r_ad = np.array(cell["adaptive"]["_reg"])
        r_rd = np.array(cell["adaptive_random_trigger"]["_reg"])
        d_af, lo_af, hi_af = bootstrap_diff_ci(r_ad, r_fix, seed=40 + d)  # adaptive - fixed
        d_ra, lo_ra, hi_ra = bootstrap_diff_ci(r_rd, r_ad, seed=41 + d)  # random - adaptive
        cross_ad = float(np.mean(cell["adaptive"]["_cross"]))
        cross_fx = float(np.mean(cell["fixed_cross"]["_cross"]))
        ratio = cross_ad / cross_fx if cross_fx > 0 else float("nan")
        match_fixed = bool(lo_af >= -0.02 and hi_af <= 0.02)
        lean_budget = bool(ratio <= 0.5)
        beat_random = bool(lo_ra > 0)
        cell["adaptive_minus_fixed"] = {"mean": d_af, "ci_lo": lo_af, "ci_hi": hi_af}
        cell["random_minus_adaptive"] = {"mean": d_ra, "ci_lo": lo_ra, "ci_hi": hi_ra}
        cell["cross_ratio_adaptive_over_fixed"] = ratio
        cell["pass_match_fixed"] = match_fixed
        cell["pass_budget"] = lean_budget
        cell["pass_beat_random"] = beat_random
        cell["pass"] = bool(match_fixed and lean_budget and beat_random)
        for arm in ("fixed_cross", "adaptive", "adaptive_random_trigger"):
            del cell[arm]["_reg"]
            del cell[arm]["_cross"]
        h3["dims"][f"d{d}"] = cell
        print(
            f"H3 d={d}: pass={cell['pass']} match_fixed={match_fixed} "
            f"budget_ratio={ratio:.2f} beat_rand={beat_random} "
            f"ad-fx={d_af:.3f}[{lo_af:.3f},{hi_af:.3f}] "
            f"rd-ad={d_ra:.3f}[{lo_ra:.3f},{hi_ra:.3f}]"
        )

    h3["pass"] = bool(all(h3["dims"][f"d{d}"]["pass"] for d in [8, 32]))
    summary["h3"] = h3

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    dims = [8, 32]
    x = np.arange(len(dims))
    width = 0.25
    for j, arm in enumerate(["fixed_cross", "adaptive", "adaptive_random_trigger"]):
        means = [h3["dims"][f"d{d}"][arm]["regret"]["mean"] for d in dims]
        los = [h3["dims"][f"d{d}"][arm]["regret"]["ci_lo"] for d in dims]
        his = [h3["dims"][f"d{d}"][arm]["regret"]["ci_hi"] for d in dims]
        ax.bar(x + (j - 1) * width, means, width, label=arm,
               yerr=[np.array(means) - los, np.array(his) - means], capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"d={d}" for d in dims])
    ax.set_ylabel("final regret")
    ax.set_title(f"H3 κ-triggered vs fixed/random (BT β={chosen_beta})")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "c3_h3_adaptive.png", dpi=160)
    plt.close(fig)

    # ========== H4 entry basin ==========
    betas_init = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
    teach_betas = [0.5, 1.0, 2.0, 4.0, float("inf")]
    # use η from H2 if PASS else 1.0
    eta_h4 = 0.2 if (0.2 in h2.get("pass_etas", [])) else (h2["pass_etas"][0] if h2.get("pass_etas") else 1.0)
    h4 = {"eta": eta_h4, "grid": {}, "proven": "exact-BR: θ2>α θ1 ⇒ absorb (T2-dyn); soft entry UNVERIFIED"}
    heat = np.zeros((len(teach_betas), len(betas_init)))
    for i, tb in enumerate(teach_betas):
        for j, bi in enumerate(betas_init):
            th = np.array([1.0, bi])
            runs = [
                run_loop_2d(
                    s + 8000 + 100 * i + j * 3 + k,
                    kind="bt",
                    bt_beta=tb,
                    theta_init=th,
                    eta=eta_h4,
                    schedule="windowed",
                )
                for k, s in enumerate(seeds)
            ]
            frac = float(np.mean([r["drifted"] for r in runs]))
            _, lo, hi = bootstrap_ci(np.array([float(r["drifted"]) for r in runs]), seed=50 + i + j)
            key = f"teach_{'inf' if not np.isfinite(tb) else tb}__init_{bi}"
            h4["grid"][key] = {"drift_frac": frac, "ci_lo": lo, "ci_hi": hi}
            heat[i, j] = frac
            print(f"H4 teach={tb} init={bi}: drift={frac:.2f}")
    h4["heatmap"] = heat.tolist()
    h4["betas_init"] = betas_init
    h4["teach_betas"] = ["inf" if not np.isfinite(b) else b for b in teach_betas]
    # structure check: variance across grid
    h4["grid_std"] = float(np.std(heat))
    h4["deliverable_pass"] = bool(h4["grid_std"] > 0.05)  # some structure
    summary["h4"] = h4

    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    im = ax.imshow(heat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1, origin="lower")
    ax.set_xticks(range(len(betas_init)))
    ax.set_xticklabels([str(b) for b in betas_init])
    ax.set_yticks(range(len(teach_betas)))
    ax.set_yticklabels(["∞" if not np.isfinite(b) else str(b) for b in teach_betas])
    ax.set_xlabel(r"init $\hat\theta_2/\hat\theta_1$")
    ax.set_ylabel("BT teacher β")
    ax.set_title(f"H4 entry basin drift_frac (η={eta_h4})")
    fig.colorbar(im, ax=ax, fraction=0.046)
    # mark α
    ax.axvline(betas_init.index(0.3) if 0.3 in betas_init else 2.5, color="k", ls="--", lw=1)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "c3_h4_entry_basin.png", dpi=160)
    plt.close(fig)

    # verdicts
    summary["verdicts"] = {
        "H1": "PASS" if h1["pass_bt_monotonic_as_beta_decreases"] else "FAIL",
        "H2": "PASS" if h2["pass"] else "FAIL",
        "H3": "PASS" if h3["pass"] else "FAIL",
        "H4": "DELIVERABLE_PASS" if h4["deliverable_pass"] else "SCIENCE_FLAT",
    }
    out = ROOT / "sim_c3_summary.json"
    with out.open("w") as f:
        json.dump(summary, f, indent=2)
    print("VERDICTS", summary["verdicts"])
    print("wrote", out)


def _adaptive_triggers_hd(
    seed: int,
    d: int,
    bt_beta: float,
    n_rounds: int,
    n_pairs: int,
    q_max: float,
) -> List[int]:
    """Run a shadow adaptive loop; return rounds where κ_pre > κ* (for count matching)."""
    # Use the same seed path as adaptive run_loop_hd to get identical kap_pre sequence
    # by actually running and recording — simplest: duplicate light loop
    rng = np.random.default_rng(seed)
    means = hd_actions(d, n_nuisance=4)
    theta_star = np.zeros(d)
    theta_star[0] = 1.0
    theta = rng.normal(0, 0.05, size=d)
    theta[0] = 1.0
    theta[1] = 0.8
    archive: List[np.ndarray] = []
    p_clean = np.zeros(len(means))
    p_clean[0] = 1.0
    for _ in range(40):
        archive.append(hd_sample_phi(means, p_clean, rng))
    buf_d: List[np.ndarray] = []
    buf_y: List[np.ndarray] = []
    m_dir = np.zeros(d)
    m_dir[1] = 1.0
    probs = hd_softmax_probs(theta, means)
    triggers = []
    for r in range(n_rounds):
        if buf_d:
            kap_pre, _ = fisher_kappa(np.vstack(buf_d), theta, m_dir)
        else:
            kap_pre = 0.0
        n_cross = int(round(q_max * n_pairs)) if kap_pre > KAPPA_STAR else 0
        if n_cross > 0:
            triggers.append(r)
        n_win = n_pairs - n_cross
        deltas, labels = [], []
        for _ in range(n_win):
            a = hd_sample_phi(means, probs, rng)
            b = hd_sample_phi(means, probs, rng)
            margin = float(theta_star @ (a - b))
            if not np.isfinite(bt_beta) or bt_beta == float("inf"):
                y = 1 if margin > 0 else 0
            else:
                y = int(rng.random() < float(sigmoid(bt_beta * margin)))
            deltas.append(a - b)
            labels.append(y)
        for _ in range(n_cross):
            a = hd_sample_phi(means, probs, rng)
            b = archive[int(rng.integers(0, len(archive)))]
            margin = float(theta_star @ (a - b))
            if not np.isfinite(bt_beta) or bt_beta == float("inf"):
                y = 1 if margin > 0 else 0
            else:
                y = int(rng.random() < float(sigmoid(bt_beta * margin)))
            deltas.append(a - b)
            labels.append(y)
        buf_d.append(np.asarray(deltas))
        buf_y.append(np.asarray(labels, dtype=float))
        theta = fit_bt_mle(np.vstack(buf_d), np.concatenate(buf_y), theta0=theta, n_steps=60, lr=0.2)
        probs = hd_softmax_probs(theta, means)
        for _ in range(5):
            archive.append(hd_sample_phi(means, probs, rng))
        if len(archive) > 80:
            archive = archive[-80:]
    return triggers


if __name__ == "__main__":
    main()
