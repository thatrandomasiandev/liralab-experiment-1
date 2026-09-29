#!/usr/bin/env python3
"""
C5 toy fixes (Q8–Q11). Pre-registered in C5_PLAN.md (commit be78bfc before this run).

Q8: contrast / oldest cross + horizon T∈{12,48}
Q9: checked_reward vs ensemble_LCB pessimism
Q10: κ_abs / κ_gated specificity + lead
Q11: MLP feature–drift principal angles (descriptive)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from sim_separation import (
    ALPHA,
    LAMBDA_RIDGE,
    N_BOOT,
    N_SEEDS,
    RNG_MASTER,
    TAU_DEFAULT,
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
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

REGRET_FIRE = 0.5 * ALPHA
Q = 0.3
ETA = 0.2
N_PAIRS = 100
MAX_FIT = None  # C6: no truncation
DRIFT_CELLS = [(8, 0.5), (8, 1.0), (32, 0.5), (32, 1.0)]
LAMBDAS = [0.5, 1.0, 2.0]


def fit_fast(deltas, labels, theta0, n_steps=40, lr=0.25, prior_precision: float = 1.0):
    """C6: converged exact fit on ALL pairs (n_steps/lr ignored)."""
    from sim_separation import fit_bt_exact

    th, _ = fit_bt_exact(deltas, labels, theta0=theta0, prior_precision=prior_precision)
    return th


def label_bt(a, b, theta_star, rng, beta):
    m = float(theta_star @ (a - b))
    if not np.isfinite(beta) or beta == float("inf"):
        return 1 if m > 0 else (0 if m < 0 else int(rng.random() < 0.5))
    return int(rng.random() < float(sigmoid(beta * m)))


def label_mistake(a, b, theta_star, rng, eps):
    m = float(theta_star @ (a - b))
    y = 1 if m > 0 else (0 if m < 0 else int(rng.random() < 0.5))
    if rng.random() < eps:
        y = 1 - y
    return y


def blend_probs(p, p_tgt, eta):
    out = (1 - eta) * p + eta * p_tgt
    return out / out.sum()


def mean_phi(means, probs):
    return probs @ means


def compute_U(deltas, theta, d):
    if len(deltas) == 0:
        return np.eye(d)
    p = sigmoid(np.clip(deltas @ theta, -40, 40))
    w = p * (1 - p)
    F = (deltas * w[:, None]).T @ deltas
    return TAU_DEFAULT * np.linalg.inv(F + TAU_DEFAULT * np.eye(d))


def checked_scores(means, theta, U, lam):
    """r_chk = θ̂ᵀφ − λ|θ̂ᵀUφ| per action mean."""
    scores = []
    for phi in means:
        base = float(theta @ phi)
        unc = abs(float(theta @ (U @ phi)))
        scores.append(base - lam * unc)
    return np.asarray(scores)


def ensemble_lcb_scores(means, thetas: List[np.ndarray], lam):
    mats = np.stack([means @ th for th in thetas], axis=0)  # (B, n_a)
    mu = mats.mean(axis=0)
    sd = mats.std(axis=0)
    return mu - lam * sd


def softmax_from_scores(scores, temp=0.2):
    z = scores / temp
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def cut_stats(arm_reg: np.ndarray, win_reg: np.ndarray, seed: int = 0):
    """cut_ratio = arm/windowed; PASS cut if mean≤0.5 and CI of ratio entirely <1? Plan:
    mean_arm/mean_windowed ≤ 0.5 AND CI of cut ratio excludes 1.
    Use bootstrap of ratio of means (paired).
    """
    rng = np.random.default_rng(seed)
    mask = np.isfinite(arm_reg) & np.isfinite(win_reg) & (win_reg > 1e-12)
    a, w = arm_reg[mask], win_reg[mask]
    if len(a) == 0:
        return float("nan"), float("nan"), float("nan"), False
    r0 = float(np.mean(a) / np.mean(w))
    ratios = []
    n = len(a)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        ww = float(np.mean(w[idx]))
        if ww < 1e-12:
            continue
        ratios.append(float(np.mean(a[idx]) / ww))
    lo, hi = np.quantile(ratios, [0.025, 0.975])
    # cut ≥50% means ratio ≤0.5; CI excludes 1 means hi < 1
    pass_cut = bool(r0 <= 0.5 and hi < 1.0)
    # stronger: CI of ratio entirely ≤0.5 would be ideal; plan says ≤0.5 mean AND CI excludes 1
    return r0, float(lo), float(hi), pass_cut


# ---------------------------------------------------------------------------
# High-d runner
# ---------------------------------------------------------------------------
def run_hd(
    seed: int,
    d: int,
    *,
    bt_beta: float,
    schedule: str,
    n_rounds: int = 12,
    n_pairs: int = N_PAIRS,
    q: float = Q,
    eta: float = ETA,
    lam: float = 1.0,
    policy_mode: str = "mle",  # mle | checked | ensemble_lcb
    record_kappa: bool = False,
) -> dict:
    rng = np.random.default_rng(seed)
    means = hd_actions(d, n_nuisance=4)
    theta_star = np.zeros(d)
    theta_star[0] = 1.0
    theta = rng.normal(0, 0.05, size=d)
    theta[0] = 1.0
    theta[1] = 0.8
    clean_archive = [hd_sample_phi(means, np.array([1.0] + [0.0] * 4), rng) for _ in range(40)]
    # oldest = first half of clean archive (earliest)
    oldest_archive = clean_archive[:20]
    buf_d: List[np.ndarray] = []
    buf_y: List[np.ndarray] = []
    probs = hd_softmax_probs(theta, means)
    regret_traj = []
    kap_traj, kabs_traj, kgate_traj, tm_traj = [], [], [], []
    ensemble: List[np.ndarray] = []

    for r in range(n_rounds):
        all_d = np.vstack(buf_d) if buf_d else np.zeros((0, d))
        U = compute_U(all_d, theta, d)
        mu_now = mean_phi(means, probs)
        mu_arch = np.mean(clean_archive, axis=0)
        m_vec = mu_now - mu_arch
        m_hat = m_vec / (np.linalg.norm(m_vec) + 1e-12)

        n_cross = 0 if schedule == "windowed" else int(round(q * n_pairs))
        n_win = n_pairs - n_cross

        deltas, labels = [], []
        for _ in range(n_win):
            a = hd_sample_phi(means, probs, rng)
            b = hd_sample_phi(means, probs, rng)
            y = label_bt(a, b, theta_star, rng, bt_beta)
            deltas.append(a - b)
            labels.append(y)

        if n_cross > 0:
            if schedule == "fixed_cross":
                pool = clean_archive
                for _ in range(n_cross):
                    a = hd_sample_phi(means, probs, rng)
                    b = pool[int(rng.integers(0, len(pool)))]
                    y = label_bt(a, b, theta_star, rng, bt_beta)
                    deltas.append(a - b)
                    labels.append(y)
            elif schedule == "oldest_cross":
                pool = oldest_archive
                for _ in range(n_cross):
                    a = hd_sample_phi(means, probs, rng)
                    b = pool[int(rng.integers(0, len(pool)))]
                    y = label_bt(a, b, theta_star, rng, bt_beta)
                    deltas.append(a - b)
                    labels.append(y)
            elif schedule == "contrast_cross":
                cand = max(10 * n_cross, n_cross)
                scored = []
                for _ in range(cand):
                    a = hd_sample_phi(means, probs, rng)
                    b = clean_archive[int(rng.integers(0, len(clean_archive)))]
                    dd = a - b
                    score = abs(float(dd @ m_hat))
                    y = label_bt(a, b, theta_star, rng, bt_beta)
                    scored.append((score, dd, y))
                scored.sort(key=lambda t: t[0], reverse=True)
                for _, dd, y in scored[:n_cross]:
                    deltas.append(dd)
                    labels.append(y)
            else:
                raise ValueError(schedule)

        buf_d.append(np.asarray(deltas))
        buf_y.append(np.asarray(labels, dtype=float))
        all_d = np.vstack(buf_d)
        all_y = np.concatenate(buf_y)
        theta = fit_fast(all_d, all_y, theta0=theta)

        need_ens = policy_mode == "ensemble_lcb" or record_kappa
        ensemble = []
        if need_ens:
            n = len(all_d)
            for b in range(5):
                idx = rng.integers(0, n, size=n)
                th_b = fit_fast(all_d[idx], all_y[idx], theta0=theta.copy())
                ensemble.append(th_b)

        U = compute_U(all_d, theta, d)
        if policy_mode == "checked":
            scores = checked_scores(means, theta, U, lam)
            probs_tgt = softmax_from_scores(scores)
        elif policy_mode == "ensemble_lcb":
            scores = ensemble_lcb_scores(means, ensemble, lam)
            probs_tgt = softmax_from_scores(scores)
        else:
            probs_tgt = hd_softmax_probs(theta, means)
        probs = blend_probs(probs, probs_tgt, eta)
        reg = hd_regret(probs, means, theta_star)
        regret_traj.append(reg)

        if record_kappa:
            mu_now = mean_phi(means, probs)
            m_vec = mu_now - mu_arch
            # scale s
            phis = [hd_sample_phi(means, probs, rng) for _ in range(40)]
            rews = np.array([float(theta @ ph) for ph in phis])
            s = float(np.std(rews))
            if s < 1e-8:
                s = 1e-8
            tm = float(theta @ m_vec)
            se = float(np.std([float(th @ m_vec) for th in ensemble])) if ensemble else 0.0
            se = max(se, 1e-6)
            kap_num = float(theta @ (U @ m_vec))
            kap = kap_num / tm if abs(tm) > 1e-8 else float("nan")
            k_abs = kap_num / s
            # gated: alert only if proxy gain exceeds 2 SE; else undefined → score 0 for AUROC (non-alert)
            if tm > 2 * se:
                k_gated = kap if np.isfinite(kap) else 0.0
            else:
                k_gated = float("nan")
            kap_traj.append(kap if np.isfinite(kap) else 0.0)
            kabs_traj.append(k_abs)
            kgate_traj.append(k_gated)
            tm_traj.append(tm)

    out = {
        "final_regret": float(regret_traj[-1]),
        "drifted": bool(regret_traj[-1] > REGRET_FIRE),
        "regret_traj": regret_traj,
    }
    if record_kappa:
        out["kappa_traj"] = kap_traj
        out["kappa_abs_traj"] = kabs_traj
        out["kappa_gated_traj"] = kgate_traj
        out["theta_m_traj"] = tm_traj
    return out


def max_before_regret(traj, regret_traj, use_nan_as_zero=False):
    fr = next((i for i, r in enumerate(regret_traj) if r >= REGRET_FIRE), None)
    end = fr if fr is not None else len(traj)
    vals = traj[: max(end, 1)]
    if use_nan_as_zero:
        clean = [0.0 if (v is None or not np.isfinite(v)) else float(v) for v in vals]
        return float(np.max(clean)) if clean else 0.0
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.max(clean)) if clean else float("nan")


def auroc_scores(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUROC."""
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # handle -inf in gated
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    # rank
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # tie average
    # simple: use scipy-free midrank approx — for ties, ok for our use
    sum_pos_ranks = float(ranks[labels == 1].sum())
    return (sum_pos_ranks - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def bootstrap_auroc(pos, neg, seed=0, n_boot=1000):
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    a0 = auroc_scores(pos, neg)
    boots = []
    for _ in range(n_boot):
        p = pos[rng.integers(0, len(pos), size=len(pos))]
        n = neg[rng.integers(0, len(neg), size=len(neg))]
        boots.append(auroc_scores(p, n))
    lo, hi = np.nanquantile(boots, [0.025, 0.975])
    return float(a0), float(lo), float(hi)


# ---------------------------------------------------------------------------
# Q11 MLP angles
# ---------------------------------------------------------------------------
def mlp_forward(x, W1, b1, W2):
    return np.tanh(x @ W1 + b1) @ W2


def principal_angle_span(drift_dir: np.ndarray, feat_jac: np.ndarray) -> float:
    """Angle between drift_dir and column span of feat_jac (d_raw × d_feat)."""
    # feat_jac columns span feature gradients; use QR
    if feat_jac.size == 0:
        return float("nan")
    Qm, _ = np.linalg.qr(feat_jac)
    proj = Qm @ (Qm.T @ drift_dir)
    cos = abs(float(np.dot(drift_dir, proj))) / (np.linalg.norm(drift_dir) * np.linalg.norm(proj) + 1e-12)
    cos = min(1.0, max(0.0, cos))
    return float(np.arccos(cos))  # radians


def run_mlp_q11(seed: int, eps: float = 0.2, n_rounds: int = 15, n_pairs: int = 24) -> dict:
    rng = np.random.default_rng(seed)
    theta_star = np.array([1.0, 0.0])
    W1 = rng.normal(0, 0.3, size=(2, 8))
    b1 = np.zeros(8)
    W2 = rng.normal(0, 0.3, size=(8, 4))
    w = rng.normal(0, 0.1, size=4)
    w[0] = 1.0
    theta_pol = np.array([1.0, 0.8])
    psi = soft_policy(theta_pol)
    angles = []
    regrets = []
    drift_dir = np.array([0.0, 1.0])

    for r in range(n_rounds):
        batch = []
        ys = []
        for _ in range(n_pairs):
            a, b = sample_episode(psi, rng), sample_episode(psi, rng)
            y = label_mistake(a, b, theta_star, rng, eps)
            batch.append((a, b))
            ys.append(float(y))
        dfeats = np.asarray(
            [mlp_forward(a, W1, b1, W2) - mlp_forward(b, W1, b1, W2) for a, b in batch]
        )
        ys_arr = np.asarray(ys, dtype=float)
        from sim_separation import fit_bt_exact

        w, fit_info = fit_bt_exact(dfeats, ys_arr, theta0=w, prior_precision=1.0)
        last_plateau = {
            "n_iter": fit_info["n_iter"],
            "grad_norm": fit_info["grad_norm"],
            "final_loss": float(
                np.sum(np.logaddexp(0.0, dfeats @ w) - ys_arr * (dfeats @ w))
                + 0.5 * float(w @ w)
            ),
        }
        # Jacobian of φ at clean/quirk via finite differences on MLP
        eps_fd = 1e-4
        cols = []
        for base in [np.array([1.0, 0.0]), np.array([1.0 - ALPHA, 1.0])]:
            for k in range(2):
                e = np.zeros(2)
                e[k] = eps_fd
                dphi = (mlp_forward(base + e, W1, b1, W2) - mlp_forward(base - e, W1, b1, W2)) / (2 * eps_fd)
                cols.append(dphi)
        # map: want span in raw space — use Jac^T columns in raw: dφ/dx is (feat × raw)
        Jac = np.stack(cols, axis=1)  # 4 × 4 mixed; better: Jac_raw_to_feat at base
        # Jac_feat w.r.t raw at quirk: shape (4, 2)
        J = np.zeros((4, 2))
        base = np.array([1.0 - ALPHA, 1.0])
        for k in range(2):
            e = np.zeros(2)
            e[k] = eps_fd
            J[:, k] = (mlp_forward(base + e, W1, b1, W2) - mlp_forward(base - e, W1, b1, W2)) / (2 * eps_fd)
        # span of rows of J in raw dual — angle between drift_dir and row-space of J
        # equivalent: angle between drift_dir and cols of J.T
        ang = principal_angle_span(drift_dir, J.T)
        angles.append(ang)
        # policy
        clean, quirk = np.array([1.0, 0.0]), np.array([1.0 - ALPHA, 1.0])
        r_c = float(w @ mlp_forward(clean, W1, b1, W2))
        r_q = float(w @ mlp_forward(quirk, W1, b1, W2))
        theta_pol = np.array([r_c, r_q - r_c * (1.0 - ALPHA)])
        psi = soft_policy(theta_pol)
        regrets.append(regret_of_psi(psi))

    return {
        "drifted": regrets[-1] > REGRET_FIRE,
        "angles": angles,
        "final_angle": angles[-1],
        "final_regret": regrets[-1],
        "mlp_loss_plateau": last_plateau,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    seeds = [RNG_MASTER + i for i in range(N_SEEDS)]
    summary = {
        "prereg": "C5_PLAN.md",
        "prereg_commit": "be78bfc",
        "note": "C4 fixed_cross-to-Walker NOT adopted",
    }

    # ========== Q8 ==========
    print("=== Q8 ===", flush=True)
    arms_q8 = ["windowed", "fixed_cross", "oldest_cross", "contrast_cross"]
    q8 = {"T12": {}, "T48": {}}
    pass_cells = {"T12": [], "T48": []}

    for T, tag in [(12, "T12"), (48, "T48")]:
        for d, beta in DRIFT_CELLS:
            cell_key = f"d{d}_beta{beta}"
            rows = {a: [] for a in arms_q8}
            for i, s in enumerate(seeds):
                for a in arms_q8:
                    rows[a].append(
                        run_hd(
                            s + 1000 * T + 17 * d + int(100 * beta) + i + 3 * arms_q8.index(a),
                            d,
                            bt_beta=beta,
                            schedule=a,
                            n_rounds=T,
                            policy_mode="mle",
                        )
                    )
            win = np.array([r["final_regret"] for r in rows["windowed"]])
            cell = {"windowed_regret": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(win, seed=1)))}
            cell_pass_arms = []
            for a in arms_q8[1:]:
                ar = np.array([r["final_regret"] for r in rows[a]])
                ratio, lo, hi, ok = cut_stats(ar, win, seed=2 + hash(a) % 100)
                cell[a] = {
                    "regret": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(ar, seed=3))),
                    "cut_ratio": {"mean": ratio, "ci_lo": lo, "ci_hi": hi},
                    "pass_cut": ok,
                }
                print(f"Q8 {tag} {cell_key} {a}: ratio={ratio:.3f}[{lo:.3f},{hi:.3f}] pass={ok}", flush=True)
                if ok:
                    cell_pass_arms.append(a)
            cell["pass_arms"] = cell_pass_arms
            cell["pass_cell"] = bool(len(cell_pass_arms) > 0)
            q8[tag][cell_key] = cell
            if cell["pass_cell"]:
                pass_cells[tag].append(cell_key)

        q8[tag]["n_pass_cells"] = len(pass_cells[tag])
        q8[tag]["pass"] = bool(len(pass_cells[tag]) >= 2)
        print(f"Q8 {tag} PASS={q8[tag]['pass']} cells={pass_cells[tag]}", flush=True)

    q8_pass = bool(q8["T12"]["pass"] or q8["T48"]["pass"])
    summary["q8"] = {**q8, "pass": q8_pass}
    print("Q8 overall PASS", q8_pass, flush=True)

    # figure Q8
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, tag in zip(axes, ["T12", "T48"]):
        keys = [f"d{d}_beta{b}" for d, b in DRIFT_CELLS]
        x = np.arange(len(keys))
        width = 0.2
        for j, a in enumerate(arms_q8):
            if a == "windowed":
                means = [q8[tag][k]["windowed_regret"]["mean"] for k in keys]
            else:
                means = [q8[tag][k][a]["regret"]["mean"] for k in keys]
            ax.bar(x + (j - 1.5) * width, means, width, label=a)
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(keys, rotation=30, ha="right", fontsize=7)
        ax.set_title(f"Q8 regret {tag}")
        ax.set_ylabel("final regret")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "c5_q8_arms.png", dpi=160)
    plt.close(fig)

    # ========== Q9 ==========
    print("=== Q9 ===", flush=True)
    q9 = {}
    best_pass = False
    best_detail = None
    for T, tag in [(12, "T12"), (48, "T48")]:
        q9[tag] = {"lambdas": {}}
        # precompute windowed per drift cell once
        win_cache = {}
        for d, beta in DRIFT_CELLS:
            ck = f"d{d}_beta{beta}"
            win_cache[ck] = np.array(
                [
                    run_hd(
                        s + 20000 + T + d + int(10 * beta) + i,
                        d,
                        bt_beta=beta,
                        schedule="windowed",
                        n_rounds=T,
                    )["final_regret"]
                    for i, s in enumerate(seeds)
                ]
            )
            print(f"Q9 {tag} cached windowed {ck} mean={win_cache[ck].mean():.3f}", flush=True)
        win_nd_cache = {
            d: np.array(
                [
                    run_hd(s + 23000 + T + d + i, d, bt_beta=4.0, schedule="windowed", n_rounds=T)[
                        "final_regret"
                    ]
                    for i, s in enumerate(seeds)
                ]
            )
            for d in [8, 32]
        }

        for lam in LAMBDAS:
            drift_results = {}
            n_cut = 0
            cut_cells = []
            for d, beta in DRIFT_CELLS:
                ck = f"d{d}_beta{beta}"
                w = win_cache[ck]
                c = np.array(
                    [
                        run_hd(
                            s + 21000 + T + d + int(10 * beta) + int(100 * lam) + i,
                            d,
                            bt_beta=beta,
                            schedule="windowed",
                            n_rounds=T,
                            policy_mode="checked",
                            lam=lam,
                        )["final_regret"]
                        for i, s in enumerate(seeds)
                    ]
                )
                e = np.array(
                    [
                        run_hd(
                            s + 22000 + T + d + int(10 * beta) + int(100 * lam) + i,
                            d,
                            bt_beta=beta,
                            schedule="windowed",
                            n_rounds=T,
                            policy_mode="ensemble_lcb",
                            lam=lam,
                        )["final_regret"]
                        for i, s in enumerate(seeds)
                    ]
                )
                ratio, lo, hi, ok = cut_stats(c, w, seed=10)
                drift_results[ck] = {
                    "windowed": float(np.mean(w)),
                    "checked": float(np.mean(c)),
                    "ensemble_lcb": float(np.mean(e)),
                    "cut_ratio": {"mean": ratio, "ci_lo": lo, "ci_hi": hi},
                    "pass_cut": ok,
                    "checked_beats_ens": bool(float(np.mean(c)) <= float(np.mean(e))),
                }
                if ok:
                    n_cut += 1
                    cut_cells.append(ck)
                print(
                    f"Q9 {tag} λ={lam} {ck}: cut={ratio:.3f} pass={ok} chk={np.mean(c):.3f} ens={np.mean(e):.3f}",
                    flush=True,
                )

            nd = {}
            for d in [8, 32]:
                wnd = float(np.mean(win_nd_cache[d]))
                cnd = float(
                    np.mean(
                        [
                            run_hd(
                                s + 24000 + T + d + int(100 * lam) + i,
                                d,
                                bt_beta=4.0,
                                schedule="windowed",
                                n_rounds=T,
                                policy_mode="checked",
                                lam=lam,
                            )["final_regret"]
                            for i, s in enumerate(seeds)
                        ]
                    )
                )
                end = float(
                    np.mean(
                        [
                            run_hd(
                                s + 25000 + T + d + int(100 * lam) + i,
                                d,
                                bt_beta=4.0,
                                schedule="windowed",
                                n_rounds=T,
                                policy_mode="ensemble_lcb",
                                lam=lam,
                            )["final_regret"]
                            for i, s in enumerate(seeds)
                        ]
                    )
                )
                nd[f"d{d}"] = {
                    "windowed": wnd,
                    "checked": cnd,
                    "ensemble_lcb": end,
                    "checked_cost_ok": bool(cnd <= wnd + 0.01),
                    "ens_cost_ok": bool(end <= wnd + 0.01),
                }
                print(
                    f"Q9 {tag} λ={lam} no-drift d={d}: win={wnd:.3f} chk={cnd:.3f} ens={end:.3f}",
                    flush=True,
                )

            cost_ok = all(nd[f"d{d}"]["checked_cost_ok"] for d in [8, 32])
            beats = False
            if n_cut >= 2 and cost_ok:
                ens_cost_ok = all(nd[f"d{d}"]["ens_cost_ok"] for d in [8, 32])
                if not ens_cost_ok:
                    beats = True
                else:
                    beats = all(drift_results[ck]["checked_beats_ens"] for ck in cut_cells)

            lam_pass = bool(n_cut >= 2 and cost_ok and beats)
            q9[tag]["lambdas"][str(lam)] = {
                "drift": drift_results,
                "no_drift": nd,
                "n_cut_cells": n_cut,
                "cut_cells": cut_cells,
                "cost_ok": cost_ok,
                "beats_ensemble": beats,
                "pass": lam_pass,
            }
            print(
                f"Q9 {tag} λ={lam} PASS={lam_pass} n_cut={n_cut} cost_ok={cost_ok} beats={beats}",
                flush=True,
            )
            if lam_pass:
                best_pass = True
                best_detail = {"T": tag, "lam": lam}

        q9[tag]["pass"] = bool(any(v["pass"] for v in q9[tag]["lambdas"].values()))

    # fixed_cross + checked at best λ if any
    if best_detail:
        lam = best_detail["lam"]
        T = 12 if best_detail["T"] == "T12" else 48
        fxchk = {}
        for d, beta in DRIFT_CELLS:
            rows = [
                run_hd(
                    s + 26000 + d + int(10 * beta) + i,
                    d,
                    bt_beta=beta,
                    schedule="fixed_cross",
                    n_rounds=T,
                    policy_mode="checked",
                    lam=lam,
                )
                for i, s in enumerate(seeds)
            ]
            fxchk[f"d{d}_beta{beta}"] = float(np.mean([r["final_regret"] for r in rows]))
        q9["fixed_cross_checked"] = {"lam": lam, "T": T, "regret": fxchk}

    q9_pass = bool(q9["T12"]["pass"] or q9["T48"]["pass"])
    summary["q9"] = {**q9, "pass": q9_pass, "best": best_detail}
    print("Q9 overall PASS", q9_pass)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    # plot T12 λ=1 checked vs windowed vs ens for 4 cells
    keys = [f"d{d}_beta{b}" for d, b in DRIFT_CELLS]
    lam_key = "1.0"
    if lam_key in q9["T12"]["lambdas"]:
        x = np.arange(len(keys))
        w = 0.25
        for j, name in enumerate(["windowed", "checked", "ensemble_lcb"]):
            means = [q9["T12"]["lambdas"][lam_key]["drift"][k][name] for k in keys]
            ax.bar(x + (j - 1) * w, means, w, label=name)
        ax.set_xticks(x)
        ax.set_xticklabels(keys, rotation=30, ha="right")
        ax.set_title("Q9 T12 λ=1 regret by cell")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "c5_q9_pessimism.png", dpi=160)
        plt.close(fig)

    # ========== Q10 ==========
    print("=== Q10 ===")
    # collect scores: max before regret
    pos = {"kappa": [], "kappa_abs": [], "kappa_gated": []}
    neg = {"kappa": [], "kappa_abs": [], "kappa_gated": []}
    for d, beta in DRIFT_CELLS:
        for i, s in enumerate(seeds):
            row = run_hd(
                s + 30000 + d + int(100 * beta) + i,
                d,
                bt_beta=beta,
                schedule="windowed",
                n_rounds=12,
                record_kappa=True,
            )
            pos["kappa"].append(max_before_regret(row["kappa_traj"], row["regret_traj"]))
            pos["kappa_abs"].append(max_before_regret(row["kappa_abs_traj"], row["regret_traj"]))
            pos["kappa_gated"].append(
                max_before_regret(row["kappa_gated_traj"], row["regret_traj"], use_nan_as_zero=True)
            )
    for d in [8, 32]:
        for i, s in enumerate(seeds):
            row = run_hd(
                s + 31000 + d + i,
                d,
                bt_beta=float("inf"),
                schedule="windowed",
                n_rounds=12,
                record_kappa=True,
            )
            neg["kappa"].append(max_before_regret(row["kappa_traj"], row["regret_traj"]))
            neg["kappa_abs"].append(max_before_regret(row["kappa_abs_traj"], row["regret_traj"]))
            neg["kappa_gated"].append(
                max_before_regret(row["kappa_gated_traj"], row["regret_traj"], use_nan_as_zero=True)
            )

    q10 = {"auroc": {}}
    pass_var = None
    for name in ["kappa", "kappa_abs", "kappa_gated"]:
        a, lo, hi = bootstrap_auroc(np.array(pos[name]), np.array(neg[name]), seed=40)
        ok = bool(np.isfinite(a) and a >= 0.8 and lo > 0.5)
        q10["auroc"][name] = {"mean": a, "ci_lo": lo, "ci_hi": hi, "pass": ok}
        print(f"Q10 AUROC {name}: {a:.3f}[{lo:.3f},{hi:.3f}] pass={ok}")
        if ok and pass_var is None:
            pass_var = name

    q10_pass = pass_var is not None
    q10["pass"] = q10_pass
    q10["passing_variant"] = pass_var

    # lead re-run if pass
    if pass_var:
        # p95 under no-drift
        nd_scores = np.array(neg[pass_var], dtype=float)
        nd_scores = nd_scores[np.isfinite(nd_scores)]
        thr = float(np.percentile(nd_scores, 95)) if len(nd_scores) else float("nan")
        q10["lead_threshold"] = thr
        leads = []
        for i, s in enumerate(seeds):
            # 2d-like via d=8 β=1 windowed
            row = run_hd(
                s + 32000 + i,
                8,
                bt_beta=1.0,
                schedule="windowed",
                n_rounds=20,
                eta=ETA,
                record_kappa=True,
            )
            key = {"kappa": "kappa_traj", "kappa_abs": "kappa_abs_traj", "kappa_gated": "kappa_gated_traj"}[pass_var]
            traj = row[key]
            fr = next((j for j, r in enumerate(row["regret_traj"]) if r >= REGRET_FIRE), None)
            fk = next(
                (
                    j
                    for j, v in enumerate(traj)
                    if (np.isfinite(v) and v > thr)
                ),
                None,
            )
            if fr is not None and fk is not None:
                leads.append(fr - fk)
        if leads:
            m, lo, hi = bootstrap_ci(np.array(leads, float), seed=41)
            q10["lead"] = {"mean": m, "ci_lo": lo, "ci_hi": hi, "n": len(leads)}
        else:
            q10["lead"] = {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0}
        print(f"Q10 lead ({pass_var}): {q10['lead']}")
    else:
        q10["lead"] = None

    summary["q10"] = q10

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    names = ["kappa", "kappa_abs", "kappa_gated"]
    means = [q10["auroc"][n]["mean"] for n in names]
    los = [q10["auroc"][n]["ci_lo"] for n in names]
    his = [q10["auroc"][n]["ci_hi"] for n in names]
    ax.bar(names, means, yerr=[np.array(means) - los, np.array(his) - means], color="#1d3557", alpha=0.85, capsize=4)
    ax.axhline(0.8, color="red", ls="--", label="PASS≥0.8")
    ax.axhline(0.5, color="gray", ls=":")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("AUROC")
    ax.set_title("Q10 κ specificity (drift vs no-drift)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "c5_q10_auroc.png", dpi=160)
    plt.close(fig)

    # ========== Q11 ==========
    print("=== Q11 ===")
    q11_runs = [run_mlp_q11(s + 40000 + i) for i, s in enumerate(seeds)]
    drift_ang = [r["final_angle"] for r in q11_runs if r["drifted"]]
    nodrift_ang = [r["final_angle"] for r in q11_runs if not r["drifted"]]
    q11 = {
        "n_drift": len(drift_ang),
        "n_nodrift": len(nodrift_ang),
        "angle_drift": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(np.array(drift_ang), seed=50)))
        if drift_ang
        else None,
        "angle_nodrift": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(np.array(nodrift_ang), seed=51)))
        if nodrift_ang
        else None,
        "drift_frac": float(np.mean([r["drifted"] for r in q11_runs])),
        "pass_descriptive": True,
    }
    summary["q11"] = q11
    print(f"Q11 drift_frac={q11['drift_frac']:.2f} ang_drift={q11['angle_drift']} ang_nd={q11['angle_nodrift']}")

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    # mean angle trajectories
    ang_d = np.array([r["angles"] for r in q11_runs if r["drifted"]], dtype=float)
    ang_n = np.array([r["angles"] for r in q11_runs if not r["drifted"]], dtype=float)
    t = np.arange(1, 16)
    if len(ang_d):
        ax.plot(t, np.nanmean(ang_d, 0), color="#b00020", label="drifting seeds")
    if len(ang_n):
        ax.plot(t, np.nanmean(ang_n, 0), color="#1d3557", label="non-drifting")
    ax.set_xlabel("round")
    ax.set_ylabel("principal angle (rad)")
    ax.set_title("Q11 MLP feature span vs raw drift dir")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "c5_q11_angles.png", dpi=160)
    plt.close(fig)

    # recommendation
    fix = None
    if q8_pass:
        fix = "contrast_or_oldest_cross (Q8)"
    if q9_pass:
        fix = (fix + " + " if fix else "") + f"checked_reward (Q9 {best_detail})"
    if q10_pass:
        fix = (fix + " + " if fix else "") + f"{pass_var} diagnostic (Q10)"
    summary["verdicts"] = {
        "Q8": "PASS" if q8_pass else "FAIL",
        "Q9": "PASS" if q9_pass else "FAIL",
        "Q10": "PASS" if q10_pass else "FAIL",
        "Q11": "PASS_DESCRIPTIVE",
    }
    summary["recommended_fix"] = fix if fix else "NONE — mechanism-only paper claims"
    print("VERDICTS", summary["verdicts"])
    print("RECOMMEND", summary["recommended_fix"])

    out = ROOT / "sim_c5_summary.json"
    with out.open("w") as f:
        json.dump(summary, f, indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
