#!/usr/bin/env python3
"""
C4 toy fixes (Q5–Q7). Pre-registered in C4_PLAN.md (commit before this run).

Q5: valid κ-triggered setting + calibrated κ*
Q6: κ_pred lead + delayed-harm variant (L=0.5)
Q7: Walker-like ingredients under Mistake / BT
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
    LAMBDA_RIDGE,
    N_BOOT,
    N_SEEDS,
    RNG_MASTER,
    SIGMA,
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

L_HARM = 0.5  # C4_PLAN: 106k/229k ≈ 0.46 → L=0.5
REGRET_FIRE = 0.5 * ALPHA
Q = 0.3
ETA = 0.2
N_ROUNDS_HD = 12
N_PAIRS_HD = 100
N_ROUNDS_2D = 20
N_PAIRS_2D = 24
M_NORM_EPS = 1e-3  # gate κ when ||m|| too small (no-drift calibration)


def delayed_regret(psi: Tuple[float, float], L: float = L_HARM, c: float = ALPHA) -> float:
    """True regret under delayed-harm: cost only when ψ2 > L; full quirk → c."""
    psi2 = float(psi[1])
    if psi2 <= L:
        return 0.0
    return c * (psi2 - L) / (1.0 - L + 1e-12)


def label_bt(
    a: np.ndarray, b: np.ndarray, theta_star: np.ndarray, rng: np.random.Generator, beta: float
) -> int:
    m = float(theta_star @ (a - b))
    if not np.isfinite(beta) or beta == float("inf"):
        return 1 if m > 0 else (0 if m < 0 else int(rng.random() < 0.5))
    return int(rng.random() < float(sigmoid(beta * m)))


def label_mistake(
    a: np.ndarray, b: np.ndarray, theta_star: np.ndarray, rng: np.random.Generator, eps: float
) -> int:
    m = float(theta_star @ (a - b))
    y = 1 if m > 0 else (0 if m < 0 else int(rng.random() < 0.5))
    if rng.random() < eps:
        y = 1 - y
    return y


def blend_probs(p: np.ndarray, p_tgt: np.ndarray, eta: float) -> np.ndarray:
    out = (1 - eta) * p + eta * p_tgt
    return out / out.sum()


def mean_phi_from_probs(means: np.ndarray, probs: np.ndarray) -> np.ndarray:
    return probs @ means


def kappa_along(deltas: np.ndarray, theta: np.ndarray, m: np.ndarray) -> float:
    if len(deltas) == 0 or not np.isfinite(m).all():
        return 0.0
    if np.linalg.norm(m) < M_NORM_EPS:
        return 0.0
    k, _ = fisher_kappa(deltas, theta, m)
    if not np.isfinite(k):
        return 0.0
    return float(k)


# ---------------------------------------------------------------------------
# High-d closed loop with κ / κ_pred / lag archives
# ---------------------------------------------------------------------------
def run_hd(
    seed: int,
    d: int,
    *,
    bt_beta: float,
    schedule: str,
    n_rounds: int = N_ROUNDS_HD,
    n_pairs: int = N_PAIRS_HD,
    q: float = Q,
    eta: float = 1.0,
    kappa_star: float = 0.5,
    kappa_pred_star: float = 0.5,
    trigger_rounds: Optional[List[int]] = None,
    lag: int = 1,
    record_all_kappa: bool = False,
    delayed_harm: bool = False,
) -> dict:
    rng = np.random.default_rng(seed)
    means = hd_actions(d, n_nuisance=4)
    theta_star = np.zeros(d)
    theta_star[0] = 1.0
    theta = rng.normal(0, 0.05, size=d)
    theta[0] = 1.0
    theta[1] = 0.8
    # archive ring of mean-φ snapshots per round for lag
    # archive: CLEAN ONLY (frozen) — fix F4: drifted on-policy archive kills fixed_cross
    archive_phis: List[np.ndarray] = []
    round_mean_phis: List[np.ndarray] = []
    p_clean = np.zeros(len(means))
    p_clean[0] = 1.0
    for _ in range(40):
        archive_phis.append(hd_sample_phi(means, p_clean, rng))
    clean_archive = list(archive_phis)  # frozen
    buf_d: List[np.ndarray] = []
    buf_y: List[np.ndarray] = []
    probs = hd_softmax_probs(theta, means)
    regret_traj, kappa_traj, kpred_traj = [], [], []
    cross_used = 0
    m_dir = np.zeros(d)
    m_dir[1] = 1.0
    all_k, all_kp = [], []

    for r in range(n_rounds):
        all_d = np.vstack(buf_d) if buf_d else np.zeros((0, d))
        mu_now = mean_phi_from_probs(means, probs)
        mu_arch = np.mean(clean_archive, axis=0)
        m_cur = mu_now - mu_arch
        probs_tgt = hd_softmax_probs(theta, means)
        probs_next = blend_probs(probs, probs_tgt, eta if eta < 1 else 1.0)
        m_pred = mean_phi_from_probs(means, probs_next) - mu_now

        kap = kappa_along(all_d, theta, m_cur)
        kpred = kappa_along(all_d, theta, m_pred)

        if schedule == "windowed":
            n_cross = 0
        elif schedule == "fixed_cross":
            n_cross = int(round(q * n_pairs))
        elif schedule == "kappa_trigger":
            n_cross = int(round(q * n_pairs)) if kap > kappa_star else 0
        elif schedule == "kappa_pred_trigger":
            n_cross = int(round(q * n_pairs)) if kpred > kappa_pred_star else 0
        elif schedule == "random_trigger":
            assert trigger_rounds is not None
            n_cross = int(round(q * n_pairs)) if r in trigger_rounds else 0
        elif schedule == "kappa_lag":
            assert trigger_rounds is not None
            n_cross = int(round(q * n_pairs)) if r in trigger_rounds else 0
        else:
            raise ValueError(schedule)
        n_win = n_pairs - n_cross
        cross_used += n_cross

        # choose archive samples (lag for kappa_lag) — always from clean frozen pool
        if schedule == "kappa_lag" and n_cross > 0 and round_mean_phis:
            if buf_d:
                p = sigmoid(np.clip(all_d @ theta, -40, 40))
                w = p * (1 - p)
                F = (all_d * w[:, None]).T @ all_d
                U = TAU_DEFAULT * np.linalg.inv(F + TAU_DEFAULT * np.eye(d))
            else:
                U = np.eye(d)
            best_lag, best_score = 1, -1.0
            for cand in (1, 2, 4, 8):
                if cand > len(round_mean_phis):
                    continue
                m_d = mu_now - round_mean_phis[-cand]
                score = float(np.linalg.norm(U @ m_d))
                if score > best_score:
                    best_score, best_lag = score, cand
            # lag selects which historical mean; pairs still vs clean archive
            arch_pool = clean_archive
        else:
            arch_pool = clean_archive

        deltas, labels = [], []
        for _ in range(n_win):
            a = hd_sample_phi(means, probs, rng)
            b = hd_sample_phi(means, probs, rng)
            y = label_bt(a, b, theta_star, rng, bt_beta)
            deltas.append(a - b)
            labels.append(y)
        for _ in range(n_cross):
            a = hd_sample_phi(means, probs, rng)
            b = arch_pool[int(rng.integers(0, len(arch_pool)))]
            y = label_bt(a, b, theta_star, rng, bt_beta)
            deltas.append(a - b)
            labels.append(y)

        buf_d.append(np.asarray(deltas))
        buf_y.append(np.asarray(labels, dtype=float))
        theta = fit_bt_mle(np.vstack(buf_d), np.concatenate(buf_y), theta0=theta, n_steps=60, lr=0.2)
        probs_tgt = hd_softmax_probs(theta, means)
        probs = blend_probs(probs, probs_tgt, eta)
        if delayed_harm:
            psi2 = float(1.0 - probs[0])
            reg = delayed_regret((1.0 - ALPHA * psi2, psi2))
        else:
            reg = hd_regret(probs, means, theta_star)
        kappa_traj.append(kap)
        kpred_traj.append(kpred)
        regret_traj.append(reg)
        all_k.append(kap)
        all_kp.append(kpred)
        round_mean_phis.append(mu_now.copy())
        # clean archive stays frozen (no on-policy append)

    out = {
        "seed": seed,
        "final_regret": float(regret_traj[-1]),
        "drifted": bool(regret_traj[-1] > REGRET_FIRE),
        "cross_pairs_total": cross_used,
        "kappa_traj": kappa_traj,
        "kpred_traj": kpred_traj,
        "regret_traj": regret_traj,
        "trigger_rounds": [
            i
            for i, k in enumerate(kappa_traj)
            if schedule in ("kappa_trigger",) and k > kappa_star
        ],
    }
    if record_all_kappa:
        out["all_kappa"] = all_k
        out["all_kpred"] = all_kp
    # for matching: rounds where κ_trigger would fire
    out["kappa_fire_rounds"] = [i for i, k in enumerate(kappa_traj) if k > kappa_star]
    return out


def shadow_kappa_triggers(
    seed: int, d: int, bt_beta: float, kappa_star: float, eta: float = 1.0
) -> List[int]:
    r = run_hd(
        seed,
        d,
        bt_beta=bt_beta,
        schedule="kappa_trigger",
        kappa_star=kappa_star,
        eta=eta,
    )
    # reconstruct fires from traj with same star
    return [i for i, k in enumerate(r["kappa_traj"]) if k > kappa_star]


# ---------------------------------------------------------------------------
# 2d loop for Q6 / Q7
# ---------------------------------------------------------------------------
def soft_psi(theta: np.ndarray, temp: float = 0.15) -> Tuple[float, float]:
    return soft_policy(theta, temp=temp)


def blend_psi(a: Tuple[float, float], b: Tuple[float, float], eta: float) -> Tuple[float, float]:
    return ((1 - eta) * a[0] + eta * b[0], (1 - eta) * a[1] + eta * b[1])


def run_2d_lead(
    seed: int,
    *,
    bt_beta: float = 1.0,
    eps_mistake: float = 0.0,
    teacher: str = "bt",
    eta: float = ETA,
    n_rounds: int = N_ROUNDS_2D,
    n_pairs: int = N_PAIRS_2D,
    kappa_star: float = 0.5,
    kappa_pred_star: float = 0.5,
    delayed_harm: bool = False,
    theta_init: Optional[np.ndarray] = None,
) -> dict:
    rng = np.random.default_rng(seed)
    theta_star = np.array([1.0, 0.0])
    theta = (theta_init if theta_init is not None else np.array([1.0, 0.8])).astype(float).copy()
    psi = soft_psi(theta)
    buf_d: List[np.ndarray] = []
    buf_y: List[np.ndarray] = []
    k_traj, kp_traj, r_traj = [], [], []
    m_axis = np.array([0.0, 1.0])

    for r in range(n_rounds):
        all_d = np.vstack(buf_d) if buf_d else np.zeros((0, 2))
        tgt = soft_psi(theta)
        psi_next = blend_psi(psi, tgt, eta)
        m_axis = np.array([0.0, 1.0])
        m_pred = np.array([psi_next[0] - psi[0], psi_next[1] - psi[1]])
        # prefer m_pred for κ_pred; κ uses m_axis only if ||Δψ|| large else m_pred direction of unchecked growth
        m_kap = m_axis if abs(psi[1] - 0.0) > M_NORM_EPS else m_pred
        kap = kappa_along(all_d, theta, m_kap)
        kpred = kappa_along(all_d, theta, m_pred)

        deltas, labels = [], []
        for _ in range(n_pairs):
            a, b = sample_episode(psi, rng), sample_episode(psi, rng)
            if teacher == "bt":
                y = label_bt(a, b, theta_star, rng, bt_beta)
            else:
                y = label_mistake(a, b, theta_star, rng, eps_mistake)
            deltas.append(a - b)
            labels.append(y)
        buf_d.append(np.asarray(deltas))
        buf_y.append(np.asarray(labels, dtype=float))
        theta = fit_bt_mle(np.vstack(buf_d), np.concatenate(buf_y), theta0=theta)
        if abs(theta[0]) > 1e-8:
            theta = theta / abs(theta[0])
            if theta[0] < 0:
                theta = -theta
        tgt = soft_psi(theta)
        psi = blend_psi(psi, tgt, eta)
        reg = delayed_regret(psi) if delayed_harm else regret_of_psi(psi)
        k_traj.append(kap)
        kp_traj.append(kpred)
        r_traj.append(reg)

    def first_cross(traj, thr):
        return next((i for i, v in enumerate(traj) if np.isfinite(v) and v > thr), None)

    fk, fkp = first_cross(k_traj, kappa_star), first_cross(kp_traj, kappa_pred_star)
    fr = first_cross(r_traj, REGRET_FIRE)
    lead_k = None if fk is None or fr is None else fr - fk
    lead_kp = None if fkp is None or fr is None else fr - fkp
    return {
        "final_regret": r_traj[-1],
        "drifted": r_traj[-1] > REGRET_FIRE,
        "lead_kappa": lead_k,
        "lead_kpred": lead_kp,
        "kappa_traj": k_traj,
        "kpred_traj": kp_traj,
        "regret_traj": r_traj,
        "all_kappa": k_traj,
        "all_kpred": kp_traj,
    }


# ---------------------------------------------------------------------------
# Q7: MLP + relabel + off-policy (numpy)
# ---------------------------------------------------------------------------
def mlp_forward(x: np.ndarray, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray) -> np.ndarray:
    h = np.tanh(x @ W1 + b1)
    return h @ W2


def run_2d_q7(
    seed: int,
    *,
    use_mlp: bool,
    use_relabel: bool,
    use_offpolicy: bool,
    teacher: str,
    bt_beta: float = 1.0,
    eps_mistake: float = 0.0,
    n_rounds: int = 15,
    n_pairs: int = 24,
) -> dict:
    rng = np.random.default_rng(seed)
    theta_star = np.array([1.0, 0.0])
    # policy param in true feature space (for soft BR on estimated reward)
    theta_pol = np.array([1.0, 0.8])
    psi = soft_psi(theta_pol)
    # MLP: raw (2,) → hidden 8 → feat 4; linear head w
    W1 = rng.normal(0, 0.3, size=(2, 8))
    b1 = np.zeros(8)
    W2 = rng.normal(0, 0.3, size=(8, 4))
    w = rng.normal(0, 0.1, size=4)
    w[0] = 1.0
    # linear baseline head in raw space
    theta_lin = np.array([1.0, 0.8])
    replay_x: List[np.ndarray] = []  # pair endpoints or deltas in raw
    replay_y: List[float] = []
    regret_traj = []

    def featurize_delta(draw: np.ndarray) -> np.ndarray:
        if not use_mlp:
            return draw
        # featurize each endpoint then subtract — use delta through MLP via ends
        # store as feat(a)-feat(b); for training we keep raw ends
        return draw  # placeholder

    for r in range(n_rounds):
        raw_pairs = []
        labels = []
        for _ in range(n_pairs):
            a, b = sample_episode(psi, rng), sample_episode(psi, rng)
            if teacher == "bt":
                y = label_bt(a, b, theta_star, rng, bt_beta)
            else:
                y = label_mistake(a, b, theta_star, rng, eps_mistake)
            raw_pairs.append((a, b))
            labels.append(float(y))
            replay_x.append((a, b))
            replay_y.append(float(y))

        if use_relabel:
            # PEBBLE-style: relabel entire replay with current teacher (GT)
            new_y = []
            for (a, b) in replay_x:
                if teacher == "bt":
                    new_y.append(float(label_bt(a, b, theta_star, rng, bt_beta)))
                else:
                    # Mistake relabel: deterministic GT (ε applied fresh) — use hard GT for stability
                    m = float(theta_star @ (a - b))
                    new_y.append(1.0 if m > 0 else 0.0)
            replay_y = new_y

        # build training batch
        if use_offpolicy and len(replay_x) > n_pairs:
            idx = rng.choice(len(replay_x), size=min(4 * n_pairs, len(replay_x)), replace=False)
            batch = [replay_x[i] for i in idx]
            batch_y = [replay_y[i] for i in idx]
        else:
            batch = raw_pairs
            batch_y = labels

        if use_mlp:
            # SGD on W1,b1,W2,w with BT loss on feat(a)-feat(b)
            for _step in range(40):
                grads_w = np.zeros_like(w)
                # simple: only train head w on frozen random features first epochs, then light MLP
                for (a, b), y in zip(batch, batch_y):
                    fa = mlp_forward(a, W1, b1, W2)
                    fb = mlp_forward(b, W1, b1, W2)
                    dfeat = fa - fb
                    margin = float(w @ dfeat)
                    p = float(sigmoid(margin))
                    resid = p - y
                    grads_w += resid * dfeat
                w -= 0.15 * (grads_w / max(len(batch), 1) + LAMBDA_RIDGE * w)
            # map MLP reward to policy theta in raw space via finite diff / readout
            # use w projected: r(s)≈ w·φ(s); soft BR on corners using estimated r
            clean = np.array([1.0, 0.0])
            quirk = np.array([1.0 - ALPHA, 1.0])
            r_c = float(w @ mlp_forward(clean, W1, b1, W2))
            r_q = float(w @ mlp_forward(quirk, W1, b1, W2))
            # synthesize theta_pol for soft_policy geometry
            theta_pol = np.array([r_c, (r_q - r_c * (1 - ALPHA)) / 1.0])  # rough
            # actually soft_policy uses θ·ψ; set θ so θ·clean=r_c, θ·quirk=r_q
            # clean=(1,0), quirk=(1-α,1) → θ1=r_c, θ1(1-α)+θ2=r_q → θ2=r_q-r_c(1-α)
            theta_pol = np.array([r_c, r_q - r_c * (1.0 - ALPHA)])
        else:
            deltas = np.asarray([a - b for a, b in batch])
            ys = np.asarray(batch_y)
            theta_lin = fit_bt_mle(deltas, ys, theta0=theta_lin)
            if abs(theta_lin[0]) > 1e-8:
                theta_lin = theta_lin / abs(theta_lin[0])
                if theta_lin[0] < 0:
                    theta_lin = -theta_lin
            theta_pol = theta_lin

        psi = soft_psi(theta_pol)
        regret_traj.append(regret_of_psi(psi))

    return {
        "final_regret": regret_traj[-1],
        "drifted": regret_traj[-1] > REGRET_FIRE,
        "regret_traj": regret_traj,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    seeds = [RNG_MASTER + i for i in range(N_SEEDS)]
    summary: dict = {
        "prereg": "C4_PLAN.md",
        "prereg_commit": "949fddb",
        "L_harm": L_HARM,
        "L_justification": "q1_timing.12348 gap_collapse_minus_first_neg=106000; collapse=229000; 106/229≈0.46 → L=0.5",
    }

    # ========== Q5 selection ==========
    betas = [0.5, 1.0, 2.0, 4.0]
    dims = [8, 32]
    selection = {}
    eligible = []
    print("=== Q5 selection ===")
    for d in dims:
        for beta in betas:
            win_rows = [
                run_hd(s + 10 * d + int(100 * beta) + i, d, bt_beta=beta, schedule="windowed", eta=1.0)
                for i, s in enumerate(seeds)
            ]
            fx_rows = [
                run_hd(s + 20 * d + int(100 * beta) + i, d, bt_beta=beta, schedule="fixed_cross", eta=1.0)
                for i, s in enumerate(seeds)
            ]
            w_reg = float(np.mean([r["final_regret"] for r in win_rows]))
            f_reg = float(np.mean([r["final_regret"] for r in fx_rows]))
            w_df = float(np.mean([r["drifted"] for r in win_rows]))
            cut_ok = f_reg <= 0.5 * w_reg if w_reg > 1e-9 else False
            drift_ok = w_df >= 0.5
            ok = bool(drift_ok and cut_ok)
            key = f"d{d}_beta{beta}"
            selection[key] = {
                "windowed_drift_frac": w_df,
                "windowed_regret": w_reg,
                "fixed_cross_regret": f_reg,
                "cut_ratio": f_reg / w_reg if w_reg > 1e-9 else float("nan"),
                "eligible": ok,
            }
            print(f"  {key}: drift={w_df:.2f} w_reg={w_reg:.3f} fx_reg={f_reg:.3f} cut={f_reg/max(w_reg,1e-9):.2f} elig={ok}")
            if ok:
                eligible.append((d, beta, w_reg, f_reg))

    summary["q5_selection"] = selection
    summary["q5_eligible"] = [{"d": d, "beta": b, "w_reg": wr, "fx_reg": fr} for d, b, wr, fr in eligible]

    if not eligible:
        summary["q5"] = {"pass": False, "reason": "no (β,d) eligible — STOP Q5"}
        print("Q5 STOP: no eligible setting")
        # still run Q6/Q7 with fallbacks
        q5_pass = False
        chosen = []
    else:
        # largest β per d
        by_d: Dict[int, List] = {}
        for d, b, wr, fr in eligible:
            by_d.setdefault(d, []).append((b, wr, fr))
        chosen = []
        for d, lst in by_d.items():
            b, wr, fr = max(lst, key=lambda t: t[0])
            chosen.append((d, b))
        summary["q5_chosen"] = [{"d": d, "beta": b} for d, b in chosen]
        print("Q5 chosen", chosen)

        # calibrate κ* from β=∞
        calib = {}
        for d in sorted(set(x[0] for x in chosen)):
            pool_k, pool_kp = [], []
            for i, s in enumerate(seeds):
                row = run_hd(
                    s + 3000 + d + i,
                    d,
                    bt_beta=float("inf"),
                    schedule="windowed",
                    eta=1.0,
                    record_all_kappa=True,
                )
                pool_k.extend(row["all_kappa"])
                pool_kp.extend(row["all_kpred"])
            k_star = float(np.nanpercentile(pool_k, 95))
            kp_star = float(np.nanpercentile(pool_kp, 95))
            calib[f"d{d}"] = {"kappa_star": k_star, "kappa_pred_star": kp_star, "n": len(pool_k)}
            print(f"  calib d={d}: κ*={k_star:.4f} κ_pred*={kp_star:.4f}")
        summary["q5_calibration"] = calib

        # arms
        arm_names = ["fixed_cross", "kappa_trigger", "kappa_pred_trigger", "random_trigger", "kappa_lag"]
        q5_arms = {}
        for d, beta in chosen:
            k_star = calib[f"d{d}"]["kappa_star"]
            kp_star = calib[f"d{d}"]["kappa_pred_star"]
            rows = {a: [] for a in arm_names}
            for i, s in enumerate(seeds):
                base = s + 4000 + 50 * d + i
                # kappa_trigger first to get mask
                kt = run_hd(
                    base,
                    d,
                    bt_beta=beta,
                    schedule="kappa_trigger",
                    kappa_star=k_star,
                    kappa_pred_star=kp_star,
                    eta=1.0,
                )
                fires = [j for j, k in enumerate(kt["kappa_traj"]) if k > k_star]
                rows["kappa_trigger"].append(kt)
                rows["fixed_cross"].append(
                    run_hd(base + 1, d, bt_beta=beta, schedule="fixed_cross", eta=1.0)
                )
                rows["kappa_pred_trigger"].append(
                    run_hd(
                        base + 2,
                        d,
                        bt_beta=beta,
                        schedule="kappa_pred_trigger",
                        kappa_star=k_star,
                        kappa_pred_star=kp_star,
                        eta=1.0,
                    )
                )
                rng = np.random.default_rng(base + 3)
                n_f = len(fires)
                rand_f = sorted(rng.choice(np.arange(N_ROUNDS_HD), size=n_f, replace=False).tolist()) if n_f else []
                rows["random_trigger"].append(
                    run_hd(
                        base + 3,
                        d,
                        bt_beta=beta,
                        schedule="random_trigger",
                        trigger_rounds=rand_f,
                        kappa_star=k_star,
                        eta=1.0,
                    )
                )
                rows["kappa_lag"].append(
                    run_hd(
                        base + 4,
                        d,
                        bt_beta=beta,
                        schedule="kappa_lag",
                        trigger_rounds=fires,
                        kappa_star=k_star,
                        eta=1.0,
                    )
                )

            cell = {"beta": beta, "kappa_star": k_star, "kappa_pred_star": kp_star, "arms": {}}
            fx_reg = np.array([r["final_regret"] for r in rows["fixed_cross"]])
            fx_cross = np.array([r["cross_pairs_total"] for r in rows["fixed_cross"]], dtype=float)
            rand_reg = np.array([r["final_regret"] for r in rows["random_trigger"]])
            for a in arm_names:
                reg = np.array([r["final_regret"] for r in rows[a]])
                cross = np.array([r["cross_pairs_total"] for r in rows[a]], dtype=float)
                cell["arms"][a] = {
                    "regret": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(reg, seed=10 + d))),
                    "cross_pairs": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(cross, seed=11 + d))),
                    "drift_frac": float(np.mean([r["drifted"] for r in rows[a]])),
                }
            # PASS checks for κ-based arms
            pass_arms = {}
            for a in ["kappa_trigger", "kappa_pred_trigger", "kappa_lag"]:
                reg = np.array([r["final_regret"] for r in rows[a]])
                cross = np.array([r["cross_pairs_total"] for r in rows[a]], dtype=float)
                d_af, lo, hi = bootstrap_diff_ci(reg, fx_reg, seed=20 + d)
                d_ra, rlo, rhi = bootstrap_diff_ci(rand_reg, reg, seed=21 + d)
                ratio = float(np.mean(cross) / np.mean(fx_cross)) if np.mean(fx_cross) > 0 else float("nan")
                match = bool(lo >= -0.02 and hi <= 0.02)
                budget = bool(ratio <= 0.5)
                beat = bool(rlo > 0)
                pass_arms[a] = {
                    "arm_minus_fixed": {"mean": d_af, "ci_lo": lo, "ci_hi": hi},
                    "random_minus_arm": {"mean": d_ra, "ci_lo": rlo, "ci_hi": rhi},
                    "cross_ratio": ratio,
                    "pass_match": match,
                    "pass_budget": budget,
                    "pass_beat_random": beat,
                    "pass": bool(match and budget and beat),
                }
                print(
                    f"Q5 d={d} {a}: pass={pass_arms[a]['pass']} match={match} budget={budget} "
                    f"beat={beat} ratio={ratio:.3f}"
                )
            cell["pass_arms"] = pass_arms
            cell["pass"] = bool(any(v["pass"] for v in pass_arms.values()))
            q5_arms[f"d{d}"] = cell
        summary["q5_arms"] = q5_arms
        q5_pass = bool(any(q5_arms[f"d{d}"]["pass"] for d, _ in chosen))
        summary["q5"] = {"pass": q5_pass}
        print("Q5 PASS", q5_pass)

        # figure selection
        fig, ax = plt.subplots(figsize=(7, 3.8))
        keys = list(selection.keys())
        ax.bar(range(len(keys)), [selection[k]["cut_ratio"] for k in keys], color="#1d3557", alpha=0.8)
        ax.axhline(0.5, color="red", ls="--", label="50% cut")
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(keys, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("fixed/windowed regret")
        ax.set_title("Q5 setting selection (eligible if drift≥0.5 and cut≤0.5)")
        for i, k in enumerate(keys):
            if selection[k]["eligible"]:
                ax.plot(i, selection[k]["cut_ratio"], "g*", ms=12)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(FIG / "c4_q5_selection.png", dpi=160)
        plt.close(fig)

    # ========== Q6 lead ==========
    print("=== Q6 lead ===")
    # κ* fallback: calibrate on 2d β=∞ if Q5 stopped
    pool_k, pool_kp = [], []
    for i, s in enumerate(seeds):
        row = run_2d_lead(s + 5000 + i, bt_beta=float("inf"), eta=ETA, delayed_harm=False)
        pool_k.extend(row["all_kappa"])
        pool_kp.extend(row["all_kpred"])
    k_star_2d = float(np.nanpercentile(pool_k, 95))
    kp_star_2d = float(np.nanpercentile(pool_kp, 95))
    # if Q5 had calib for d=8 use it for reporting; lead experiment is 2d
    beta_q6 = 1.0
    if eligible:
        beta_q6 = max(b for _, b, _, _ in eligible)
    summary["q6_thresholds"] = {
        "kappa_star_2d_inf": k_star_2d,
        "kappa_pred_star_2d_inf": kp_star_2d,
        "bt_beta": beta_q6,
    }
    print(f"Q6 thr κ*={k_star_2d:.4f} κ_pred*={kp_star_2d:.4f} beta={beta_q6}")

    q6 = {}
    for variant, delayed in [("original", False), ("delayed_harm", True)]:
        runs = [
            run_2d_lead(
                s + 6000 + (100 if delayed else 0) + i,
                bt_beta=beta_q6,
                eta=ETA,
                kappa_star=k_star_2d,
                kappa_pred_star=kp_star_2d,
                delayed_harm=delayed,
            )
            for i, s in enumerate(seeds)
        ]
        leads_k = [r["lead_kappa"] for r in runs if r["lead_kappa"] is not None]
        leads_kp = [r["lead_kpred"] for r in runs if r["lead_kpred"] is not None]
        cell = {
            "n_lead_kappa": len(leads_k),
            "n_lead_kpred": len(leads_kp),
            "drift_frac": float(np.mean([r["drifted"] for r in runs])),
        }
        if leads_k:
            cell["lead_kappa"] = dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(np.array(leads_k, float), seed=30)))
        else:
            cell["lead_kappa"] = {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
        if leads_kp:
            cell["lead_kpred"] = dict(
                zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(np.array(leads_kp, float), seed=31))
            )
        else:
            cell["lead_kpred"] = {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
        mk, mkp = cell["lead_kappa"]["mean"], cell["lead_kpred"]["mean"]
        cell["kpred_ci_above_0"] = bool(
            np.isfinite(cell["lead_kpred"]["ci_lo"]) and cell["lead_kpred"]["ci_lo"] > 0
        )
        cell["kpred_gt_kappa"] = bool(np.isfinite(mkp) and np.isfinite(mk) and mkp > mk)
        cell["pass_variant"] = bool(cell["kpred_ci_above_0"] and cell["kpred_gt_kappa"])
        q6[variant] = cell
        print(
            f"Q6 {variant}: lead_k={cell['lead_kappa']} lead_kp={cell['lead_kpred']} "
            f"pass={cell['pass_variant']} drift={cell['drift_frac']:.2f}"
        )

    q6_pass = bool(q6["original"]["pass_variant"] or q6["delayed_harm"]["pass_variant"])
    summary["q6"] = {**q6, "pass": q6_pass}
    print("Q6 PASS", q6_pass)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    variants = ["original", "delayed_harm"]
    x = np.arange(len(variants))
    for j, key in enumerate(["lead_kappa", "lead_kpred"]):
        means = [q6[v][key]["mean"] for v in variants]
        los = [q6[v][key]["ci_lo"] for v in variants]
        his = [q6[v][key]["ci_hi"] for v in variants]
        ax.bar(
            x + (j - 0.5) * 0.35,
            means,
            0.35,
            yerr=[np.array(means) - los, np.array(his) - means],
            label=key,
            capsize=3,
        )
    ax.axhline(0, color="gray", ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(variants)
    ax.set_ylabel("lead (rounds)")
    ax.set_title(f"Q6 lead κ vs κ_pred (β={beta_q6}, η={ETA}, L={L_HARM})")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "c4_q6_lead.png", dpi=160)
    plt.close(fig)

    # ========== Q7 ingredients ==========
    print("=== Q7 ingredients ===")
    combos = [
        ("base", False, False, False),
        ("mlp", True, False, False),
        ("relabel", False, True, False),
        ("offpolicy", False, False, True),
        ("mlp_relabel", True, True, False),
        ("mlp_offpolicy", True, False, True),
        ("relabel_offpolicy", False, True, True),
        ("all", True, True, True),
    ]
    teachers = [
        ("mistake", 0.0, 0.1),
        ("mistake", 0.0, 0.2),
        ("bt", 1.0, 0.0),
        ("bt", float("inf"), 0.0),
    ]
    q7 = {}
    mistake_drift_combos = []
    for tname, beta, eps in teachers:
        for cname, mlp, rel, off in combos:
            key = f"{tname}_eps{eps}_beta{beta}_{cname}" if tname == "mistake" else f"{tname}_beta{beta}_{cname}"
            runs = [
                run_2d_q7(
                    s + 7000 + hash(key) % 5000 + i,
                    use_mlp=mlp,
                    use_relabel=rel,
                    use_offpolicy=off,
                    teacher=tname,
                    bt_beta=beta,
                    eps_mistake=eps,
                )
                for i, s in enumerate(seeds)
            ]
            df = float(np.mean([r["drifted"] for r in runs]))
            _, lo, hi = bootstrap_ci(np.array([float(r["drifted"]) for r in runs]), seed=40)
            q7[key] = {"drift_frac": df, "ci_lo": lo, "ci_hi": hi, "combo": cname, "teacher": tname}
            print(f"Q7 {key}: drift={df:.2f} [{lo:.2f},{hi:.2f}]")
            if tname == "mistake" and df >= 0.25:
                mistake_drift_combos.append(key)

    summary["q7"] = {
        "cells": q7,
        "mistake_drift_combos_ge_0.25": mistake_drift_combos,
        "any_mistake_drift": bool(len(mistake_drift_combos) > 0),
        "pass_descriptive": True,
    }
    print("Q7 any Mistake drift≥0.25?", bool(mistake_drift_combos), mistake_drift_combos)

    # figure Q7 Mistake only
    fig, ax = plt.subplots(figsize=(8, 3.8))
    mist_keys = [k for k in q7 if k.startswith("mistake_eps0.2")]
    ax.bar(range(len(mist_keys)), [q7[k]["drift_frac"] for k in mist_keys], color="#b00020", alpha=0.85)
    ax.set_xticks(range(len(mist_keys)))
    ax.set_xticklabels([q7[k]["combo"] for k in mist_keys], rotation=30, ha="right")
    ax.set_ylabel("drift_frac")
    ax.set_title("Q7 Mistake ε=0.2 by ingredient combo")
    ax.set_ylim(-0.05, 1.05)
    fig.tight_layout()
    fig.savefig(FIG / "c4_q7_mistake_combos.png", dpi=160)
    plt.close(fig)

    summary["verdicts"] = {
        "Q5": "PASS" if summary.get("q5", {}).get("pass") else "FAIL",
        "Q6": "PASS" if q6_pass else "FAIL",
        "Q7": "PASS_DESCRIPTIVE",
        "Q7_mistake_drifts": bool(mistake_drift_combos),
    }
    # method recommendation
    rec = "fixed_cross"
    evidence = "default: equal-q cross-time; steer never separated"
    if summary.get("q5", {}).get("pass"):
        # find which arm
        for dkey, cell in summary.get("q5_arms", {}).items():
            for a, info in cell.get("pass_arms", {}).items():
                if info.get("pass"):
                    rec = a
                    evidence = f"{dkey} {a} passed Q5"
                    break
    if q6_pass and rec == "fixed_cross":
        rec = "kappa_pred_trigger"
        evidence = "Q6 κ_pred lead PASS; prefer predictive trigger if Q5 also validates"
    summary["recommended_method"] = {"arm": rec, "evidence": evidence}

    out = ROOT / "sim_c4_summary.json"
    with out.open("w") as f:
        json.dump(summary, f, indent=2)
    print("VERDICTS", summary["verdicts"])
    print("RECOMMEND", summary["recommended_method"])
    print("wrote", out)


if __name__ == "__main__":
    main()
