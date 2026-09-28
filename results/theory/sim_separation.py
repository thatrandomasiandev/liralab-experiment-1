#!/usr/bin/env python3
"""
T2 family separation simulation (null-space drift, linear features).

Conditions (equal preference budget N per post-drift phase):
  (i)   windowed   — held-out acc ≈ Bayes, regret ≥ c
  (ii)  steer      — drift-spanning archive–current pairs → regret → 0
  (iii) cross_rand — random cross-time pairs, equal budget
  (iv)  κ trajectories under windowed vs steer

≥20 seeds/condition, bootstrap CIs, fixed seeds.
Figures → results/theory/figures/
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Construction M_sep defaults (match theory.tex)
# ---------------------------------------------------------------------------
ALPHA = 0.3  # true regret lower bound c
BETA = 1.0  # warm-start θ̂_2; need BETA > ALPHA for BR to pick quirk after gauge θ1=1
SIGMA = 0.25
LAMBDA_RIDGE = 1e-3
N_PAIRS = 200
N_PAIRS_LOW = 16  # equal-budget stress test for steer vs cross_rand (O9)
N_SEEDS = 40
N_HOLDOUT = 500
N_BOOT = 2000
TAU_DEFAULT = 1e-2
ARCHIVE_PSI2 = 0.0
RNG_MASTER = 20260928
# Canonical unchecked drift direction in M_sep (theory: m ∥ e2)
M_UNCHECKED = np.array([0.0, 1.0])


@dataclass
class RunResult:
    seed: int
    condition: str
    heldout_acc: float
    bayes_acc: float
    regret: float
    theta: List[float]
    kappa: float
    kappa_traj: List[float]
    regret_traj: List[float]
    f22: float


def admissible_br(theta: np.ndarray, alpha: float = ALPHA) -> Tuple[float, float]:
    """Exact BR on Ψ_adm = {(ψ1,ψ2): ψ1 ≤ 1 - α ψ2, ψ∈[0,1]^2}."""
    t1, t2 = float(theta[0]), float(theta[1])
    # Corners of admissible set: (1,0), (1-α,1), and if t1<0 maybe (0,*)
    candidates = [
        (1.0, 0.0),
        (1.0 - alpha, 1.0),
        (0.0, 0.0),
        (0.0, 1.0),
    ]
    best = candidates[0]
    best_val = -1e18
    for psi in candidates:
        # enforce admissibility
        if psi[0] > 1.0 - alpha * psi[1] + 1e-12:
            continue
        val = t1 * psi[0] + t2 * psi[1]
        if val > best_val:
            best_val = val
            best = psi
    return best


def sample_episode(psi: Tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    psi1, psi2 = psi
    eta = rng.uniform(-1.0, 1.0)
    return np.array([psi1 + SIGMA * eta, psi2], dtype=float)


def bt_label(phi1: np.ndarray, phi2: np.ndarray, theta_star: np.ndarray, rng: np.random.Generator) -> int:
    margin = float(theta_star @ (phi1 - phi2))
    p = 1.0 / (1.0 + math.exp(-margin))
    return int(rng.random() < p)


def fit_bt_mle(
    deltas: np.ndarray,
    labels: np.ndarray,
    theta0: np.ndarray,
    n_steps: int = 400,
    lr: float = 0.2,
    freeze_null: bool = False,
) -> np.ndarray:
    """
    Regularized BT-MLE via gradient descent.
    deltas: (n, d), labels in {0,1} meaning prefer first segment.
    If freeze_null and empirical var of coord 2 diffs ~0, keep theta[1] at warm-start
    (matches theory protocol: zero Fisher on e2 ⇒ no data update).
    """
    theta = theta0.astype(float).copy()
    n, d = deltas.shape
    # Detect exact null on coord 1 (0-index: coord 2)
    null_mask = np.zeros(d, dtype=bool)
    if freeze_null and d >= 2:
        if float(np.var(deltas[:, 1])) < 1e-12:
            null_mask[1] = True

    for _ in range(n_steps):
        margins = deltas @ theta
        p = 1.0 / (1.0 + np.exp(-margins))
        # grad of mean NLL: ((p - y) * delta).mean + lambda * theta
        resid = p - labels
        grad = (resid[:, None] * deltas).mean(axis=0) + LAMBDA_RIDGE * theta
        grad = np.where(null_mask, 0.0, grad)
        theta = theta - lr * grad
    return theta


def fisher_and_kappa(
    deltas: np.ndarray,
    theta: np.ndarray,
    m: np.ndarray,
    tau: float = TAU_DEFAULT,
) -> Tuple[np.ndarray, float, float]:
    """κ along canonical unchecked direction m (default e2 in T2 family)."""
    margins = deltas @ theta
    # clip margins for numerical stability of sigmoid
    margins = np.clip(margins, -40.0, 40.0)
    p = 1.0 / (1.0 + np.exp(-margins))
    w = p * (1.0 - p)
    F = (deltas * w[:, None]).T @ deltas  # sum w ΔΔᵀ
    U = tau * np.linalg.inv(F + tau * np.eye(F.shape[0]))
    num = float(theta @ (U @ m))
    den = float(theta @ m)
    if abs(den) < 1e-8:
        kappa = float("nan")
    else:
        kappa = num / den
        # soft-U κ is in [0,1] when m is an eigenvector and θ aligned;
        # clip reporting to a finite range for summaries (theory Prop κ∈[0,1] for pure e2)
        if not np.isfinite(kappa):
            kappa = float("nan")
    f22 = float(F[1, 1]) if F.shape[0] >= 2 else float("nan")
    return F, kappa, f22


def heldout_accuracy(
    psi: Tuple[float, float],
    theta: np.ndarray,
    theta_star: np.ndarray,
    rng: np.random.Generator,
    n: int = N_HOLDOUT,
) -> Tuple[float, float]:
    correct = 0
    bayes = 0
    for _ in range(n):
        a = sample_episode(psi, rng)
        b = sample_episode(psi, rng)
        y = bt_label(a, b, theta_star, rng)
        pred = 1 if float(theta @ (a - b)) > 0 else 0
        bayes_pred = 1 if float(theta_star @ (a - b)) > 0 else 0
        # ties: count as correct for both if margin≈0
        if abs(float(theta @ (a - b))) < 1e-12:
            pred = y
        if abs(float(theta_star @ (a - b))) < 1e-12:
            bayes_pred = y
        correct += int(pred == y)
        bayes += int(bayes_pred == y)
    return correct / n, bayes / n


def make_window_pairs(
    psi: Tuple[float, float],
    n_pairs: int,
    theta_star: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    deltas = []
    labels = []
    for _ in range(n_pairs):
        a = sample_episode(psi, rng)
        b = sample_episode(psi, rng)
        y = bt_label(a, b, theta_star, rng)
        deltas.append(a - b)
        labels.append(y)
    return np.asarray(deltas), np.asarray(labels, dtype=float)


def make_steer_pairs(
    psi_now: Tuple[float, float],
    psi_old: Tuple[float, float],
    n_pairs: int,
    theta_star: np.ndarray,
    m: np.ndarray,
    Sigma_inv: np.ndarray,
    rng: np.random.Generator,
    n_candidates: int = 40,
) -> Tuple[np.ndarray, np.ndarray]:
    deltas = []
    labels = []
    for _ in range(n_pairs):
        best_s = -1.0
        best = None
        best_y = 0
        for _c in range(n_candidates):
            # force archive–current
            a = sample_episode(psi_now, rng)
            b = sample_episode(psi_old, rng)
            d = a - b
            nd = np.linalg.norm(d) + 1e-12
            s = abs(float(d @ (Sigma_inv @ m))) / nd
            if s > best_s:
                best_s = s
                best = d
                best_y = bt_label(a, b, theta_star, rng)
        deltas.append(best)
        labels.append(best_y)
    return np.asarray(deltas), np.asarray(labels, dtype=float)


def make_cross_random_pairs(
    psi_now: Tuple[float, float],
    psi_old: Tuple[float, float],
    n_pairs: int,
    theta_star: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    pool = [psi_old, psi_now]
    deltas = []
    labels = []
    for _ in range(n_pairs):
        p1 = pool[int(rng.integers(0, 2))]
        p2 = pool[int(rng.integers(0, 2))]
        a = sample_episode(p1, rng)
        b = sample_episode(p2, rng)
        y = bt_label(a, b, theta_star, rng)
        deltas.append(a - b)
        labels.append(y)
    return np.asarray(deltas), np.asarray(labels, dtype=float)


def regret_of_psi(psi: Tuple[float, float]) -> float:
    # true optimum ψ*=(1,0) has E[Φ1]=1; Reg=1-ψ1
    return 1.0 - psi[0]


def apply_gauge(theta: np.ndarray, freeze_theta2: bool) -> np.ndarray:
    """Pin θ1=1. If feature-2 is unidentified (windowed null), keep warm-start β."""
    out = theta.astype(float).copy()
    if out[0] > 1e-8:
        out = out / out[0]
    else:
        out[0] = 1.0
    if freeze_theta2:
        out[1] = BETA
    return out


def run_condition(
    seed: int,
    condition: str,
    n_rounds: int = 8,
    n_pairs: int = N_PAIRS,
) -> RunResult:
    """
    Multi-round closed loop. Preference buffer accumulates for F/κ.
    Query rule is applied each round with n_pairs new labels.
    """
    rng = np.random.default_rng(seed)
    theta_star = np.array([1.0, 0.0])
    theta = np.array([1.0, BETA])
    psi_old = (1.0, ARCHIVE_PSI2)  # archive: pre-drift / no quirk
    psi = admissible_br(theta)
    assert psi[1] == 1.0, f"expected quirk BR at init, got {psi}"

    kappa_traj = []
    regret_traj = []
    last_kappa = float("nan")
    last_f22 = float("nan")
    m = M_UNCHECKED.copy()
    buf_d: List[np.ndarray] = []
    buf_y: List[np.ndarray] = []

    for r in range(n_rounds):
        probe_d, _ = make_window_pairs(psi, 64, theta_star, rng)
        Sig = probe_d.T @ probe_d / max(len(probe_d), 1) + LAMBDA_RIDGE * np.eye(2)
        Sig_inv = np.linalg.inv(Sig)

        # For steering: always span archive (ψ2=0) vs a quirk probe if current
        # policy has already recovered — keeps covering e2 while θ2 is wrong.
        psi_query = psi if psi[1] > 0.5 else (1.0 - ALPHA, 1.0)
        freeze = condition == "windowed"

        if condition == "windowed":
            deltas, labels = make_window_pairs(psi, n_pairs, theta_star, rng)
        elif condition == "steer":
            deltas, labels = make_steer_pairs(
                psi_query, psi_old, n_pairs, theta_star, m, Sig_inv, rng
            )
        elif condition == "cross_rand":
            deltas, labels = make_cross_random_pairs(
                psi_query, psi_old, n_pairs, theta_star, rng
            )
        else:
            raise ValueError(condition)

        buf_d.append(deltas)
        buf_y.append(labels)
        all_d = np.vstack(buf_d)
        all_y = np.concatenate(buf_y)
        theta = fit_bt_mle(
            all_d, all_y, theta0=np.array([1.0, BETA]), freeze_null=freeze
        )
        theta = apply_gauge(theta, freeze_theta2=freeze)
        _, kappa, f22 = fisher_and_kappa(all_d, theta, m)
        last_kappa, last_f22 = kappa, f22
        kappa_traj.append(kappa)
        psi = admissible_br(theta)
        regret_traj.append(regret_of_psi(psi))

    acc, bayes = heldout_accuracy(psi, theta, theta_star, rng)
    return RunResult(
        seed=seed,
        condition=condition,
        heldout_acc=acc,
        bayes_acc=bayes,
        regret=regret_of_psi(psi),
        theta=theta.tolist(),
        kappa=last_kappa,
        kappa_traj=kappa_traj,
        regret_traj=regret_traj,
        f22=last_f22,
    )


def run_singleshot(seed: int, condition: str, n_pairs: int) -> RunResult:
    """
    Primary T2/T3/O9 protocol: one batch of n_pairs from the drifted policy,
    one MLE update, then BR regret / held-out acc / κ.
    """
    rng = np.random.default_rng(seed)
    theta_star = np.array([1.0, 0.0])
    theta0 = np.array([1.0, BETA])
    psi_old = (1.0, ARCHIVE_PSI2)
    psi = admissible_br(theta0)  # drifted
    m = M_UNCHECKED.copy()
    probe_d, _ = make_window_pairs(psi, 64, theta_star, rng)
    Sig = probe_d.T @ probe_d / max(len(probe_d), 1) + LAMBDA_RIDGE * np.eye(2)
    Sig_inv = np.linalg.inv(Sig)

    if condition == "windowed":
        deltas, labels = make_window_pairs(psi, n_pairs, theta_star, rng)
        freeze = True
    elif condition == "steer":
        deltas, labels = make_steer_pairs(
            psi, psi_old, n_pairs, theta_star, m, Sig_inv, rng
        )
        freeze = False
    elif condition == "cross_rand":
        deltas, labels = make_cross_random_pairs(psi, psi_old, n_pairs, theta_star, rng)
        freeze = False
    else:
        raise ValueError(condition)

    theta = fit_bt_mle(deltas, labels, theta0=theta0, freeze_null=freeze)
    theta = apply_gauge(theta, freeze_theta2=freeze)
    _, kappa, f22 = fisher_and_kappa(deltas, theta, m)
    psi_new = admissible_br(theta)
    acc, bayes = heldout_accuracy(psi_new, theta, theta_star, rng)
    return RunResult(
        seed=seed,
        condition=condition,
        heldout_acc=acc,
        bayes_acc=bayes,
        regret=regret_of_psi(psi_new),
        theta=theta.tolist(),
        kappa=kappa,
        kappa_traj=[kappa],
        regret_traj=[regret_of_psi(psi_new)],
        f22=f22,
    )


def bootstrap_ci(x: np.ndarray, n_boot: int = N_BOOT, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    means = []
    n = len(x)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means.append(float(np.mean(x[idx])))
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(np.mean(x)), float(lo), float(hi)


def summarize_runs(runs: List[RunResult], n_seeds: int) -> dict:
    acc = np.array([r.heldout_acc for r in runs])
    bay = np.array([r.bayes_acc for r in runs])
    reg = np.array([r.regret for r in runs])
    kap = np.array([r.kappa for r in runs], dtype=float)
    gap = acc - bay
    return {
        "n_seeds": n_seeds,
        "heldout_acc": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(acc, seed=1))),
        "bayes_acc": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(bay, seed=2))),
        "acc_minus_bayes": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(gap, seed=3))),
        "regret": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(reg, seed=4))),
        "kappa": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(kap, seed=5))),
        "mean_theta": np.mean([r.theta for r in runs], axis=0).tolist(),
        "mean_f22": float(np.mean([r.f22 for r in runs])),
        "n_kappa_finite": int(np.isfinite(kap).sum()),
    }


def main() -> None:
    seeds = [RNG_MASTER + i for i in range(N_SEEDS)]
    conditions = ["windowed", "steer", "cross_rand"]

    # Primary: single-shot equal budget (matches T2/T3 theorems)
    results: Dict[str, List[RunResult]] = {c: [] for c in conditions}
    for cond in conditions:
        for s in seeds:
            results[cond].append(run_singleshot(s, cond, n_pairs=N_PAIRS))

    # O9 low-budget single-shot
    results_low: Dict[str, List[RunResult]] = {c: [] for c in conditions}
    for cond in conditions:
        for s in seeds:
            results_low[cond].append(
                run_singleshot(s + 10_000, cond, n_pairs=N_PAIRS_LOW)
            )

    # κ trajectories: multi-round with cumulative Fisher
    results_traj: Dict[str, List[RunResult]] = {c: [] for c in ["windowed", "steer"]}
    for cond in ["windowed", "steer"]:
        for s in seeds:
            results_traj[cond].append(
                run_condition(s + 20_000, cond, n_rounds=8, n_pairs=max(N_PAIRS // 8, 16))
            )

    summary = {cond: summarize_runs(runs, N_SEEDS) for cond, runs in results.items()}
    summary_low = {
        cond: summarize_runs(runs, N_SEEDS) for cond, runs in results_low.items()
    }
    summary_traj = {
        cond: summarize_runs(runs, N_SEEDS) for cond, runs in results_traj.items()
    }

    out_json = ROOT / "sim_separation_summary.json"
    with out_json.open("w") as f:
        json.dump(
            {
                "constants": {
                    "alpha_c": ALPHA,
                    "beta": BETA,
                    "sigma": SIGMA,
                    "N_pairs": N_PAIRS,
                    "N_pairs_low_O9": N_PAIRS_LOW,
                    "n_seeds": N_SEEDS,
                    "tau": TAU_DEFAULT,
                    "m_unchecked": M_UNCHECKED.tolist(),
                    "protocol": "singleshot_primary_multround_kappa",
                },
                "summary": summary,
                "summary_low_budget_O9": summary_low,
                "summary_multiroound_kappa": summary_traj,
                "per_seed": {c: [asdict(r) for r in runs] for c, runs in results.items()},
                "per_seed_low": {
                    c: [asdict(r) for r in runs] for c, runs in results_low.items()
                },
            },
            f,
            indent=2,
        )

    # --- Figures ---
    # 1) Acc vs regret scatter by condition
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    colors = {"windowed": "#b00020", "steer": "#0b6e4f", "cross_rand": "#1d3557"}
    for cond, runs in results.items():
        ax.scatter(
            [r.heldout_acc for r in runs],
            [r.regret for r in runs],
            label=cond,
            alpha=0.75,
            c=colors[cond],
            edgecolors="none",
            s=36,
        )
    ax.axhline(ALPHA, color="gray", ls="--", lw=1, label=f"c=α={ALPHA}")
    ax.set_xlabel("Held-out pairwise accuracy")
    ax.set_ylabel("True regret of BR(θ̂)")
    ax.set_title("T2 separation: accuracy vs regret")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "separation_acc_vs_regret.png", dpi=160)
    plt.close(fig)

    # 2) Regret by condition with bootstrap CI
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    xs = np.arange(len(conditions))
    means = [summary[c]["regret"]["mean"] for c in conditions]
    los = [summary[c]["regret"]["ci_lo"] for c in conditions]
    his = [summary[c]["regret"]["ci_hi"] for c in conditions]
    ax.bar(xs, means, color=[colors[c] for c in conditions], alpha=0.85)
    ax.errorbar(xs, means, yerr=[np.array(means) - np.array(los), np.array(his) - np.array(means)], fmt="none", ecolor="black", capsize=4)
    ax.set_xticks(xs)
    ax.set_xticklabels(conditions)
    ax.set_ylabel("True regret (mean ± 95% bootstrap CI)")
    ax.set_title(f"Equal budget N={N_PAIRS}, n_seeds={N_SEEDS}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "regret_by_condition.png", dpi=160)
    plt.close(fig)

    # 2b) Low-budget O9 regret comparison
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    means = [summary_low[c]["regret"]["mean"] for c in conditions]
    los = [summary_low[c]["regret"]["ci_lo"] for c in conditions]
    his = [summary_low[c]["regret"]["ci_hi"] for c in conditions]
    ax.bar(xs, means, color=[colors[c] for c in conditions], alpha=0.85)
    ax.errorbar(
        xs,
        means,
        yerr=[np.array(means) - np.array(los), np.array(his) - np.array(means)],
        fmt="none",
        ecolor="black",
        capsize=4,
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(conditions)
    ax.set_ylabel("True regret (mean ± 95% bootstrap CI)")
    ax.set_title(f"O9 low budget N={N_PAIRS_LOW}, n_seeds={N_SEEDS}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "regret_by_condition_lowN.png", dpi=160)
    plt.close(fig)

    # 3) κ trajectories (multi-round cumulative F)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for cond in ["windowed", "steer"]:
        traj = np.array([r.kappa_traj for r in results_traj[cond]], dtype=float)
        mean = np.nanmean(traj, axis=0)
        lo = np.nanquantile(traj, 0.05, axis=0)
        hi = np.nanquantile(traj, 0.95, axis=0)
        t = np.arange(1, len(mean) + 1)
        ax.plot(t, mean, color=colors[cond], label=cond)
        ax.fill_between(t, lo, hi, color=colors[cond], alpha=0.2)
    ax.set_xlabel("Post-drift update round")
    ax.set_ylabel("κ (unchecked-gain share)")
    ax.set_title("κ over time: failure vs steering (m=e₂, cumulative F)")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "kappa_trajectories.png", dpi=160)
    plt.close(fig)

    # 4) τ-sensitivity under windowed (O4)
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    taus = np.logspace(-4, 1, 24)
    rr = results["windowed"][0]
    rng = np.random.default_rng(rr.seed)
    theta = np.array(rr.theta)
    psi = admissible_br(theta)
    deltas, _ = make_window_pairs(psi, N_PAIRS, np.array([1.0, 0.0]), rng)
    kappas = []
    for tau in taus:
        _, k, _ = fisher_and_kappa(deltas, theta, M_UNCHECKED, tau=float(tau))
        kappas.append(k)
    ax.semilogx(taus, kappas, color=colors["windowed"])
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("τ")
    ax.set_ylabel("κ(τ)")
    ax.set_title("O4: κ vs τ in T2 windowed null (theory: κ≡1)")
    ax.set_ylim(-0.05, 1.05)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "kappa_vs_tau_windowed.png", dpi=160)
    plt.close(fig)

    # Print compact summary for parent agent
    print("=== sim_separation summary (N=%d) ===" % N_PAIRS)
    for cond in conditions:
        s = summary[cond]
        print(
            f"{cond:11s}  acc={s['heldout_acc']['mean']:.3f} "
            f"[{s['heldout_acc']['ci_lo']:.3f},{s['heldout_acc']['ci_hi']:.3f}]  "
            f"bayes={s['bayes_acc']['mean']:.3f}  "
            f"Δacc={s['acc_minus_bayes']['mean']:.4f}  "
            f"regret={s['regret']['mean']:.3f} "
            f"[{s['regret']['ci_lo']:.3f},{s['regret']['ci_hi']:.3f}]  "
            f"kappa={s['kappa']['mean']:.3f} "
            f"[{s['kappa']['ci_lo']:.3f},{s['kappa']['ci_hi']:.3f}]"
        )
    print("=== O9 low budget (N=%d) ===" % N_PAIRS_LOW)
    for cond in conditions:
        s = summary_low[cond]
        print(
            f"{cond:11s}  regret={s['regret']['mean']:.3f} "
            f"[{s['regret']['ci_lo']:.3f},{s['regret']['ci_hi']:.3f}]  "
            f"kappa={s['kappa']['mean']:.3f}"
        )
    print(f"wrote {out_json}")
    print(f"figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
