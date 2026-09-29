"""
Independent C6 Q10 reimplementation (C5_PLAN + C6_AUDIT_PLAN definitions only).

No imports from nsd/ or results/theory/sim_*.py.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

ALPHA = 0.3
REGRET_FIRE = 0.5 * ALPHA
TAU_DEFAULT = 1e-2
RNG_MASTER = 20260928
N_SEEDS = 40
N_BOOT = 2000
N_PAIRS = 100
ETA = 0.2
Q = 0.3
DRIFT_CELLS = [(8, 0.5), (8, 1.0), (32, 0.5), (32, 1.0)]


def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def bootstrap_ci(x: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> Tuple[float, float, float]:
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
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(np.mean(x)), float(lo), float(hi)


def fit_bt_exact(
    deltas: np.ndarray,
    labels: np.ndarray,
    theta0: np.ndarray | None = None,
    prior_precision: float = 1.0,
    grad_tol: float = 1e-8,
    max_iter: int = 200,
) -> Tuple[np.ndarray, dict]:
    """C6_AUDIT_PLAN: sum NLL + ½ π₀‖θ‖², L-BFGS-B."""
    deltas = np.asarray(deltas, dtype=float)
    labels = np.asarray(labels, dtype=float)
    d = deltas.shape[1]
    if theta0 is None:
        theta0 = np.zeros(d)
    x0 = theta0.astype(float).copy()

    def nll_grad(th: np.ndarray) -> Tuple[float, np.ndarray]:
        m = deltas @ th
        p = sigmoid(m)
        loss = float(np.sum(np.log1p(np.exp(m)) - labels * m) + 0.5 * prior_precision * np.dot(th, th))
        g = deltas.T @ (p - labels) + prior_precision * th
        return loss, g

    def fun(th):
        return nll_grad(th)[0]

    def jac(th):
        return nll_grad(th)[1]

    C = 1.0 / prior_precision
    lr = LogisticRegression(
        fit_intercept=False,
        penalty="l2",
        C=C,
        solver="lbfgs",
        max_iter=max_iter,
        tol=grad_tol,
        warm_start=True,
    )
    lr.fit(deltas, labels)
    th = lr.coef_.reshape(-1)
    _, g = nll_grad(th)
    gn = float(np.linalg.norm(g))
    meta = {"grad_norm": gn, "success": True, "n_iter": int(lr.n_iter_[0])}
    if gn >= 1e-6:
        # Fallback polish if sklearn stops early on ill-conditioned batches
        res = minimize(fun, th, jac=jac, method="L-BFGS-B", options={"maxiter": max_iter, "gtol": grad_tol})
        th = res.x
        _, g = nll_grad(th)
        gn = float(np.linalg.norm(g))
        meta = {"grad_norm": gn, "success": bool(res.success), "n_iter": int(res.nit)}
    if gn >= 1e-4:
        raise RuntimeError(f"fit_bt_exact did not converge: ||grad||={gn}")
    return th, meta


def hd_actions(d: int, alpha: float = ALPHA, n_nuisance: int = 4) -> np.ndarray:
    n_a = 1 + n_nuisance
    means = np.zeros((n_a, d))
    means[0, 0] = 1.0
    for j in range(1, n_a):
        means[j, 0] = 1.0 - alpha
        means[j, j] = 1.0
    return means


def hd_softmax_probs(theta: np.ndarray, means: np.ndarray, temp: float = 0.2) -> np.ndarray:
    logits = means @ theta / temp
    logits = logits - logits.max()
    p = np.exp(logits)
    return p / p.sum()


def hd_sample_phi(
    means: np.ndarray, probs: np.ndarray, rng: np.random.Generator, noise: float = 0.15
) -> np.ndarray:
    a = int(rng.choice(len(probs), p=probs))
    return means[a] + noise * rng.normal(size=means.shape[1])


def hd_regret(probs: np.ndarray, means: np.ndarray, theta_star: np.ndarray) -> float:
    true_vals = means @ theta_star
    best = float(true_vals.max())
    return best - float(probs @ true_vals)


def compute_U(deltas: np.ndarray, theta: np.ndarray, d: int, tau: float = TAU_DEFAULT) -> np.ndarray:
    if len(deltas) == 0:
        return np.eye(d)
    p = sigmoid(np.clip(deltas @ theta, -40, 40))
    w = p * (1 - p)
    F = (deltas * w[:, None]).T @ deltas
    return tau * np.linalg.inv(F + tau * np.eye(d))


def label_bt(a, b, theta_star, rng, beta):
    m = float(theta_star @ (a - b))
    if not np.isfinite(beta) or beta == float("inf"):
        return 1 if m > 0 else (0 if m < 0 else int(rng.random() < 0.5))
    return int(rng.random() < float(sigmoid(beta * m)))


def blend_probs(p, p_tgt, eta):
    out = (1 - eta) * p + eta * p_tgt
    return out / out.sum()


def mean_phi(means, probs):
    return probs @ means


@dataclass
class RunRow:
    seed: int
    d: int
    bt_beta: float
    regret_traj: List[float]
    kappa_traj: List[float]
    kappa_abs_traj: List[float]
    kappa_gated_traj: List[float]
    theta_m_traj: List[float]
    theta_traj: List[np.ndarray]
    estimate_drift_rounds: List[bool]


def run_hd(
    seed: int,
    d: int,
    *,
    bt_beta: float,
    n_rounds: int = 12,
    n_pairs: int = N_PAIRS,
    q: float = 0.0,
    eta: float = ETA,
    record_kappa: bool = True,
) -> RunRow:
    rng = np.random.default_rng(seed)
    means = hd_actions(d, n_nuisance=4)
    theta_star = np.zeros(d)
    theta_star[0] = 1.0
    theta = rng.normal(0, 0.05, size=d)
    theta[0] = 1.0
    theta[1] = 0.8
    clean_archive = [hd_sample_phi(means, np.array([1.0] + [0.0] * 4), rng) for _ in range(40)]
    buf_d: List[np.ndarray] = []
    buf_y: List[np.ndarray] = []
    probs = hd_softmax_probs(theta, means)
    regret_traj: List[float] = []
    kap_traj, kabs_traj, kgate_traj, tm_traj = [], [], [], []
    theta_traj: List[np.ndarray] = []
    est_drift: List[bool] = []
    mu_arch = np.mean(clean_archive, axis=0)

    for _r in range(n_rounds):
        n_cross = int(round(q * n_pairs))
        n_win = n_pairs - n_cross
        deltas, labels = [], []
        for _ in range(n_win):
            a = hd_sample_phi(means, probs, rng)
            b = hd_sample_phi(means, probs, rng)
            y = label_bt(a, b, theta_star, rng, bt_beta)
            deltas.append(a - b)
            labels.append(y)

        buf_d.append(np.asarray(deltas))
        buf_y.append(np.asarray(labels, dtype=float))
        all_d = np.vstack(buf_d)
        all_y = np.concatenate(buf_y)
        theta, _ = fit_bt_exact(all_d, all_y, theta0=theta)
        theta_traj.append(theta.copy())

        ensemble = []
        n = len(all_d)
        for _b in range(5):
            idx = rng.integers(0, n, size=n)
            th_b, _ = fit_bt_exact(all_d[idx], all_y[idx], theta0=theta.copy())
            ensemble.append(th_b)

        U = compute_U(all_d, theta, d)
        probs_tgt = hd_softmax_probs(theta, means)
        probs = blend_probs(probs, probs_tgt, eta)
        reg = hd_regret(probs, means, theta_star)
        regret_traj.append(reg)

        mu_now = mean_phi(means, probs)
        m_vec = mu_now - mu_arch
        tm = float(theta @ m_vec)
        # Estimate-based drift flag (proxy threshold from MATH_WORKED / theory cheat sheet)
        est_drift.append(bool(theta[1] > ALPHA * theta[0] + 1e-9))

        if record_kappa:
            phis = [hd_sample_phi(means, probs, rng) for _ in range(40)]
            rews = np.array([float(theta @ ph) for ph in phis])
            s = float(np.std(rews))
            if s < 1e-8:
                s = 1e-8
            se = float(np.std([float(th @ m_vec) for th in ensemble])) if ensemble else 0.0
            se = max(se, 1e-6)
            kap_num = float(theta @ (U @ m_vec))
            kap = kap_num / tm if abs(tm) > 1e-8 else float("nan")
            k_abs = kap_num / s
            k_gated = kap if (tm > 2 * se and np.isfinite(kap)) else float("nan")
            kap_traj.append(kap if np.isfinite(kap) else 0.0)
            kabs_traj.append(k_abs)
            kgate_traj.append(k_gated)
            tm_traj.append(tm)

    return RunRow(
        seed=seed,
        d=d,
        bt_beta=bt_beta,
        regret_traj=regret_traj,
        kappa_traj=kap_traj,
        kappa_abs_traj=kabs_traj,
        kappa_gated_traj=kgate_traj,
        theta_m_traj=tm_traj,
        theta_traj=theta_traj,
        estimate_drift_rounds=est_drift,
    )


def max_before_regret(traj, regret_traj, *, strict: bool = False, use_nan_as_zero: bool = False):
    fr = next((i for i, r in enumerate(regret_traj) if r >= REGRET_FIRE), None)
    if strict:
        end = fr if fr is not None else len(traj)
    else:
        end = fr if fr is not None else len(traj)
    vals = traj[: max(end, 1)]
    if strict and fr is not None:
        vals = traj[:fr] if fr > 0 else []
    if use_nan_as_zero:
        clean = [0.0 if (v is None or not np.isfinite(v)) else float(v) for v in vals]
        return float(np.max(clean)) if clean else 0.0
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.max(clean)) if clean else float("nan")


def max_strictly_before_regret(traj, regret_traj, use_nan_as_zero: bool = False):
    fr = next((i for i, r in enumerate(regret_traj) if r >= REGRET_FIRE), None)
    if fr is None:
        idx_end = len(traj)
    else:
        idx_end = fr
    vals = traj[:idx_end]
    if use_nan_as_zero:
        clean = [0.0 if (v is None or not np.isfinite(v)) else float(v) for v in vals]
        return float(np.max(clean)) if clean else 0.0
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.max(clean)) if clean else float("nan")


def auroc_scores(pos: np.ndarray, neg: np.ndarray) -> float:
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = 0.0
    total = len(pos) * len(neg)
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / total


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


def true_regret_label(row: RunRow) -> int:
    return int(any(r >= REGRET_FIRE for r in row.regret_traj))


def estimate_drift_label(row: RunRow) -> int:
    return int(any(row.estimate_drift_rounds))


def score_from_row(row: RunRow, key: str, *, strict_before: bool, use_nan_as_zero: bool = False) -> float:
    traj = {
        "kappa": row.kappa_traj,
        "kappa_abs": row.kappa_abs_traj,
        "kappa_gated": row.kappa_gated_traj,
    }[key]
    if strict_before:
        return max_strictly_before_regret(traj, row.regret_traj, use_nan_as_zero=use_nan_as_zero)
    return max_before_regret(traj, row.regret_traj, use_nan_as_zero=use_nan_as_zero)


def run_q10_protocol():
    seeds = [RNG_MASTER + i for i in range(N_SEEDS)]
    rows: List[RunRow] = []
    for d, beta in DRIFT_CELLS:
        for i, s in enumerate(seeds):
            rows.append(
                run_hd(s + 30000 + d + int(100 * beta) + i, d, bt_beta=beta, record_kappa=True)
            )
    for d in [8, 32]:
        for i, s in enumerate(seeds):
            rows.append(run_hd(s + 31000 + d + i, d, bt_beta=float("inf"), record_kappa=True))

    return seeds, rows


def collect_c6_original_scores(rows: List[RunRow], seeds: List[int]):
    pos = {k: [] for k in ("kappa", "kappa_abs", "kappa_gated")}
    neg = {k: [] for k in ("kappa", "kappa_abs", "kappa_gated")}
    for d, beta in DRIFT_CELLS:
        for i, s in enumerate(seeds):
            seed = s + 30000 + d + int(100 * beta) + i
            row = next(r for r in rows if r.seed == seed)
            for k in pos:
                pos[k].append(score_from_row(row, k, strict_before=False, use_nan_as_zero=(k == "kappa_gated")))
    for d in [8, 32]:
        for i, s in enumerate(seeds):
            seed = s + 31000 + d + i
            row = next(r for r in rows if r.seed == seed)
            for k in neg:
                neg[k].append(score_from_row(row, k, strict_before=False, use_nan_as_zero=(k == "kappa_gated")))
    return pos, neg


def auroc_by_label(rows: List[RunRow], label_fn, key: str, strict_before: bool, use_nan_as_zero: bool):
    scores = []
    labels = []
    for row in rows:
        scores.append(score_from_row(row, key, strict_before=strict_before, use_nan_as_zero=use_nan_as_zero))
        labels.append(label_fn(row))
    pos = np.array([s for s, y in zip(scores, labels) if y == 1], float)
    neg = np.array([s for s, y in zip(scores, labels) if y == 0], float)
    return bootstrap_auroc(pos, neg, seed=40)


def main():
    out_dir = Path(__file__).resolve().parent
    seeds, rows = run_q10_protocol()
    pos, neg = collect_c6_original_scores(rows, seeds)

    results = {"reference_c6_r7": {}, "variants": {}, "walker_smoke": {}}

    for name in ("kappa", "kappa_abs", "kappa_gated"):
        a, lo, hi = bootstrap_auroc(np.array(pos[name]), np.array(neg[name]), seed=40)
        results["reference_c6_r7"][name] = {
            "auroc": a,
            "ci_lo": lo,
            "ci_hi": hi,
            "pass_c5_bar": bool(np.isfinite(a) and a >= 0.8 and lo > 0.5),
        }

    traj_attr = {"kappa": "kappa_traj", "kappa_abs": "kappa_abs_traj", "kappa_gated": "kappa_gated_traj"}
    results["variants"]["c6_cell_posneg_strict_before_true_regret"] = {}

    # strict before with original cell pos/neg (C6 protocol, timing variant)
    for name in ("kappa", "kappa_abs", "kappa_gated"):
        sp, sn = [], []
        attr = traj_attr[name]
        for d, beta in DRIFT_CELLS:
            for i, s in enumerate(seeds):
                seed = s + 30000 + d + int(100 * beta) + i
                row = next(r for r in rows if r.seed == seed)
                sp.append(
                    max_strictly_before_regret(
                        getattr(row, attr),
                        row.regret_traj,
                        use_nan_as_zero=(name == "kappa_gated"),
                    )
                )
        for d in [8, 32]:
            for i, s in enumerate(seeds):
                seed = s + 31000 + d + i
                row = next(r for r in rows if r.seed == seed)
                sn.append(
                    max_strictly_before_regret(
                        getattr(row, attr),
                        row.regret_traj,
                        use_nan_as_zero=(name == "kappa_gated"),
                    )
                )
        a, lo, hi = bootstrap_auroc(np.array(sp), np.array(sn), seed=40)
        results["variants"]["c6_cell_posneg_strict_before_true_regret"][name] = {
            "auroc": a,
            "ci_lo": lo,
            "ci_hi": hi,
        }

    for name in ("kappa", "kappa_abs", "kappa_gated"):
        for strict in (False, True):
            tag = "true_regret_per_seed_" + ("strict_before" if strict else "max_before")
            a, lo, hi = auroc_by_label(
                rows,
                true_regret_label,
                name,
                strict_before=strict,
                use_nan_as_zero=(name == "kappa_gated"),
            )
            results["variants"].setdefault(tag, {})[name] = {"auroc": a, "ci_lo": lo, "ci_hi": hi}

    for name in ("kappa", "kappa_abs", "kappa_gated"):
        for strict in (False, True):
            tag = "estimate_drift_per_seed_" + ("strict_before" if strict else "max_before")
            a, lo, hi = auroc_by_label(
                rows,
                estimate_drift_label,
                name,
                strict_before=strict,
                use_nan_as_zero=(name == "kappa_gated"),
            )
            results["variants"].setdefault(tag, {})[name] = {"auroc": a, "ci_lo": lo, "ci_hi": hi}

    def _json_default(o):
        if isinstance(o, float) and not np.isfinite(o):
            return None
        raise TypeError

    diag = {
        "n_rows": len(rows),
        "n_true_regret_positive": sum(true_regret_label(r) for r in rows),
        "n_estimate_drift_positive": sum(estimate_drift_label(r) for r in rows),
    }
    results["diagnostics"] = diag
    (out_dir / "replication_results.json").write_text(
        json.dumps(results, indent=2, default=_json_default) + "\n"
    )
    print(json.dumps(results["reference_c6_r7"], indent=2))


if __name__ == "__main__":
    main()
