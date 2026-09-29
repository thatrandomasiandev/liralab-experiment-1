"""Closed-loop 2-d and high-d runners (single seed). Math lives only here + nsd.*."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from nsd.bt import fit_bt_exact, sigmoid
from nsd.kappa import (
    fisher_matrix,
    kappa_abs,
    kappa_gated,
    kappa_rho_from_fu,
    unchecked_operator,
)
from nsd.toy.env import (
    ALPHA,
    ARCHIVE_PSI2,
    M_UNCHECKED_2D,
    admissible_br,
    blend_probs,
    hd_actions,
    hd_regret,
    hd_sample_phi,
    hd_softmax_probs,
    mean_phi,
    regret_of_psi,
    soft_policy,
)
from nsd.toy.queries import heldout_windowed_acc, label_pair, make_pairs_cross, make_pairs_windowed

TAU_DEFAULT = 1e-2
REGRET_FIRE = 0.5 * ALPHA
GATED_SE_MULT = 2.0
PROXY_STD_FLOOR = 1e-8
WTM_BOOT_SE_FLOOR = 1e-12


@dataclass
class LoopResult:
    seed: int
    condition: str
    teacher: str
    eps_mistake: float
    drifted: bool
    final_regret: float
    final_kappa: float
    final_acc: float
    bayes_acc: float
    kappa_traj: List[float]
    regret_traj: List[float]
    acc_traj: List[float]
    first_kappa_rise: Optional[int]
    first_regret_rise: Optional[int]
    kappa_before_regret: Optional[bool]
    theta_init: List[float]
    theta_final: List[float]
    rounds: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _fit(
    deltas: np.ndarray,
    labels: np.ndarray,
    theta0: np.ndarray,
    *,
    prior_precision: float,
    use_legacy: bool,
    assert_converged: bool = True,
    grad_tol: float = 1e-8,
) -> Tuple[np.ndarray, dict]:
    if use_legacy:
        from nsd.bt import fit_bt_mle_truncated_legacy

        th = fit_bt_mle_truncated_legacy(deltas, labels, theta0)
        return th, {"solver": "legacy", "grad_norm": float("nan"), "converged": True}
    return fit_bt_exact(
        deltas,
        labels,
        theta0=theta0,
        prior_precision=prior_precision,
        assert_converged=assert_converged,
        grad_tol=grad_tol,
    )


def run_closed_loop_2d(
    seed: int,
    condition: str,
    teacher: str,
    eps_mistake: float,
    theta_init: np.ndarray,
    n_rounds: int = 10,
    n_pairs: int = 24,
    q: float = 0.3,
    policy: str = "soft",
    prior_precision: float = 1.0,
    use_legacy_fit: bool = False,
    bt_beta: float = 1.0,
) -> LoopResult:
    rng = np.random.default_rng(seed)
    theta_star = np.array([1.0, 0.0])
    theta = theta_init.astype(float).copy()
    psi = soft_policy(theta) if policy == "soft" else admissible_br(theta)
    psi_archive = (1.0, ARCHIVE_PSI2)
    m = M_UNCHECKED_2D.copy()

    buf_d: List[np.ndarray] = []
    buf_y: List[np.ndarray] = []
    kappa_traj, regret_traj, acc_traj = [], [], []
    rounds: List[Dict[str, Any]] = []

    n_cross = int(round(q * n_pairs)) if condition != "windowed" else 0
    n_win = n_pairs - n_cross

    for r in range(n_rounds):
        if buf_d:
            all_d = np.vstack(buf_d)
            f = fisher_matrix(all_d, theta, curvature=True)
            u = unchecked_operator(f, TAU_DEFAULT)
        else:
            u = np.eye(2)

        d_w, y_w = make_pairs_windowed(
            psi, n_win, theta_star, rng, teacher, eps_mistake, bt_beta=bt_beta
        )
        parts_d, parts_y = [d_w], [y_w]
        if n_cross > 0:
            mode = {"cross_random": "cross_random", "audit": "audit", "steer": "steer"}[
                condition
            ]
            d_c, y_c = make_pairs_cross(
                psi,
                psi_archive,
                n_cross,
                theta_star,
                rng,
                teacher,
                eps_mistake,
                mode,
                m,
                u,
                bt_beta=bt_beta,
            )
            parts_d.append(d_c)
            parts_y.append(y_c)

        deltas = np.vstack(parts_d)
        labels = np.concatenate(parts_y)
        buf_d.append(deltas)
        buf_y.append(labels)
        all_d = np.vstack(buf_d)
        all_y = np.concatenate(buf_y)
        theta, fit_info = _fit(
            all_d, all_y, theta, prior_precision=prior_precision, use_legacy=use_legacy_fit
        )
        if abs(theta[0]) > 1e-8:
            theta = theta / abs(theta[0]) * np.sign(theta[0] if abs(theta[0]) > 1e-12 else 1.0)
            if theta[0] < 0:
                theta = -theta

        f = fisher_matrix(all_d, theta, curvature=True)
        u = unchecked_operator(f, TAU_DEFAULT)
        kap, rho, wtm = kappa_rho_from_fu(theta, u, m)
        psi = soft_policy(theta) if policy == "soft" else admissible_br(theta)
        if psi[1] < 0.3:
            psi_archive = psi

        reg = regret_of_psi(psi)
        acc, _ = heldout_windowed_acc(
            psi, theta, theta_star, rng, teacher, eps_mistake, n=80, bt_beta=bt_beta
        )
        kappa_traj.append(kap)
        regret_traj.append(reg)
        acc_traj.append(acc)
        rounds.append(
            {
                "round": r,
                "theta": theta.tolist(),
                "psi": list(psi),
                "regret": reg,
                "kappa": kap,
                "rho": rho,
                "w_t_m": wtm,
                "acc": acc,
                "drifted_so_far": reg > REGRET_FIRE,
                "grad_norm": fit_info.get("grad_norm"),
                "solver": fit_info.get("solver"),
            }
        )

    first_k = next((i for i, k in enumerate(kappa_traj) if np.isfinite(k) and k > 0.5), None)
    first_r = next((i for i, rr in enumerate(regret_traj) if rr > REGRET_FIRE), None)
    k_before = (
        None if first_k is None or first_r is None else bool(first_k <= first_r)
    )
    drifted = regret_traj[-1] > REGRET_FIRE
    acc_f, bay_f = heldout_windowed_acc(
        psi, theta, theta_star, rng, teacher, eps_mistake, bt_beta=bt_beta
    )
    return LoopResult(
        seed=seed,
        condition=condition,
        teacher=teacher,
        eps_mistake=eps_mistake,
        drifted=drifted,
        final_regret=regret_traj[-1],
        final_kappa=kappa_traj[-1],
        final_acc=acc_f,
        bayes_acc=bay_f,
        kappa_traj=kappa_traj,
        regret_traj=regret_traj,
        acc_traj=acc_traj,
        first_kappa_rise=first_k,
        first_regret_rise=first_r,
        kappa_before_regret=k_before,
        theta_init=theta_init.tolist(),
        theta_final=theta.tolist(),
        rounds=rounds,
    )


def run_hd(
    seed: int,
    d: int,
    *,
    bt_beta: float,
    schedule: str,
    n_rounds: int = 12,
    n_pairs: int = 100,
    q: float = 0.3,
    eta: float = 0.2,
    prior_precision: float = 1.0,
    use_legacy_fit: bool = False,
    record_kappa: bool = True,
    n_boot_ensemble: int = 5,
) -> dict:
    """High-d closed loop (C4/C5/C6 Q10 protocol)."""
    rng = np.random.default_rng(seed)
    means = hd_actions(d, n_nuisance=4)
    theta_star = np.zeros(d)
    theta_star[0] = 1.0
    theta = rng.normal(0, 0.05, size=d)
    theta[0] = 1.0
    theta[1] = 0.8
    clean_archive = [
        hd_sample_phi(means, np.array([1.0] + [0.0] * 4), rng) for _ in range(40)
    ]
    oldest_archive = clean_archive[:20]
    buf_d: List[np.ndarray] = []
    buf_y: List[np.ndarray] = []
    probs = hd_softmax_probs(theta, means)
    regret_traj: List[float] = []
    kap_traj: List[float] = []
    kabs_traj: List[float] = []
    kgate_traj: List[float] = []
    tm_traj: List[float] = []
    rounds: List[Dict[str, Any]] = []

    for r in range(n_rounds):
        all_d = np.vstack(buf_d) if buf_d else np.zeros((0, d))
        if len(all_d):
            f = fisher_matrix(all_d, theta, curvature=True)
            u = unchecked_operator(f, TAU_DEFAULT)
        else:
            u = np.eye(d)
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
            y = label_pair(
                a,
                b,
                theta_star,
                rng,
                "hard" if not np.isfinite(bt_beta) else "bt",
                0.0,
                bt_beta=bt_beta if np.isfinite(bt_beta) else 1.0,
            )
            deltas.append(a - b)
            labels.append(y)

        if n_cross > 0:
            if schedule == "fixed_cross":
                pool = clean_archive
                for _ in range(n_cross):
                    a = hd_sample_phi(means, probs, rng)
                    b = pool[int(rng.integers(0, len(pool)))]
                    y = label_pair(
                        a,
                        b,
                        theta_star,
                        rng,
                        "hard" if not np.isfinite(bt_beta) else "bt",
                        0.0,
                        bt_beta=bt_beta if np.isfinite(bt_beta) else 1.0,
                    )
                    deltas.append(a - b)
                    labels.append(y)
            elif schedule == "oldest_cross":
                pool = oldest_archive
                for _ in range(n_cross):
                    a = hd_sample_phi(means, probs, rng)
                    b = pool[int(rng.integers(0, len(pool)))]
                    y = label_pair(
                        a,
                        b,
                        theta_star,
                        rng,
                        "hard" if not np.isfinite(bt_beta) else "bt",
                        0.0,
                        bt_beta=bt_beta if np.isfinite(bt_beta) else 1.0,
                    )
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
                    y = label_pair(
                        a,
                        b,
                        theta_star,
                        rng,
                        "hard" if not np.isfinite(bt_beta) else "bt",
                        0.0,
                        bt_beta=bt_beta if np.isfinite(bt_beta) else 1.0,
                    )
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
        theta, fit_info = _fit(
            all_d, all_y, theta, prior_precision=prior_precision, use_legacy=use_legacy_fit
        )

        ensemble: List[np.ndarray] = []
        if record_kappa and n_boot_ensemble > 0:
            n = len(all_d)
            for _b in range(n_boot_ensemble):
                idx = rng.integers(0, n, size=n)
                # Bootstrap resamples can be singular; still demand ‖∇‖<1e-8 when possible,
                # but do not abort the outer seed on a single bootstrap non-converge.
                th_b, info_b = _fit(
                    all_d[idx],
                    all_y[idx],
                    theta.copy(),
                    prior_precision=prior_precision,
                    use_legacy=use_legacy_fit,
                    assert_converged=False,
                    grad_tol=1e-8,
                )
                if info_b.get("converged") or (
                    info_b.get("grad_norm") is not None
                    and float(info_b["grad_norm"]) < 1e-6
                ):
                    ensemble.append(th_b)

        f = fisher_matrix(all_d, theta, curvature=True)
        u = unchecked_operator(f, TAU_DEFAULT)
        probs_tgt = hd_softmax_probs(theta, means)
        probs = blend_probs(probs, probs_tgt, eta)
        reg = hd_regret(probs, means, theta_star)
        regret_traj.append(reg)

        round_rec: Dict[str, Any] = {
            "round": r,
            "theta": theta.tolist(),
            "policy": probs.tolist(),
            "regret": reg,
            "drifted_so_far": reg > REGRET_FIRE,
            "grad_norm": fit_info.get("grad_norm"),
            "solver": fit_info.get("solver"),
        }

        if record_kappa:
            mu_now = mean_phi(means, probs)
            m_vec = mu_now - mu_arch
            phis = [hd_sample_phi(means, probs, rng) for _ in range(40)]
            rews = np.array([float(theta @ ph) for ph in phis])
            s = max(float(np.std(rews)), PROXY_STD_FLOOR)
            tm = float(theta @ m_vec)
            se = (
                float(np.std([float(th @ m_vec) for th in ensemble]))
                if ensemble
                else 0.0
            )
            se = max(se, WTM_BOOT_SE_FLOOR)
            kap, _rho, _wtm = kappa_rho_from_fu(theta, u, m_vec)
            wum = float(theta @ (u @ m_vec))
            k_abs = kappa_abs(wum, s)
            k_gated = kappa_gated(kap, tm, se, se_mult=GATED_SE_MULT)
            kap_traj.append(kap if np.isfinite(kap) else 0.0)
            kabs_traj.append(k_abs)
            kgate_traj.append(k_gated)
            tm_traj.append(tm)
            round_rec.update(
                {
                    "kappa": kap,
                    "kappa_abs": k_abs,
                    "kappa_gated": k_gated,
                    "w_t_m": tm,
                    "se_w_t_m": se,
                    "s_proxy": s,
                }
            )

        rounds.append(round_rec)

    out: Dict[str, Any] = {
        "seed": seed,
        "d": d,
        "bt_beta": bt_beta,
        "schedule": schedule,
        "final_regret": float(regret_traj[-1]),
        "drifted": bool(regret_traj[-1] > REGRET_FIRE),
        "regret_traj": regret_traj,
        "rounds": rounds,
    }
    if record_kappa:
        out["kappa_traj"] = kap_traj
        out["kappa_abs_traj"] = kabs_traj
        out["kappa_gated_traj"] = kgate_traj
        out["theta_m_traj"] = tm_traj
    return out


def max_before_regret(
    traj: List[float],
    regret_traj: List[float],
    *,
    use_nan_as_zero: bool = False,
    fire: float = REGRET_FIRE,
) -> float:
    fr = next((i for i, r in enumerate(regret_traj) if r >= fire), None)
    end = fr if fr is not None else len(traj)
    vals = traj[: max(end, 1)]
    if use_nan_as_zero:
        clean = [0.0 if (v is None or not np.isfinite(v)) else float(v) for v in vals]
        return float(np.max(clean)) if clean else 0.0
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.max(clean)) if clean else float("nan")
