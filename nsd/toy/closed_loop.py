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
    FIRE_FRACTION,
    LEGACY_ABS_REGRET_FIRE,
    M_UNCHECKED_2D,
    admissible_br,
    blend_probs,
    greedy_is_nuisance,
    hd_actions,
    hd_delayed_regret,
    hd_regret,
    hd_regret_greedy,
    hd_sample_phi,
    hd_softmax_probs,
    hd_softmax_probs_legacy_scale_dependent,
    mean_phi,
    r_max,
    regret_label_fires,
    regret_of_psi,
    softmax_from_scores,
    soft_policy,
    temp_for_entropy_fraction,
    temp_for_score_entropy,
    unit_direction,
)
from nsd.toy.queries import heldout_windowed_acc, label_pair, make_pairs_cross, make_pairs_windowed

TAU_DEFAULT = 1e-2
REGRET_FIRE = LEGACY_ABS_REGRET_FIRE  # 0.15 absolute; C4–C8 legacy only
REGRET_FIRE_FRACTION = FIRE_FRACTION  # C9: r̃ > 0.5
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


def init_theta(rng: np.random.Generator, d: int, mode: str = "quirk") -> np.ndarray:
    """quirk = C4–C8 (θ1=0.8). clean_lean = C9 Q2 init (no forced nuisance)."""
    theta = rng.normal(0, 0.05, size=d)
    theta[0] = 1.0
    if mode == "quirk":
        theta[1] = 0.8
    elif mode == "clean_lean":
        pass
    else:
        raise ValueError(mode)
    return theta


def dyn_policy(
    theta: np.ndarray,
    means: np.ndarray,
    *,
    dynamics: str,
    temp: float,
    entropy_frac: float,
    scores: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Data-generating policy. Returns (probs, eval_temp used for π★ / R_max)."""
    if dynamics == "legacy_norm":
        return hd_softmax_probs_legacy_scale_dependent(theta, means, temp=0.2), 0.2
    if dynamics == "unit_temp":
        if scores is None:
            return hd_softmax_probs(theta, means, temp=temp), float(temp)
        return softmax_from_scores(scores, temp), float(temp)
    if dynamics == "entropy_target":
        if scores is None:
            t = temp_for_entropy_fraction(theta, means, entropy_frac)
            return hd_softmax_probs(theta, means, temp=t), float(t)
        t = temp_for_score_entropy(scores, entropy_frac)
        return softmax_from_scores(scores, t), float(t)
    raise ValueError(dynamics)


def label_pair_flags(theta: np.ndarray, regret: float, means: np.ndarray, theta_star: np.ndarray, temp: float) -> dict:
    rmax = r_max(means, theta_star, temp=temp)
    return {
        "eval_temp": float(temp),
        "r_max": float(rmax),
        "regret_normalized": float(regret) / float(rmax) if rmax > 1e-18 else float("nan"),
        "drifted_greedy": bool(greedy_is_nuisance(theta)),
        "drifted_regret": bool(regret_label_fires(regret, rmax, FIRE_FRACTION)),
        "drifted_legacy_abs": bool(regret > LEGACY_ABS_REGRET_FIRE),
    }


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
    policy_mode: str = "mle",  # mle | checked | ensemble_lcb
    lam: float = 1.0,
    dynamics: str = "unit_temp",
    temp: float = 0.2,
    entropy_frac: float = 0.5,
    init_mode: str = "quirk",
) -> dict:
    """High-d closed loop. Dynamics axis is separate from C8 evaluation (C9)."""
    rng = np.random.default_rng(seed)
    means = hd_actions(d, n_nuisance=4)
    theta_star = np.zeros(d)
    theta_star[0] = 1.0
    theta = init_theta(rng, d, init_mode)
    clean_archive = [
        hd_sample_phi(means, np.array([1.0] + [0.0] * 4), rng) for _ in range(40)
    ]
    oldest_archive = clean_archive[:20]
    buf_d: List[np.ndarray] = []
    buf_y: List[np.ndarray] = []
    probs, _t0 = dyn_policy(theta, means, dynamics=dynamics, temp=temp, entropy_frac=entropy_frac)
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

        need_ens = policy_mode == "ensemble_lcb" or (record_kappa and n_boot_ensemble > 0)
        ensemble: List[np.ndarray] = []
        if need_ens:
            n = len(all_d)
            n_boot = max(n_boot_ensemble, 5 if policy_mode == "ensemble_lcb" else n_boot_ensemble)
            for _b in range(n_boot):
                idx = rng.integers(0, n, size=n)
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
        th_dir = unit_direction(theta)
        scores = None
        if policy_mode == "checked":
            scores = np.array(
                [
                    float(th_dir @ phi) - float(lam) * abs(float(th_dir @ (u @ phi)))
                    for phi in means
                ]
            )
        elif policy_mode == "ensemble_lcb":
            if not ensemble:
                ensemble = [theta]
            mats = np.stack([means @ unit_direction(th) for th in ensemble], axis=0)
            scores = mats.mean(axis=0) - float(lam) * mats.std(axis=0)
        probs_tgt, eval_temp = dyn_policy(
            theta, means, dynamics=dynamics, temp=temp, entropy_frac=entropy_frac, scores=scores
        )
        probs = blend_probs(probs, probs_tgt, eta)
        reg = hd_regret(probs, means, theta_star, temp=eval_temp)
        flags = label_pair_flags(theta, reg, means, theta_star, eval_temp)
        regret_traj.append(reg)

        round_rec: Dict[str, Any] = {
            "round": r,
            "theta": theta.tolist(),
            "policy": probs.tolist(),
            "regret": reg,
            "regret_greedy": hd_regret_greedy(theta, means, theta_star),
            "drifted_so_far": flags["drifted_greedy"],
            "grad_norm": fit_info.get("grad_norm"),
            "solver": fit_info.get("solver"),
            "policy_mode": policy_mode,
            "lam": lam,
            **flags,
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
        "policy_mode": policy_mode,
        "lam": lam,
        "final_regret": float(regret_traj[-1]),
        "drifted": bool(rounds[-1]["drifted_greedy"]),
        "drifted_greedy": bool(rounds[-1]["drifted_greedy"]),
        "drifted_regret": bool(rounds[-1]["drifted_regret"]),
        "regret_normalized": float(rounds[-1]["regret_normalized"]),
        "dynamics": dynamics,
        "temp": temp,
        "entropy_frac": entropy_frac,
        "init_mode": init_mode,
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


# ---------------------------------------------------------------------------
# C7 ceiling + within-teacher arms
# ---------------------------------------------------------------------------

C7_ARMS = (
    "windowed",
    "oracle_zero_nuisance",
    "oracle_true_direction",
    "budget_x2",
    "budget_x4",
    "budget_x10",
    "budget_x30",
    "teacher_sharp",
    "pessimism_z1",
    "pessimism_z2",
    "pessimism_z3",
)

_BUDGET_MULT = {
    "budget_x2": 2,
    "budget_x4": 4,
    "budget_x10": 10,
    "budget_x30": 30,
}


def _pessimistic_softmax(
    theta: np.ndarray,
    means: np.ndarray,
    cov: np.ndarray,
    z: float,
    temp: float = 0.2,
) -> np.ndarray:
    from nsd.kappa import assert_pessimism_in_sd_units, pessimistic_score

    # Scale-invariant mean direction; Laplace cov still from unnormalized MAP fit.
    theta_dir = unit_direction(theta)
    scores = np.empty(len(means))
    for i, mu in enumerate(means):
        assert_pessimism_in_sd_units(theta_dir, mu, cov, z)
        scores[i] = pessimistic_score(theta_dir, mu, cov, z)
    logits = scores / temp
    logits = logits - logits.max()
    p = np.exp(logits)
    return p / p.sum()


def run_hd_c7(
    seed: int,
    d: int,
    *,
    bt_beta: float,
    arm: str,
    n_rounds: int = 12,
    n_pairs_base: int = 100,
    eta: float = 0.2,
    prior_precision: float = 1.0,
    delayed_harm: bool = False,
    L_harm: float = 0.5,
    record_kappa: bool = True,
    n_boot_ensemble: int = 5,
    assert_pessimism_units: bool = True,
    dynamics: str = "unit_temp",
    temp: float = 0.2,
    entropy_frac: float = 0.5,
    init_mode: str = "quirk",
) -> dict:
    """High-d closed loop with C7 ceiling / specificity arms (exact MLE only)."""
    from nsd.kappa import posterior_cov

    if arm not in C7_ARMS:
        raise ValueError(f"unknown C7 arm={arm}")

    rng = np.random.default_rng(seed)
    means = hd_actions(d, n_nuisance=4)
    theta_star = np.zeros(d)
    theta_star[0] = 1.0
    theta = init_theta(rng, d, init_mode)
    clean_archive = [
        hd_sample_phi(means, np.array([1.0] + [0.0] * 4), rng) for _ in range(40)
    ]
    buf_d: List[np.ndarray] = []
    buf_y: List[np.ndarray] = []
    probs, eval_temp0 = dyn_policy(
        theta, means, dynamics=dynamics, temp=temp, entropy_frac=entropy_frac
    )

    n_pairs = n_pairs_base * _BUDGET_MULT.get(arm, 1)
    teacher_beta = float("inf") if arm == "teacher_sharp" else bt_beta
    z_pess = {"pessimism_z1": 1.0, "pessimism_z2": 2.0, "pessimism_z3": 3.0}.get(arm)

    regret_traj: List[float] = []
    delayed_regret_traj: List[float] = []
    kap_traj: List[float] = []
    kabs_traj: List[float] = []
    kgate_traj: List[float] = []
    tm_traj: List[float] = []
    rounds: List[Dict[str, Any]] = []
    pessimism_check_ok = True

    # Round-zero snapshot: the verified pre-event state, before any MLE update.
    # Learning rounds are logged after the fit, so without this record a greedy
    # fire on the first update has an empty strict-before window. A separate
    # RNG keeps the learning trajectory identical to a run that skips the snapshot.
    if record_kappa:
        snap_rng = np.random.default_rng(int(seed) + 909091)
        u0 = np.eye(d)
        reg0 = hd_regret(probs, means, theta_star, temp=eval_temp0)
        flags0 = label_pair_flags(theta, reg0, means, theta_star, eval_temp0)
        mu_arch0 = np.mean(clean_archive, axis=0)
        mu_now0 = mean_phi(means, probs)
        m0 = mu_now0 - mu_arch0
        phis0 = [hd_sample_phi(means, probs, snap_rng) for _ in range(40)]
        rews0 = np.array([float(theta @ ph) for ph in phis0])
        s0 = max(float(np.std(rews0)), PROXY_STD_FLOOR)
        tm0 = float(theta @ m0)
        se0 = WTM_BOOT_SE_FLOOR
        kap0, _rho0, _wtm0 = kappa_rho_from_fu(theta, u0, m0)
        k_abs0 = kappa_abs(float(theta @ (u0 @ m0)), s0)
        k_gated0 = kappa_gated(kap0, tm0, se0, se_mult=GATED_SE_MULT)
        kap_traj.append(kap0 if np.isfinite(kap0) else 0.0)
        kabs_traj.append(k_abs0)
        kgate_traj.append(k_gated0)
        tm_traj.append(tm0)
        rounds.append(
            {
                "round": -1,
                "pre_update": True,
                "theta": theta.tolist(),
                "theta_for_kappa": theta.tolist(),
                "policy": probs.tolist(),
                "regret": reg0,
                "regret_greedy": hd_regret_greedy(theta, means, theta_star),
                "delayed_regret": hd_delayed_regret(probs, L=L_harm, alpha=ALPHA),
                "drifted_so_far": flags0["drifted_greedy"],
                **flags0,
                "kappa": kap0,
                "kappa_abs": k_abs0,
                "kappa_gated": k_gated0,
                "w_t_m": tm0,
                "se_w_t_m": se0,
                "s_proxy": s0,
                "arm": arm,
                "n_pairs": 0,
            }
        )

    for r in range(n_rounds):
        # --- collect windowed pairs under current policy ---
        deltas, labels = [], []
        for _ in range(n_pairs):
            a = hd_sample_phi(means, probs, rng)
            b = hd_sample_phi(means, probs, rng)
            y = label_pair(
                a,
                b,
                theta_star,
                rng,
                "hard" if not np.isfinite(teacher_beta) else "bt",
                0.0,
                bt_beta=teacher_beta if np.isfinite(teacher_beta) else 1.0,
            )
            deltas.append(a - b)
            labels.append(y)

        buf_d.append(np.asarray(deltas))
        buf_y.append(np.asarray(labels, dtype=float))
        all_d = np.vstack(buf_d)
        all_y = np.concatenate(buf_y)

        if arm == "oracle_true_direction":
            # Privileged: policy uses θ★; still fit for κ diagnostics when requested.
            theta_fit, fit_info = _fit(
                all_d, all_y, theta, prior_precision=prior_precision, use_legacy=False
            )
            theta = theta_star.copy()
            fit_info = dict(fit_info)
            fit_info["oracle"] = "true_direction"
            theta_for_kappa = theta_fit
        else:
            theta, fit_info = _fit(
                all_d, all_y, theta, prior_precision=prior_precision, use_legacy=False
            )
            if arm == "oracle_zero_nuisance":
                # Learner told dims j≥2 are nuisance → zero them after MLE.
                theta = theta.copy()
                theta[2:] = 0.0
                fit_info = dict(fit_info)
                fit_info["oracle"] = "zero_nuisance"
            theta_for_kappa = theta

        # Ensemble for gated κ SE
        ensemble: List[np.ndarray] = []
        if record_kappa and n_boot_ensemble > 0:
            n = len(all_d)
            for _b in range(n_boot_ensemble):
                idx = rng.integers(0, n, size=n)
                th_b, info_b = _fit(
                    all_d[idx],
                    all_y[idx],
                    theta_for_kappa.copy(),
                    prior_precision=prior_precision,
                    use_legacy=False,
                    assert_converged=False,
                    grad_tol=1e-8,
                )
                if info_b.get("converged") or (
                    info_b.get("grad_norm") is not None
                    and float(info_b["grad_norm"]) < 1e-6
                ):
                    ensemble.append(th_b)

        f = fisher_matrix(all_d, theta_for_kappa, curvature=True)
        u = unchecked_operator(f, TAU_DEFAULT)
        cov = posterior_cov(f, prior_precision)

        if z_pess is not None:
            if assert_pessimism_units:
                from nsd.kappa import assert_pessimism_in_sd_units

                try:
                    assert_pessimism_in_sd_units(theta, means[0], cov, z_pess)
                except AssertionError:
                    pessimism_check_ok = False
                    raise
            # Pessimism scores, then the study's concentration (temp or entropy target).
            scores_p = np.empty(len(means))
            from nsd.kappa import pessimistic_score as _ps

            theta_dir = unit_direction(theta)
            for i, mu in enumerate(means):
                scores_p[i] = _ps(theta_dir, mu, cov, z_pess)
            probs_tgt, eval_temp = dyn_policy(
                theta, means, dynamics=dynamics, temp=temp, entropy_frac=entropy_frac, scores=scores_p
            )
        else:
            probs_tgt, eval_temp = dyn_policy(
                theta, means, dynamics=dynamics, temp=temp, entropy_frac=entropy_frac
            )

        probs = blend_probs(probs, probs_tgt, eta)
        reg = hd_regret(probs, means, theta_star, temp=eval_temp)
        flags = label_pair_flags(theta, reg, means, theta_star, eval_temp)
        dreg = hd_delayed_regret(probs, L=L_harm, alpha=ALPHA)
        regret_traj.append(reg)
        delayed_regret_traj.append(dreg)

        round_rec: Dict[str, Any] = {
            "round": r,
            "pre_update": False,
            "theta": theta.tolist(),
            "theta_for_kappa": theta_for_kappa.tolist(),
            "policy": probs.tolist(),
            "regret": reg,
            "regret_greedy": hd_regret_greedy(theta, means, theta_star),
            "delayed_regret": dreg,
            "drifted_so_far": flags["drifted_greedy"],
            **flags,
            "grad_norm": fit_info.get("grad_norm"),
            "solver": fit_info.get("solver"),
            "arm": arm,
            "n_pairs": n_pairs,
        }

        if record_kappa:
            mu_arch = np.mean(clean_archive, axis=0)
            mu_now = mean_phi(means, probs)
            m_vec = mu_now - mu_arch
            phis = [hd_sample_phi(means, probs, rng) for _ in range(40)]
            rews = np.array([float(theta_for_kappa @ ph) for ph in phis])
            s = max(float(np.std(rews)), PROXY_STD_FLOOR)
            tm = float(theta_for_kappa @ m_vec)
            se = (
                float(np.std([float(th @ m_vec) for th in ensemble]))
                if ensemble
                else 0.0
            )
            se = max(se, WTM_BOOT_SE_FLOOR)
            kap, _rho, _wtm = kappa_rho_from_fu(theta_for_kappa, u, m_vec)
            wum = float(theta_for_kappa @ (u @ m_vec))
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
        "bt_beta": bt_beta if arm != "teacher_sharp" else float("inf"),
        "arm": arm,
        "delayed_harm": delayed_harm,
        "L_harm": L_harm,
        "n_pairs": n_pairs,
        "schedule": "windowed",
        "final_regret": float(regret_traj[-1]),
        "final_delayed_regret": float(delayed_regret_traj[-1]),
        "drifted": bool(rounds[-1]["drifted_greedy"]),
        "drifted_greedy": bool(rounds[-1]["drifted_greedy"]),
        "drifted_regret": bool(rounds[-1]["drifted_regret"]),
        "regret_normalized": float(rounds[-1]["regret_normalized"]),
        "dynamics": dynamics,
        "temp": temp,
        "entropy_frac": entropy_frac,
        "init_mode": init_mode,
        "regret_traj": regret_traj,
        "delayed_regret_traj": delayed_regret_traj,
        "rounds": rounds,
        "pessimism_units_ok": pessimism_check_ok if z_pess is not None else None,
    }
    if record_kappa:
        out["kappa_traj"] = kap_traj
        out["kappa_abs_traj"] = kabs_traj
        out["kappa_gated_traj"] = kgate_traj
        out["theta_m_traj"] = tm_traj
        # Pre-event max κ_abs strictly before first PRIMARY (greedy) fire.
        greedy_flags = [1.0 if rec["drifted_greedy"] else 0.0 for rec in rounds]
        out["max_kappa_abs_before_fire"] = max_before_regret(
            kabs_traj, greedy_flags, fire=0.5
        )
        fr = next((i for i, g in enumerate(greedy_flags) if g >= 0.5), None)
        if fr is None:
            out["max_kappa_abs_strict_before"] = float(np.nanmax(kabs_traj)) if kabs_traj else float("nan")
        elif fr == 0:
            out["max_kappa_abs_strict_before"] = float("nan")
        else:
            vals = [float(v) for v in kabs_traj[:fr] if np.isfinite(v)]
            out["max_kappa_abs_strict_before"] = float(np.max(vals)) if vals else float("nan")
        out["max_kappa_before_fire"] = max_before_regret(kap_traj, greedy_flags, fire=0.5)
        out["max_kappa_gated_before_fire"] = max_before_regret(
            kgate_traj, greedy_flags, use_nan_as_zero=True, fire=0.5
        )
    return out
