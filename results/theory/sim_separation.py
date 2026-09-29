#!/usr/bin/env python3
"""
Null-space drift simulations — thin facade over ``nsd``.

All mathematics lives in ``nsd`` (bt / kappa / stats / toy). This module
re-exports the symbols sibling scripts (sim_c3…c6) still import, and provides
a config-driven CLI for new runs.

Unmodified pre-migration copies: ``results/theory/legacy/sim_separation.py``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from nsd.bt import fit_bt_exact, fit_bt_mle_truncated_legacy, sigmoid
from nsd.kappa import fisher_matrix, kappa_rho_from_fu, unchecked_operator
from nsd.stats import auroc, bootstrap_ci
from nsd.toy.closed_loop import (
    ALPHA,
    LoopResult,
    REGRET_FIRE,
    TAU_DEFAULT,
    max_before_regret,
    run_closed_loop_2d,
    run_hd,
)
from nsd.toy.env import (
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
    sample_episode,
    soft_policy,
)
from nsd.toy.queries import heldout_windowed_acc, label_pair, make_pairs_cross, make_pairs_windowed
from nsd.toy.runner import ToyConfig, run_study

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
CFG_DIR = ROOT.parents[1] / "nsd" / "toy" / "configs"

# Constants re-exported for sim_c3…c6
BETA = 1.0
SIGMA = 0.25
LAMBDA_RIDGE = 1e-3
N_SEEDS = 40
N_HOLDOUT = 200
N_BOOT = 2000
Q_FRAC = 0.3
N_PAIRS_PER_ROUND = 24
N_ROUNDS = 10
RNG_MASTER = 20260928


def bootstrap_diff_ci(
    a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT, seed: int = 0
) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) == 0:
        return float("nan"), float("nan"), float("nan")
    d0 = float(np.mean(a) - np.mean(b))
    diffs = []
    n = len(a)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs.append(float(np.mean(a[idx]) - np.mean(b[idx])))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return d0, float(lo), float(hi)


def fisher_kappa(deltas: np.ndarray, theta: np.ndarray, m: np.ndarray, tau: float = TAU_DEFAULT):
    if len(deltas) == 0:
        return float("nan"), float("nan")
    f = fisher_matrix(deltas, theta, curvature=True)
    u = unchecked_operator(f, tau)
    kap, rho, _ = kappa_rho_from_fu(theta, u, m)
    return kap, rho


def fit_bt_mle(
    deltas: np.ndarray,
    labels: np.ndarray,
    theta0: np.ndarray,
    n_steps: int = 80,
    lr: float = 0.25,
    prior_precision: float = 1.0,
) -> np.ndarray:
    th, _ = fit_bt_exact(deltas, labels, theta0=theta0, prior_precision=prior_precision)
    return th


def hd_run(
    seed: int,
    d: int,
    condition: str,
    n_rounds: int = 10,
    n_pairs: int = 60,
    q: float = Q_FRAC,
    n_nuisance: int = 4,
    teacher: str = "bt",
    eps: float = 0.0,
) -> dict:
    """API-compatible wrapper used by older study scripts."""
    schedule = {
        "windowed": "windowed",
        "cross_random": "fixed_cross",
        "steer": "contrast_cross",
        "audit": "oldest_cross",
    }.get(condition, condition)
    beta = float("inf") if teacher == "hard" else 1.0
    return run_hd(
        seed,
        d,
        bt_beta=beta,
        schedule=schedule,
        n_rounds=n_rounds,
        n_pairs=n_pairs,
        q=q,
        record_kappa=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=CFG_DIR / "c2_closed_loop_2d.yaml")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--serial", action="store_true")
    ap.add_argument("--no-register", action="store_true")
    args = ap.parse_args()
    cfg = ToyConfig.from_yaml(args.config)
    summary = run_study(
        cfg,
        repo=ROOT.parents[1],
        max_workers=args.workers,
        serial=args.serial,
        register=not args.no_register,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
