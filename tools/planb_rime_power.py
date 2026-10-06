#!/usr/bin/env python3
"""Power for the Plan B RIME pre-registration.

Pilot returns are the opened Stoc Mistake pool only
(PEBBLE_nullspace_stoc_mistake_m0.2_fb1000, seeds 21051–21060), read from
results/gauge/test1p_stage_b_scores.json key events[].e2_detail.last20_mean.
They are used for power and variance, not as evidence for H_B or H_H.

Fisher powers are exact product-binomial probabilities. Mean and CVaR powers
are Monte Carlo estimates of the tests locked in results/PLANB_RIME_PREREG.md.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "results" / "gauge" / "test1p_stage_b_scores.json"
TRAIN_GLOB = (
    "BPref/exp/walker_walk/H1024_L2_lr0.0005/teacher_b-1_g1_m0.2_s0_e0/"
    "label_smooth_0.0/schedule_0/"
    "PEBBLE_nullspace_stoc_mistake_m0.2_fb1000_*_seed{seed}/train.csv"
)
MISTAKE = "PEBBLE_nullspace_stoc_mistake_m0.2_fb1000"
SEEDS = list(range(21051, 21061))
ALPHA = 0.05
P_A = 0.2
RNG_SEED = 20261006
N_SIM = 2000
N_PERM = 1999
N_BOOT = 999
ARM_SIZES = (10, 20, 30, 40, 50)
FISHER_SCAN = tuple(range(10, 121, 5)) + (150, 200, 250, 300)


def load_pilot(path: Path = SCORES) -> list[dict]:
    payload = json.loads(path.read_text())
    rows = []
    for event in payload["events"]:
        if event["experiment"] != MISTAKE or int(event["seed"]) not in SEEDS:
            continue
        detail = event["e2_detail"]
        rows.append(
            {
                "seed": int(event["seed"]),
                "last20_mean": float(detail["last20_mean"]),
                "e2": bool(detail["e2"]),
            }
        )
    rows.sort(key=lambda row: row["seed"])
    if [row["seed"] for row in rows] != SEEDS:
        raise SystemExit(f"pilot seeds { [row['seed'] for row in rows] } != {SEEDS}")
    return rows


def episode_duration_sums() -> list[dict]:
    """Sum train.csv duration on the opened Stoc Mistake runs.

    duration is the episode wall clock logged at BPref/train_PEBBLE.py
    (time.time() - start_time at each completed episode). The sum excludes
    time before the first dump and after the last dump.
    """
    import csv

    out = []
    for seed in SEEDS:
        matches = list(ROOT.glob(TRAIN_GLOB.format(seed=seed)))
        if len(matches) != 1:
            raise SystemExit(f"expected one train.csv for seed {seed}, found {matches}")
        total = 0.0
        n = 0
        with matches[0].open() as handle:
            for row in csv.DictReader(handle):
                total += float(row["duration"])
                n += 1
        out.append({"seed": seed, "n_episodes": n, "duration_sum_s": total})
    return out


def fisher_power(n: int, p_a: float, p_b: float, alpha: float = ALPHA) -> float:
    """Unconditional power of one-sided Fisher, event rate in B less than in A.

    Table rows are (B, A) and columns are (event, not event). alternative='less'
    is the odds ratio of that table. The null rejection region is p <= alpha.
    K_A ~ Binomial(n, p_a), K_B ~ Binomial(n, p_b), independent.
    """

    def pmf(p: float) -> list[float]:
        if p == 0.0:
            return [1.0] + [0.0] * n
        if p == 1.0:
            return [0.0] * n + [1.0]
        return [
            math.comb(n, k) * (p**k) * ((1.0 - p) ** (n - k)) for k in range(n + 1)
        ]

    pa = pmf(p_a)
    pb = pmf(p_b)
    total = 0.0
    for ka, weight_a in enumerate(pa):
        if weight_a == 0.0:
            continue
        for kb, weight_b in enumerate(pb):
            if weight_b == 0.0:
                continue
            pvalue = fisher_exact(
                [[kb, n - kb], [ka, n - ka]], alternative="less"
            ).pvalue
            if pvalue <= alpha:
                total += weight_a * weight_b
    return float(total)


def cvar20(sample: np.ndarray) -> float:
    """Mean of the lowest max(1, floor(0.2 n)) returns."""
    n = int(sample.shape[-1])
    k = max(1, int(math.floor(0.2 * n)))
    if sample.ndim == 1:
        part = np.partition(sample, k - 1)[:k]
        return float(part.mean())
    part = np.partition(sample, k - 1, axis=-1)[..., :k]
    return part.mean(axis=-1)


def draw_arm(rng: np.random.Generator, pool: np.ndarray, n: int, n_sim: int) -> np.ndarray:
    index = rng.integers(0, pool.shape[0], size=(n_sim, n))
    return pool[index]


def draw_halving(
    rng: np.random.Generator,
    collapse: np.ndarray,
    success: np.ndarray,
    n: int,
    n_sim: int,
    p_collapse: float,
) -> np.ndarray:
    """Mixture: probability p_collapse from the E2 pilot returns, else the rest."""
    take_collapse = rng.random((n_sim, n)) < p_collapse
    collapse_draw = collapse[rng.integers(0, collapse.shape[0], size=(n_sim, n))]
    success_draw = success[rng.integers(0, success.shape[0], size=(n_sim, n))]
    return np.where(take_collapse, collapse_draw, success_draw)


def mean_reject(
    a: np.ndarray,
    b: np.ndarray,
    rng: np.random.Generator,
    n_perm: int,
    alpha: float,
) -> np.ndarray:
    """One-sided permutation test, mean(B) > mean(A), vectorized over simulations.

    a, b have shape (n_sim, n). Each simulation gets n_perm random arm
    assignments of the pooled 2n returns, plus the observed assignment.
    p = (1 + #{stat* >= stat}) / (n_perm + 1). Reject when p <= alpha.
    """
    n_sim, n = a.shape
    pooled = np.concatenate([a, b], axis=1)
    observed = b.mean(axis=1) - a.mean(axis=1)
    # (n_perm, n_sim, 2n) is large. Permute per simulation in chunks.
    ge = np.ones(n_sim, dtype=np.int64)  # the observed assignment counts
    chunk = 200
    identity = np.arange(2 * n)
    for start in range(0, n_perm, chunk):
        width = min(chunk, n_perm - start)
        # Independent permutations: stack and permute each row.
        base = np.broadcast_to(identity, (width * n_sim, 2 * n)).copy()
        rng.permuted(base, axis=1, out=base)
        pick = base[:, :n]
        # Map back to (width, n_sim, n)
        pick = pick.reshape(width, n_sim, n)
        # Gather from pooled[sim, pick]
        sim_index = np.arange(n_sim)[None, :, None]
        chosen = pooled[sim_index, pick]
        stat = chosen.mean(axis=2) - (pooled.mean(axis=1)[None, :] * 2 - chosen.mean(axis=2))
        # stat = mean(B*) - mean(A*). mean(A*) = (sum(pooled) - sum(B*)) / n
        # mean(B*) - mean(A*) = (2*mean(B*) - mean(pooled)*2? )
        # sum(A)+sum(B)=total, mean(B)-mean(A) = (2*sum(B) - total) / n
        # = 2*mean(B) - mean(pooled)*2? total/n = mean(pooled)*(2n)/n = 2*mean(pooled)
        # so mean(B)-mean(A) = (2*sum(B)/n - 2*mean(pooled)) = 2*(mean(B) - mean(pooled))
        ge += np.count_nonzero(stat >= observed[None, :] - 1e-9, axis=0)
    pvalue = ge / (n_perm + 1)
    return pvalue <= alpha


def cvar_bootstrap_reject(
    a: np.ndarray,
    b: np.ndarray,
    rng: np.random.Generator,
    n_boot: int,
    alpha: float,
) -> np.ndarray:
    """Pooled bootstrap, one-sided, CVaR20(B) > CVaR20(A).

    Each replicate draws n returns with replacement from the pooled sample
    for A* and, independently, n for B*. p = (1 + #{T* >= T}) / (n_boot + 1).
    """
    n_sim, n = a.shape
    k = max(1, int(math.floor(0.2 * n)))
    pooled = np.concatenate([a, b], axis=1)
    observed = cvar20(b) - cvar20(a)
    ge = np.ones(n_sim, dtype=np.int64)
    chunk = 100
    for start in range(0, n_boot, chunk):
        width = min(chunk, n_boot - start)
        idx_a = rng.integers(0, 2 * n, size=(width, n_sim, n))
        idx_b = rng.integers(0, 2 * n, size=(width, n_sim, n))
        sim = np.arange(n_sim)[None, :, None]
        ca = cvar20(pooled[sim, idx_a])
        cb = cvar20(pooled[sim, idx_b])
        ge += np.count_nonzero((cb - ca) >= observed[None, :] - 1e-9, axis=0)
    pvalue = ge / (n_boot + 1)
    return pvalue <= alpha


def power_from_rejects(rejects: np.ndarray) -> dict:
    n = int(rejects.size)
    estimate = float(rejects.mean())
    # Binomial standard error of the Monte Carlo power estimate.
    se = float(math.sqrt(estimate * (1.0 - estimate) / n))
    return {"power": estimate, "se": se, "n_sim": n, "n_reject": int(rejects.sum())}


def smallest_fisher_n(p_b: float, bar: float = 0.8, hi: int = 400) -> dict:
    """Smallest integer n whose exact Fisher power is at least bar."""
    lo = 1
    best_n = None
    best_p = None
    while lo <= hi:
        mid = (lo + hi) // 2
        power = fisher_power(mid, P_A, p_b)
        if power >= bar:
            best_n = mid
            best_p = power
            hi = mid - 1
        else:
            lo = mid + 1
    if best_n is None:
        return {"n": None, "power": None, "power_at_n_minus_1": None}
    return {
        "n": best_n,
        "power": best_p,
        "power_at_n_minus_1": fisher_power(best_n - 1, P_A, p_b),
    }


def main() -> int:
    pilot = load_pilot()
    returns = np.array([row["last20_mean"] for row in pilot], dtype=float)
    e2 = np.array([row["e2"] for row in pilot], dtype=bool)
    collapse = returns[e2]
    success = returns[~e2]
    walls = episode_duration_sums()
    wall_s = np.array([row["duration_sum_s"] for row in walls], dtype=float)
    order = np.argsort(wall_s)
    mid = len(wall_s) // 2
    median_s = float(0.5 * (wall_s[order[mid - 1]] + wall_s[order[mid]]))
    limit_s = math.ceil(median_s * 2.5 / 60.0) * 60.0

    fisher_rows = []
    for n in FISHER_SCAN:
        fisher_rows.append(
            {
                "n": n,
                "p_a": P_A,
                "elimination_p_b_0": fisher_power(n, P_A, 0.0),
                "halving_p_b_0_1": fisher_power(n, P_A, 0.1),
            }
        )

    rng = np.random.default_rng(RNG_SEED)
    continuous = []
    for n in ARM_SIZES:
        block = {"n": n, "alpha": ALPHA, "n_perm": N_PERM, "n_boot": N_BOOT}
        for name, draw_b in (
            ("elimination", lambda rng, n, n_sim: draw_arm(rng, success, n, n_sim)),
            (
                "halving",
                lambda rng, n, n_sim: draw_halving(
                    rng, collapse, success, n, n_sim, 0.1
                ),
            ),
        ):
            a = draw_arm(rng, returns, n, N_SIM)
            b = draw_b(rng, n, N_SIM)
            mean_hit = mean_reject(a, b, rng, N_PERM, ALPHA)
            cvar_hit = cvar_bootstrap_reject(a, b, rng, N_BOOT, ALPHA)
            block[name] = {
                "mean_permutation": power_from_rejects(mean_hit),
                "cvar20_bootstrap": power_from_rejects(cvar_hit),
            }
        continuous.append(block)
        print(
            f"n={n} halving mean {block['halving']['mean_permutation']['power']:.4f} "
            f"cvar {block['halving']['cvar20_bootstrap']['power']:.4f} "
            f"elim mean {block['elimination']['mean_permutation']['power']:.4f} "
            f"cvar {block['elimination']['cvar20_bootstrap']['power']:.4f}",
            flush=True,
        )

    headline = {
        "n20_elimination": fisher_power(20, P_A, 0.0),
        "n40_elimination": fisher_power(40, P_A, 0.0),
        "n40_halving": fisher_power(40, P_A, 0.1),
    }
    payload = {
        "alpha": ALPHA,
        "pilot": {
            "source": "results/gauge/test1p_stage_b_scores.json",
            "experiment": MISTAKE,
            "key": "events[].e2_detail.last20_mean",
            "rows": pilot,
            "mean": float(returns.mean()),
            "variance_population": float(returns.var(ddof=0)),
            "variance_sample": float(returns.var(ddof=1)),
            "collapse_mean": float(collapse.mean()),
            "success_mean": float(success.mean()),
            "n_e2": int(e2.sum()),
        },
        "wallclock": {
            "source": "train.csv column duration, summed, opened Stoc Mistake pool only",
            "rows": walls,
            "min_s": float(wall_s.min()),
            "median_s": median_s,
            "max_s": float(wall_s.max()),
            "mean_s": float(wall_s.mean()),
            "slurm_limit_rule": "ceil_to_minute(2.5 * median_s)",
            "slurm_limit_s": limit_s,
        },
        "fisher": {
            "test": "scipy.stats.fisher_exact alternative=less, rows (B, A), columns (E2, not E2)",
            "p_a": P_A,
            "headline": headline,
            "scan": fisher_rows,
            "smallest_n_elimination_power_0_8": smallest_fisher_n(0.0),
            "smallest_n_halving_power_0_8": smallest_fisher_n(0.1),
        },
        "continuous": {
            "rng": "numpy.random.Generator(PCG64)",
            "rng_seed": RNG_SEED,
            "n_sim": N_SIM,
            "n_perm": N_PERM,
            "n_boot": N_BOOT,
            "a_distribution": "uniform resample of the 10 pilot last-20 means",
            "elimination_b": "uniform resample of the 8 pilot last-20 means with e2 false",
            "halving_b": "mixture, probability 0.1 the 2 e2 means, else the 8 non-e2 means",
            "arms": continuous,
        },
        "mc_standard_error": "sqrt(power * (1 - power) / n_sim)",
    }
    out = ROOT / "results" / "planb" / "planb_rime_power.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out}")
    print("fisher headline", headline)
    print("median_s", median_s, "limit_s", limit_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
