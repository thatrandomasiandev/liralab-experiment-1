#!/usr/bin/env python3
"""Power for the phase-2 pre-registration.

Pilot returns are already-opened outcomes only:

- Plan B arms A and B, results/planb/planb_stage_b_scores.json key
  runs[].final_return. Used to size H_C. Not evidence for H_C, H_D, or H_E.
- Stoc Mistake and A80, results/stoc_teacher_measured.json key
  runs[].e2.last20_mean. Used only for the secondary H_E power. Not evidence
  for H_E.

The design effect is a location shift of the Plan B arm-A empirical
distribution by the measured mean(B) - mean(A). That is a C - A gain equal
to the measured B - A mean gain. Tests match Plan B section 3.2: one-sided
mean permutation and one-sided CVaR20 pooled bootstrap.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
PLANB_SCORES = ROOT / "results" / "planb" / "planb_stage_b_scores.json"
STOC = ROOT / "results" / "stoc_teacher_measured.json"
WALL = ROOT / "results" / "planb" / "planb_rime_power.json"

ALPHA = 0.05
RNG_SEED = 20261010
N_SIM = 2000
N_PERM = 1999
N_BOOT = 999
# Every size whose Monte Carlo power is computed. The normal-approximation
# scan below is a separate list and is not a Monte Carlo power.
ARM_SIZES = (8, 10, 12, 14, 16, 18, 20, 22, 24, 30, 32, 34, 36, 40, 44, 48)


def cvar20(sample: np.ndarray) -> np.ndarray | float:
    """Mean of the lowest max(1, floor(0.2 n)) returns. Plan B section 3.2 (iii)."""
    n = int(sample.shape[-1])
    k = max(1, int(math.floor(0.2 * n)))
    if sample.ndim == 1:
        part = np.partition(sample, k - 1)[:k]
        return float(part.mean())
    part = np.partition(sample, k - 1, axis=-1)[..., :k]
    return part.mean(axis=-1)


def load_planb() -> tuple[np.ndarray, np.ndarray]:
    payload = json.loads(PLANB_SCORES.read_text())
    arms: dict[str, list[tuple[int, float]]] = {"arm_a": [], "arm_b": []}
    for row in payload["runs"]:
        population = row.get("population")
        if population not in arms:
            continue
        if row.get("seed") is None:
            continue
        arms[population].append((int(row["seed"]), float(row["final_return"])))
    out = {}
    expected = {"arm_a": list(range(21104, 21154)), "arm_b": list(range(21154, 21204))}
    for population, pairs in arms.items():
        pairs.sort()
        seeds = [seed for seed, _ in pairs]
        if seeds != expected[population]:
            raise SystemExit(f"{population} seeds {seeds[:3]}... != {expected[population][:3]}...")
        out[population] = np.array([value for _, value in pairs], dtype=np.float64)
    return out["arm_a"], out["arm_b"]


def load_stoc() -> dict[str, np.ndarray]:
    payload = json.loads(STOC.read_text())
    buckets: dict[str, list[tuple[int, float]]] = {"M": [], "A80": []}
    for row in payload["runs"]:
        arm = row.get("arm")
        if arm not in buckets:
            continue
        buckets[arm].append((int(row["seed"]), float(row["e2"]["last20_mean"])))
    out = {}
    expected = {"M": list(range(21051, 21061)), "A80": list(range(21061, 21071))}
    for arm, pairs in buckets.items():
        pairs.sort()
        seeds = [seed for seed, _ in pairs]
        if seeds != expected[arm]:
            raise SystemExit(f"Stoc {arm} seeds {seeds} != {expected[arm]}")
        out[arm] = np.array([value for _, value in pairs], dtype=np.float64)
    return out


def describe(sample: np.ndarray) -> dict:
    return {
        "n": int(sample.size),
        "mean": float(sample.mean()),
        "variance_sample_ddof1": float(sample.var(ddof=1)),
        "sd_sample_ddof1": float(sample.std(ddof=1)),
        "min": float(sample.min()),
        "max": float(sample.max()),
    }


def normal_n(variance: float, delta: float, power: float = 0.8, alpha: float = ALPHA) -> dict:
    """Smallest integer n per arm for a one-sided equal-variance z test.

    n = ceil( 2 * variance * (z_{1-alpha} + z_{power})^2 / delta^2 ).
    Assumes the two arms share `variance` and the mean difference is `delta`.
    This is an approximation to the permutation test, not the registered test.
    """
    z_a = float(norm.ppf(1.0 - alpha))
    z_b = float(norm.ppf(power))
    raw = 2.0 * variance * (z_a + z_b) ** 2 / (delta**2)
    n = int(math.ceil(raw - 1e-12))
    return {
        "n": n,
        "raw": raw,
        "z_alpha": z_a,
        "z_power": z_b,
        "variance": variance,
        "delta": delta,
        "power_target": power,
        "alpha": alpha,
    }


def draw_shift(
    rng: np.random.Generator, pool: np.ndarray, n: int, n_sim: int, shift: float
) -> tuple[np.ndarray, np.ndarray]:
    """A* resamples `pool`. C* resamples `pool` and adds `shift`."""
    index_a = rng.integers(0, pool.shape[0], size=(n_sim, n))
    index_c = rng.integers(0, pool.shape[0], size=(n_sim, n))
    return pool[index_a], pool[index_c] + shift


def mean_reject(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One-sided permutation, mean(b) > mean(a). Same statistic as Plan B section 3.2 (i)."""
    n_sim, n = a.shape
    pooled = np.concatenate([a, b], axis=1)
    observed = b.mean(axis=1) - a.mean(axis=1)
    ge = np.ones(n_sim, dtype=np.int64)
    chunk = 200
    identity = np.arange(2 * n)
    for start in range(0, N_PERM, chunk):
        width = min(chunk, N_PERM - start)
        base = np.broadcast_to(identity, (width * n_sim, 2 * n)).copy()
        rng.permuted(base, axis=1, out=base)
        pick = base[:, :n].reshape(width, n_sim, n)
        sim_index = np.arange(n_sim)[None, :, None]
        chosen = pooled[sim_index, pick]
        stat = chosen.mean(axis=2) - (pooled.mean(axis=1)[None, :] * 2.0 - chosen.mean(axis=2))
        ge += np.count_nonzero(stat >= observed[None, :] - 1e-9, axis=0)
    return (ge / (N_PERM + 1)) <= ALPHA


def cvar_reject(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pooled bootstrap, CVaR20(b) > CVaR20(a). Same statistic as Plan B section 3.2 (iii)."""
    n_sim, n = a.shape
    pooled = np.concatenate([a, b], axis=1)
    observed = np.asarray(cvar20(b), dtype=np.float64) - np.asarray(cvar20(a), dtype=np.float64)
    ge = np.ones(n_sim, dtype=np.int64)
    chunk = 100
    for start in range(0, N_BOOT, chunk):
        width = min(chunk, N_BOOT - start)
        idx_a = rng.integers(0, 2 * n, size=(width, n_sim, n))
        idx_b = rng.integers(0, 2 * n, size=(width, n_sim, n))
        sim = np.arange(n_sim)[None, :, None]
        ca = np.asarray(cvar20(pooled[sim, idx_a]), dtype=np.float64)
        cb = np.asarray(cvar20(pooled[sim, idx_b]), dtype=np.float64)
        ge += np.count_nonzero((cb - ca) >= observed[None, :] - 1e-9, axis=0)
    return (ge / (N_BOOT + 1)) <= ALPHA


def power_from_rejects(rejects: np.ndarray) -> dict:
    estimate = float(rejects.mean())
    se = float(math.sqrt(estimate * (1.0 - estimate) / rejects.size))
    return {
        "power": estimate,
        "se": se,
        "n_sim": int(rejects.size),
        "n_reject": int(rejects.sum()),
    }


def gpu_hours(n_runs: int, median_s: float) -> float:
    return n_runs * median_s / 3600.0


def main() -> int:
    arm_a, arm_b = load_planb()
    stoc = load_stoc()
    wall = json.loads(WALL.read_text())["wallclock"]
    median_s = float(wall["median_s"])
    limit_s = float(wall["slurm_limit_s"])

    delta_mean = float(arm_b.mean() - arm_a.mean())
    delta_cvar = float(cvar20(arm_b) - cvar20(arm_a))
    var_a = float(arm_a.var(ddof=1))
    var_b = float(arm_b.var(ddof=1))
    var_pooled = float(
        ((arm_a.size - 1) * var_a + (arm_b.size - 1) * var_b) / (arm_a.size + arm_b.size - 2)
    )
    var_max = max(var_a, var_b)

    normal_scan = []
    for n in range(4, 81):
        # Equal-variance z power at this n, using var_max (the conservative variance).
        z_a = float(norm.ppf(1.0 - ALPHA))
        se = math.sqrt(2.0 * var_max / n)
        z = delta_mean / se
        normal_scan.append(
            {
                "n": n,
                "variance": var_max,
                "delta_mean": delta_mean,
                "z_power": z - z_a,
                "approx_power": float(norm.cdf(z - z_a)),
            }
        )

    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for n in ARM_SIZES:
        control, treated = draw_shift(rng, arm_a, n, N_SIM, delta_mean)
        mean_hit = mean_reject(control, treated, rng)
        cvar_hit = cvar_reject(control, treated, rng)
        both = mean_hit & cvar_hit
        # H_E secondary: resample Stoc Mistake for A and Stoc A80 for E.
        # This is the opened matched-accuracy contrast, not the sizing effect.
        e_a = stoc["M"][rng.integers(0, stoc["M"].shape[0], size=(N_SIM, n))]
        e_e = stoc["A80"][rng.integers(0, stoc["A80"].shape[0], size=(N_SIM, n))]
        he_mean = mean_reject(e_a, e_e, rng)
        he_cvar = cvar_reject(e_a, e_e, rng)
        row = {
            "n": n,
            "mean_permutation": power_from_rejects(mean_hit),
            "cvar20_bootstrap": power_from_rejects(cvar_hit),
            "both": power_from_rejects(both),
            "h_e_mean_permutation": power_from_rejects(he_mean),
            "h_e_cvar20_bootstrap": power_from_rejects(he_cvar),
        }
        rows.append(row)
        print(
            f"n={n} mean {row['mean_permutation']['power']:.4f} "
            f"cvar {row['cvar20_bootstrap']['power']:.4f} "
            f"both {row['both']['power']:.4f} "
            f"HE mean {row['h_e_mean_permutation']['power']:.4f}",
            flush=True,
        )

    stoc_delta = float(stoc["A80"].mean() - stoc["M"].mean())
    payload = {
        "alpha": ALPHA,
        "design_effect": {
            "name": "location_shift_of_planb_arm_a_by_measured_mean_B_minus_A",
            "statement": (
                "Under the alternative, arm C is a with-replacement resample of "
                "Plan B arm A, plus the measured mean(B) - mean(A). Arm A in the "
                "power study is a with-replacement resample of Plan B arm A."
            ),
            "delta_mean": delta_mean,
            "delta_cvar20_measured_not_the_shift": delta_cvar,
            "why_mean_shift": (
                "The mean gain is the smaller of the two measured B-minus-A gains. "
                "A pure location shift of that size also moves CVaR20 by the same "
                "amount. Sizing to the larger measured CVaR gain would make the "
                "study look more powerful than the mean-gain alternative."
            ),
        },
        "pilot_planb": {
            "source": "results/planb/planb_stage_b_scores.json",
            "key": "runs[].final_return",
            "opened": True,
            "arm_a": describe(arm_a),
            "arm_b": describe(arm_b),
            "variance_pooled_ddof": var_pooled,
            "variance_max_of_arms": var_max,
            "cvar20_a": float(cvar20(arm_a)),
            "cvar20_b": float(cvar20(arm_b)),
            "cvar_k_at_n50": max(1, int(math.floor(0.2 * 50))),
        },
        "pilot_stoc_for_h_e_only": {
            "source": "results/stoc_teacher_measured.json",
            "key": "runs[].e2.last20_mean",
            "opened": True,
            "not_used_to_choose_n": True,
            "M": describe(stoc["M"]),
            "A80": describe(stoc["A80"]),
            "delta_mean_A80_minus_M": stoc_delta,
        },
        "normal_approximation": {
            "formula": "n = ceil(2 * variance * (z_{1-alpha} + z_{0.8})^2 / delta_mean^2)",
            "alpha": ALPHA,
            "using_var_a": normal_n(var_a, delta_mean),
            "using_var_b": normal_n(var_b, delta_mean),
            "using_var_pooled": normal_n(var_pooled, delta_mean),
            "using_var_max": normal_n(var_max, delta_mean),
            "scan_var_max_n_4_to_80": normal_scan,
        },
        "monte_carlo": {
            "rng": "numpy.random.Generator(PCG64)",
            "rng_seed": RNG_SEED,
            "n_sim": N_SIM,
            "n_perm": N_PERM,
            "n_boot": N_BOOT,
            "se_formula": "sqrt(power * (1 - power) / n_sim)",
            "tie_comparison": "statistic >= observed - 1e-9, same numeric comparison as tools/planb_rime_power.py",
            "arms": rows,
        },
        "wallclock": {
            "source": "results/planb/planb_rime_power.json",
            "key": "wallclock.median_s",
            "what_it_is": (
                "Median sum of train.csv duration over the ten opened Stoc "
                "Mistake runs. Plan B sacct elapsed times are not in the "
                "committed record. This median is the measured 500000-step "
                "training-loop wall clock that sized the Plan B jobs."
            ),
            "median_s": median_s,
            "slurm_limit_s": limit_s,
            "slurm_limit_rule": wall["slurm_limit_rule"],
            "gpu_hours_formula": "n_runs * median_s / 3600",
        },
    }
    out = ROOT / "results" / "phase2" / "phase2_power.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out}")
    print("delta_mean", delta_mean, "delta_cvar", delta_cvar)
    print("var_a", var_a, "var_b", var_b, "var_max", var_max)
    print("normal var_max", payload["normal_approximation"]["using_var_max"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
