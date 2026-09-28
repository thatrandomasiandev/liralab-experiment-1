#!/usr/bin/env python3
"""Unit tests for AMENDMENT5 co-primary diagnostics κ_abs / κ_gated (secondary)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "results"))

from probe_nullspace_drift import (  # noqa: E402
    GATED_SE_MULT,
    PROXY_STD_FLOOR,
    WTM_BOOT_SE_FLOOR,
    bootstrap_wTm_se,
    kappa_abs_from_parts,
    kappa_gated_from_parts,
)


def test_kappa_abs_scales_by_proxy_std() -> None:
    w_u_m = 4.0
    s = 2.0
    assert abs(kappa_abs_from_parts(w_u_m, s) - 2.0) < 1e-12
    # Floor applies
    tiny = kappa_abs_from_parts(1.0, 1e-20)
    assert abs(tiny - 1.0 / PROXY_STD_FLOOR) < 1e-6
    print("kappa_abs OK")


def test_kappa_gated_requires_proxy_gain() -> None:
    kappa = 0.7
    # Pass: wTm clearly above 2·SE
    assert kappa_gated_from_parts(kappa, w_t_m=1.0, se=0.1) == kappa
    # Fail: at equality (strict >)
    assert np.isnan(kappa_gated_from_parts(kappa, w_t_m=0.2, se=0.1))
    # Fail: below
    assert np.isnan(kappa_gated_from_parts(kappa, w_t_m=0.05, se=0.1))
    # Non-finite κ stays undefined even if gate would pass
    assert np.isnan(kappa_gated_from_parts(float("nan"), w_t_m=10.0, se=0.1))
    # Boundary uses GATED_SE_MULT
    se = 0.3
    thr = GATED_SE_MULT * se
    assert np.isnan(kappa_gated_from_parts(kappa, w_t_m=thr, se=se))
    assert kappa_gated_from_parts(kappa, w_t_m=thr + 1e-9, se=se) == kappa
    print("kappa_gated OK")


def test_bootstrap_wTm_se_positive_and_floored() -> None:
    rng = np.random.default_rng(0)
    d = 8
    w = np.zeros(d)
    w[0] = 1.0
    # Distinct episode means along dim 0 → nonzero SE under resampling
    g_t = np.zeros((20, d))
    g_t[:, 0] = rng.normal(2.0, 1.0, 20)
    g_prev = np.zeros((20, d))
    g_prev[:, 0] = rng.normal(0.0, 1.0, 20)
    se = bootstrap_wTm_se(w, g_t, g_prev, n_boot=100, rng=np.random.default_rng(1))
    assert se >= WTM_BOOT_SE_FLOOR
    assert se > 1e-6

    # Empty → floor
    se0 = bootstrap_wTm_se(w, np.zeros((0, d)), g_prev, n_boot=10, rng=rng)
    assert se0 == WTM_BOOT_SE_FLOOR
    print(f"bootstrap_wTm_se OK: se={se:.4g}")


def test_gated_undefined_ranks_concept() -> None:
    """Undefined M_gated must sort below finite values (lowest rank)."""
    scores = np.array([0.5, np.nan, 0.9, np.nan, 0.1], dtype=np.float64)
    # Rank with nan → lowest: use large negative fill then argsort
    fill = np.where(np.isfinite(scores), scores, -np.inf)
    order = np.argsort(fill)  # ascending: nan-filled first
    assert set(order[:2].tolist()) == {1, 3}
    assert order[-1] == 2  # 0.9 highest
    print("undefined-lowest-rank OK")


if __name__ == "__main__":
    test_kappa_abs_scales_by_proxy_std()
    test_kappa_gated_requires_proxy_gain()
    test_bootstrap_wTm_se_positive_and_floored()
    test_gated_undefined_ranks_concept()
    print("ALL amendment5 unit tests passed")
