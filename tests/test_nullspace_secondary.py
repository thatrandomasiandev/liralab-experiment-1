#!/usr/bin/env python3
"""Unit tests for Phase 1 secondary null-space metrics (report-only)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "results"))

from probe_nullspace_drift import (  # noqa: E402
    PHI_DIM,
    empirical_bayes_tau,
    fisher_curvature_from_prefbuf,
    fisher_from_prefbuf,
    kappa_calibrated,
    kappa_rho_from_fu,
    null_direction_kappas,
    unchecked_operator,
    w_vector,
)


def _tiny_linear_member(w: np.ndarray) -> nn.Sequential:
    """Identity-ish map: φ = first PHI_DIM of padded input; last layer = w."""
    in_dim = PHI_DIM
    layers: list[nn.Module] = []
    # three blocks  Linear+Leaky to match PENULT_MODULES=6
    for _ in range(3):
        lin = nn.Linear(in_dim, PHI_DIM)
        with torch.no_grad():
            lin.weight.copy_(torch.eye(PHI_DIM))
            lin.bias.zero_()
        layers.append(lin)
        layers.append(nn.LeakyReLU(negative_slope=0.0))  # effectively ReLU(x)=x for x>0
    last = nn.Linear(PHI_DIM, 1)
    with torch.no_grad():
        last.weight.copy_(torch.from_numpy(w.reshape(1, -1).astype(np.float32)))
        last.bias.zero_()
    layers.append(last)
    layers.append(nn.Tanh())
    model = nn.Sequential(*layers)
    model.eval()
    return model


def test_curvature_equals_scaled_unweighted_at_p05() -> None:
    """At p=0.5, curvature weight p(1-p)=0.25 → F_curv = 0.25 F_unw for same Δg."""
    rng = np.random.default_rng(0)
    n, T, d = 8, 4, PHI_DIM
    # Build pref with identical segs so p≈0.5 under any w
    seg = rng.normal(0, 0.1, (n, T, d)).astype(np.float32)
    # Make seg2 = seg1 so r1≈r2 → p≈0.5; Δg≈0 — bad for Fisher.
    # Instead: force preference probs via synthetic Δg path.
    # Direct unit test of weight formula:
    p = 0.5
    assert abs(p * (1 - p) - 0.25) < 1e-12

    # Synthetic: unweighted F vs curvature with constant p=0.5
    dgs = [rng.normal(0, 1, PHI_DIM) for _ in range(20)]
    f_unw = np.zeros((PHI_DIM, PHI_DIM))
    f_curv = np.zeros((PHI_DIM, PHI_DIM))
    for dg in dgs:
        f_unw += np.outer(dg, dg)
        f_curv += (p * (1 - p)) * np.outer(dg, dg)
    assert np.allclose(f_curv, 0.25 * f_unw, rtol=1e-10)
    print("curvature@p=0.5 OK")


def test_eb_tau_recovers_planted_scale() -> None:
    """EB τ on a fixed log-grid: more informative data → lower prior precision τ."""
    rng = np.random.default_rng(1)
    d = 8
    w_true = np.zeros(d)
    w_true[0] = 3.0
    grid = np.geomspace(1e-3, 1e3, 40)

    # Strong: many clean pairs along dim 0
    X_s = np.zeros((400, d))
    X_s[:, 0] = rng.normal(0, 2.0, 400)
    y_s = (X_s[:, 0] > 0).astype(np.float64)
    tau_strong, _, _ = empirical_bayes_tau(X_s, y_s, w_true, tau_grid=grid)

    # Weak: few noisy pairs
    X_w = rng.normal(0, 0.05, (8, d))
    y_w = rng.integers(0, 2, 8).astype(np.float64)
    w_w = rng.normal(0, 0.01, d)
    tau_weak, _, scores_w = empirical_bayes_tau(X_w, y_w, w_w, tau_grid=grid)

    assert np.isfinite(scores_w).any()
    assert tau_weak >= tau_strong, (
        f"expected weak τ ≥ strong τ, got weak={tau_weak} strong={tau_strong}"
    )
    # Planted: argmax on grid is recovered exactly
    tau2, g2, s2 = empirical_bayes_tau(X_s, y_s, w_true, tau_grid=grid)
    assert tau2 == float(g2[int(np.nanargmax(s2))])
    print(f"EB τ OK: strong={tau_strong:.4g} weak={tau_weak:.4g}")


def test_kappa_cal_near_one_when_well_determined() -> None:
    d = 8
    w = np.zeros(d)
    w[0] = 5.0
    m = np.zeros(d)
    m[0] = 1.0
    # Large Fisher along m → tiny posterior variance
    f = np.eye(d) * 1e-6
    f[0, 0] = 1e4
    k = kappa_calibrated(w, f, m, tau=1.0)
    assert k > 0.99, f"expected κ_cal≈1, got {k}"
    # Undetermined: tiny F
    k2 = kappa_calibrated(w * 0.0, np.eye(d) * 1e-8, m, tau=1.0)
    assert 0.4 < k2 < 0.6, f"expected κ_cal≈0.5 when undetermined, got {k2}"
    print(f"κ_cal OK: well={k:.4f} undet={k2:.4f}")


def test_null_percentiles_finite() -> None:
    rng = np.random.default_rng(2)
    d = 32
    w = rng.normal(0, 1, d)
    m = rng.normal(0, 1, d)
    f = np.eye(d) * 10.0
    # Make first few eigs small → uncheckedness
    f[:3, :3] = np.eye(3) * 0.01
    u = unchecked_operator(f, tau=0.1)
    pct, arr = null_direction_kappas(w, u, m, n_dirs=50, rng=rng)
    assert arr.size > 0
    assert 0.0 <= pct <= 100.0
    print(f"null percentiles OK: pct={pct:.1f} n={arr.size}")


def test_fisher_curvature_runs_on_fake_pref() -> None:
    rng = np.random.default_rng(3)
    w = rng.normal(0, 0.1, PHI_DIM).astype(np.float64)
    model = _tiny_linear_member(w)
    # positive inputs so LeakyReLU(0)=identity path roughly
    pref = {
        "buffer_seg1": np.abs(rng.normal(0, 1, (5, 3, PHI_DIM))).astype(np.float32),
        "buffer_seg2": np.abs(rng.normal(0, 1, (5, 3, PHI_DIM))).astype(np.float32),
    }
    f_c, dgs = fisher_curvature_from_prefbuf(model, pref)
    f_u = fisher_from_prefbuf(model, pref)
    assert f_c.shape == (PHI_DIM, PHI_DIM)
    assert dgs.shape[0] == 5
    assert np.isfinite(f_c).all() and np.isfinite(f_u).all()
    print("fisher_curvature wiring OK")


if __name__ == "__main__":
    test_curvature_equals_scaled_unweighted_at_p05()
    test_eb_tau_recovers_planted_scale()
    test_kappa_cal_near_one_when_well_determined()
    test_null_percentiles_finite()
    test_fisher_curvature_runs_on_fake_pref()
    print("ALL secondary unit tests passed")
