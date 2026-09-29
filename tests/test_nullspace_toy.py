#!/usr/bin/env python3
"""Toy null-space: preferences span dims {0,1,2}; drift along dim 3."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "results"))

from probe_nullspace_drift import unchecked_operator  # noqa: E402

PHI_DIM = 4


def fisher_from_pairs(pairs: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    f = np.zeros((PHI_DIM, PHI_DIM), dtype=np.float64)
    for g1, g2 in pairs:
        dg = g1 - g2
        f += np.outer(dg, dg)
    return f


def kappa_rho(w: np.ndarray, f: np.ndarray, m: np.ndarray, tau_scale: float) -> tuple[float, float]:
    eig = np.linalg.eigvalsh(f)
    eig_pos = eig[eig > 0]
    tau = tau_scale * float(np.mean(eig_pos) if eig_pos.size else 1.0)
    u = unchecked_operator(f, tau)
    um = u @ m
    m_norm = float(np.linalg.norm(m))
    rho = float(np.linalg.norm(um) / m_norm)
    kappa = float(w @ um / (w @ m))
    return kappa, rho


def test_nullspace_toy() -> None:
    e0, e1, e2, e3 = [np.eye(PHI_DIM)[i] for i in range(PHI_DIM)]
    w = e3.copy()

    pairs_nodim3 = [
        (e0, e1),
        (e1, e2),
        (e0, e2),
    ]
    f0 = fisher_from_pairs(pairs_nodim3)
    m = e3.copy()
    k0, r0 = kappa_rho(w, f0, m, tau_scale=0.05)
    assert k0 > 0.95, f"expected κ≈1 without dim-3 pairs, got {k0}"
    assert r0 > 0.95, f"expected ρ≈1 without dim-3 pairs, got {r0}"

    pairs_with_dim3 = pairs_nodim3 + [(2 * e3, e3), (e3, e0)]
    f1 = fisher_from_pairs(pairs_with_dim3)
    k1, r1 = kappa_rho(w, f1, m, tau_scale=0.05)
    assert k1 < 0.2, f"expected κ→0 after dim-3 pairs, got {k1}"
    assert r1 < 0.2, f"expected ρ→0 after dim-3 pairs, got {r1}"

    print(f"toy OK: κ {k0:.3f}→{k1:.3f}, ρ {r0:.3f}→{r1:.3f}")


if __name__ == "__main__":
    test_nullspace_toy()
