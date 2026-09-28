#!/usr/bin/env python3
"""Unit test: per-member κ must use each member's own F, U, m.

Old probe bug: F/U/m from member 0 applied to every member's w.
This test builds two members with different random feature maps so that
cross-member (F0 on w1) κ differs from own-space κ; the probe helper must
agree with own-space.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "results"))

from probe_nullspace_drift import (  # noqa: E402
    PHI_DIM,
    fisher_from_prefbuf,
    mean_episode_g,
    member_metrics,
    metrics_at_step,
    unchecked_operator,
    w_vector,
)


def _rand_member(rng: np.random.Generator, in_dim: int = 8) -> nn.Sequential:
    """Small MLP matching penultimate layout: 3×Linear+LeakyReLU then Linear+Tanh."""
    layers: list[nn.Module] = []
    sizes = [in_dim, 256, 256, 256]
    for i in range(3):
        lin = nn.Linear(sizes[i], sizes[i + 1])
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(rng.normal(0, 0.3, lin.weight.shape).astype(np.float32)))
            lin.bias.copy_(torch.from_numpy(rng.normal(0, 0.1, lin.bias.shape).astype(np.float32)))
        layers.append(lin)
        layers.append(nn.LeakyReLU())
    last = nn.Linear(256, 1)
    with torch.no_grad():
        last.weight.copy_(torch.from_numpy(rng.normal(0, 0.3, last.weight.shape).astype(np.float32)))
        last.bias.copy_(torch.from_numpy(rng.normal(0, 0.1, last.bias.shape).astype(np.float32)))
    layers.append(last)
    layers.append(nn.Tanh())
    model = nn.Sequential(*layers)
    model.eval()
    return model


def _fake_archive(rng: np.random.Generator, n_ep: int, T: int, d: int) -> dict:
    lengths = np.full(n_ep, T, dtype=np.int32)
    starts = np.cumsum(np.concatenate([[0], lengths[:-1]])).astype(np.int64)
    sa = rng.normal(0, 1, (n_ep * T, d)).astype(np.float32)
    r = rng.normal(0, 1, (n_ep * T, 1)).astype(np.float32)
    return {
        "n_episodes": np.int64(n_ep),
        "episode_lengths": lengths,
        "episode_starts": starts,
        "sa_flat": sa,
        "r_flat": r,
    }


def _fake_pref(rng: np.random.Generator, n_pairs: int, T: int, d: int) -> dict:
    return {
        "buffer_seg1": rng.normal(0, 1, (n_pairs, T, d)).astype(np.float32),
        "buffer_seg2": rng.normal(0, 1, (n_pairs, T, d)).astype(np.float32),
    }


def _old_buggy_kappa_member1(
    models: list[nn.Sequential],
    pref: dict,
    arch_t: dict,
    arch_prev: dict,
    tau_scale: float,
) -> float:
    """Reproduce the Phase-0 bug: F/U/m from member 0, w from member 1."""
    ref = models[0]
    f = fisher_from_prefbuf(ref, pref)
    eig = np.linalg.eigvalsh(f)
    eig_pos = eig[eig > 0]
    mean_eig = float(np.mean(eig_pos)) if eig_pos.size else 1.0
    tau = tau_scale * mean_eig
    u = unchecked_operator(f, tau)
    m = mean_episode_g(ref, arch_t) - mean_episode_g(ref, arch_prev)
    w1 = w_vector(models[1])
    denom = float(w1 @ m)
    return float(w1 @ (u @ m) / denom)


def test_per_member_own_feature_space() -> None:
    rng = np.random.default_rng(0)
    in_dim = 8
    m0 = _rand_member(rng, in_dim)
    m1 = _rand_member(rng, in_dim)
    models = [m0, m1]

    pref = _fake_pref(rng, n_pairs=12, T=5, d=in_dim)
    arch_t = _fake_archive(rng, n_ep=4, T=5, d=in_dim)
    arch_prev = _fake_archive(rng, n_ep=4, T=5, d=in_dim)
    tau_scale = 0.05

    own0 = member_metrics(m0, pref, arch_t, arch_prev, tau_scale)
    own1 = member_metrics(m1, pref, arch_t, arch_prev, tau_scale)
    row = metrics_at_step(models, pref, arch_t, arch_prev, tau_scale)

    assert np.isfinite(own0["kappa"]) and np.isfinite(own1["kappa"])
    assert abs(row["kappa_m0"] - own0["kappa"]) < 1e-9
    assert abs(row["kappa_m1"] - own1["kappa"]) < 1e-9
    assert abs(row["rho_m0"] - own0["rho"]) < 1e-9
    assert abs(row["rho_m1"] - own1["rho"]) < 1e-9
    assert abs(row["kappa_mean"] - 0.5 * (own0["kappa"] + own1["kappa"])) < 1e-9
    assert abs(row["rho_mean"] - 0.5 * (own0["rho"] + own1["rho"])) < 1e-9

    buggy1 = _old_buggy_kappa_member1(models, pref, arch_t, arch_prev, tau_scale)
    # Distinct random maps → own-space κ_1 must differ from the cross-member bug.
    assert abs(own1["kappa"] - buggy1) > 1e-3, (
        f"expected own-space κ1={own1['kappa']} to differ from buggy κ1={buggy1}"
    )
    # And the probe must NOT equal the buggy value.
    assert abs(row["kappa_m1"] - buggy1) > 1e-3

    print(
        f"per-member OK: κ0={own0['kappa']:.4f} κ1={own1['kappa']:.4f} "
        f"buggy_κ1={buggy1:.4f} |κ1−buggy|={abs(own1['kappa'] - buggy1):.4f}"
    )


if __name__ == "__main__":
    test_per_member_own_feature_space()
