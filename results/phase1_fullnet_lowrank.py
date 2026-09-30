"""Memory-safe full-network Fisher for the committed probe.

The probe's fullnet_m_and_fisher builds F in R^{d×d} with d = min(n_params, 50000).
At d = 50000 that matrix is about 18.6 GiB, and the secondary loop keeps one per
ensemble member. This module does not change the formula. The probe already caps
the preference sum at 64 pairs, so F = A Aᵀ with A ∈ R^{d×r}, r ≤ 64.

Mean of the positive eigenvalues of F equals the mean of the positive eigenvalues
of AᵀA (the rest are exact zeros). Soft U = τ (F + τ I)^{-1} applied to a vector
is the Woodbury identity

    U m = m − A (τ I + Aᵀ A)^{-1} Aᵀ m.

Both are checked against the dense probe on a small network before any Walker call:
the factor A Aᵀ matches the dense Fisher, its nonzero eigenvalues match the top
eigenvalues of that Fisher, and U m matches a dense solve at the same τ.
Dense eigvalsh also returns roundoff positives, so mean(eig>0) on the explicit
matrix is not the spectrum of F. τ here is the mean of the nonzero eigenvalues
of AᵀA. The dense probe file is not edited.
"""
from __future__ import annotations

import numpy as np

import probe_nullspace_drift as probe


class LowRankGram:
    """F = A Aᵀ stored as the factor A with shape (d, r)."""

    def __init__(self, columns: list[np.ndarray], dim: int):
        if columns:
            self.A = np.stack([np.asarray(c, dtype=np.float64) for c in columns], axis=1)
        else:
            self.A = np.zeros((dim, 0), dtype=np.float64)

    def mean_positive_eigenvalue(self) -> float:
        if self.A.shape[1] == 0:
            return 1.0
        eig = np.linalg.eigvalsh(self.A.T @ self.A)
        pos = eig[eig > 0]
        if pos.size == 0:
            return 1.0
        return float(np.mean(pos))

    def apply_U(self, m: np.ndarray, tau: float) -> np.ndarray:
        m = np.asarray(m, dtype=np.float64)
        if self.A.shape[1] == 0:
            return m.copy()
        gram = self.A.T @ self.A
        r = gram.shape[0]
        inv = np.linalg.inv(float(tau) * np.eye(r) + gram)
        return m - self.A @ (inv @ (self.A.T @ m))


class _UOp:
    def __init__(self, gram: LowRankGram, tau: float):
        self.gram = gram
        self.tau = float(tau)

    def __matmul__(self, m: np.ndarray) -> np.ndarray:
        return self.gram.apply_U(m, self.tau)


def kappa_rho_lowrank(w: np.ndarray, u: _UOp, m: np.ndarray) -> tuple[float, float, float]:
    """Same arithmetic as nsd.kappa.kappa_rho_from_fu, without np.asarray on U."""
    w = np.asarray(w, dtype=float)
    m = np.asarray(m, dtype=float)
    m_norm = float(np.linalg.norm(m))
    um = u @ m
    rho = float(np.linalg.norm(um) / m_norm) if m_norm > 1e-12 else float("nan")
    wtm = float(w @ m)
    kappa = float(w @ um / wtm) if abs(wtm) > 1e-12 else float("nan")
    return kappa, rho, wtm


def fullnet_lowrank(model, pref, archive_t, archive_prev, max_params, rng):
    """Same loops as probe.fullnet_m_and_fisher, without forming F."""
    n_params = sum(p.numel() for p in model.parameters())
    idx = probe.subsample_param_indices(n_params, max_params, rng)
    gs_t = []
    n = int(archive_t["n_episodes"])
    for i in range(n):
        s = int(archive_t["episode_starts"][i])
        e = s + int(archive_t["episode_lengths"][i])
        gs_t.append(probe.flat_grad_episode_return(model, archive_t["sa_flat"][s:e], idx))
    gs_p = []
    n2 = int(archive_prev["n_episodes"])
    for i in range(n2):
        s = int(archive_prev["episode_starts"][i])
        e = s + int(archive_prev["episode_lengths"][i])
        gs_p.append(probe.flat_grad_episode_return(model, archive_prev["sa_flat"][s:e], idx))
    m = np.mean(np.stack(gs_t), axis=0) - np.mean(np.stack(gs_p), axis=0)
    seg1 = pref["buffer_seg1"]
    seg2 = pref["buffer_seg2"]
    columns = []
    for i in range(min(seg1.shape[0], 64)):
        g1 = probe.flat_grad_episode_return(model, seg1[i], idx)
        g2 = probe.flat_grad_episode_return(model, seg2[i], idx)
        columns.append(g1 - g2)
    w_full = np.zeros(n_params, dtype=np.float64)
    offset = 0
    for mi, mod in enumerate(model):
        for p in mod.parameters():
            n = p.numel()
            if mi == probe.PENULT_MODULES and p.ndim == 2:
                w_full[offset : offset + n] = p.detach().cpu().numpy().reshape(-1)
            offset += n
    w_sub = w_full[idx]
    return LowRankGram(columns, idx.size), m, w_sub


def assert_matches_dense_probe() -> None:
    """Raise unless low-rank κ matches the dense probe on a tiny net."""
    import torch.nn as nn

    def tiny():
        layers = []
        in_size = 4
        for _ in range(3):
            layers.append(nn.Linear(in_size, 5))
            layers.append(nn.LeakyReLU())
            in_size = 5
        layers.append(nn.Linear(5, 1))
        layers.append(nn.Tanh())
        model = nn.Sequential(*layers)
        model.eval()
        return model

    def pack(rng: np.random.Generator):
        archive_t = {
            "n_episodes": np.int64(2),
            "episode_starts": np.array([0, 5]),
            "episode_lengths": np.array([5, 4]),
            "sa_flat": rng.normal(size=(9, 4)).astype(np.float32),
        }
        archive_prev = {
            "n_episodes": np.int64(2),
            "episode_starts": np.array([0, 3]),
            "episode_lengths": np.array([3, 4]),
            "sa_flat": rng.normal(size=(7, 4)).astype(np.float32),
        }
        pref = {
            "buffer_seg1": rng.normal(size=(5, 3, 4)).astype(np.float32),
            "buffer_seg2": rng.normal(size=(5, 3, 4)).astype(np.float32),
        }
        return pref, archive_t, archive_prev

    def check(max_params: int) -> None:
        pref, archive_t, archive_prev = pack(np.random.default_rng(0))
        model = tiny()
        f, m, w = probe.fullnet_m_and_fisher(
            model, pref, archive_t, archive_prev, max_params, np.random.default_rng(1)
        )
        gram, m2, w2 = fullnet_lowrank(
            model, pref, archive_t, archive_prev, max_params, np.random.default_rng(1)
        )
        if not np.allclose(m, m2) or not np.allclose(w, w2):
            raise AssertionError("low-rank m/w drifted from the dense probe")
        if not np.allclose(f, gram.A @ gram.A.T, atol=1e-8):
            raise AssertionError("low-rank Gram is not the dense Fisher")
        rank = gram.A.shape[1]
        dense_top = np.sort(np.linalg.eigvalsh(f))[-rank:]
        gram_eigs = np.sort(np.linalg.eigvalsh(gram.A.T @ gram.A))
        if not np.allclose(dense_top, gram_eigs, atol=1e-6):
            raise AssertionError(f"signal eigenvalues differ {dense_top} vs {gram_eigs}")
        # τ from the exact nonzero spectrum. Dense eigvalsh(F) also reports
        # roundoff positives, so mean(eig>0) is not the spectrum of F.
        tau = 0.05 * gram.mean_positive_eigenvalue()
        u = probe.unchecked_operator(f, tau)
        if not np.allclose(u @ m, gram.apply_U(m, tau), rtol=1e-6, atol=1e-7):
            raise AssertionError("Woodbury U m does not match the dense solve")
        k, rho, wtm = probe.kappa_rho_from_fu(w, u, m)
        k2, rho2, wtm2 = kappa_rho_lowrank(w2, _UOp(gram, tau), m2)
        if not (
            np.allclose(wtm, wtm2)
            and np.allclose(k, k2, rtol=1e-5, atol=1e-8, equal_nan=True)
            and np.allclose(rho, rho2, rtol=1e-6, atol=1e-8, equal_nan=True)
        ):
            raise AssertionError(f"kappa mismatch dense {k},{rho} vs lowrank {k2},{rho2}")

    # Must run before install() replaces the dense functions.
    check(10**9)
    check(10)


def install() -> None:
    """Route the probe's full-net κ through the low-rank form. Dense 256-d κ is unchanged."""
    orig_tau = probe.tau_from_fisher
    orig_u = probe.unchecked_operator
    orig_k = probe.kappa_rho_from_fu

    def tau_from_fisher(f, tau_scale):
        if isinstance(f, LowRankGram):
            return float(tau_scale) * f.mean_positive_eigenvalue()
        return orig_tau(f, tau_scale)

    def unchecked_operator(f, tau):
        if isinstance(f, LowRankGram):
            return _UOp(f, tau)
        return orig_u(f, tau)

    def kappa_rho_from_fu(w, u, m):
        if isinstance(u, _UOp):
            return kappa_rho_lowrank(w, u, m)
        return orig_k(w, u, m)

    probe.fullnet_m_and_fisher = fullnet_lowrank
    probe.tau_from_fisher = tau_from_fisher
    probe.unchecked_operator = unchecked_operator
    probe.kappa_rho_from_fu = kappa_rho_from_fu
