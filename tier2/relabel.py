"""Relabel transitions with r̂, FLAP, ZHU, SANDWICH, ENSLCB, and RIME-offline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch.nn as nn

from nsd.flap import (
    Z_DEFAULT,
    ensemble_corrected_reward,
    forward_reward,
    hard_label_index,
    influence_bundle,
    oriented_delta,
    segment_sums_and_grads,
)
from tier2.bound import BOUND_IMPLEMENTATION, score_bernstein_cs
from tier2.reward import UNI_RLHF_ENSEMBLE, UNI_RLHF_HIDDEN, UNI_RLHF_LAYERS, UNI_RLHF_LR
from tier2.reward import build_ensemble, flip_posterior, train_ensemble
from tier2.rime_offline import ensemble_mean_reward, train_rime_offline

METHODS = ("r_hat", "flap", "zhu", "sandwich", "enslcb", "rime_offline")


@dataclass(frozen=True)
class RelabelResult:
    rewards: dict[str, np.ndarray]
    p: np.ndarray
    bound_implementation: str
    correction: bool


def _mean_reward(models: list[nn.Module], features: np.ndarray) -> np.ndarray:
    stacked = np.stack([forward_reward(model, features) for model in models], axis=0)
    return stacked.mean(axis=0)


def _member_parts(model: nn.Module, seg1: np.ndarray, seg2: np.ndarray, labels: np.ndarray, p: np.ndarray):
    _y, index = hard_label_index(labels)
    state = influence_bundle((seg1, seg2), labels, p, model)
    _s0, _s1, g0, g1 = segment_sums_and_grads(model, np.asarray(seg1)[index], np.asarray(seg2)[index])
    delta = oriented_delta(g0, g1, np.asarray(labels).reshape(-1)[index])
    return state, delta, np.asarray(p, dtype=np.float64).reshape(-1)[index]


def relabel_transitions(
    features: np.ndarray,
    seg1: np.ndarray,
    seg2: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
    correction: bool = True,
    p_override: np.ndarray | None = None,
    ensemble_size: int = UNI_RLHF_ENSEMBLE,
    hidden: int = UNI_RLHF_HIDDEN,
    n_layers: int = UNI_RLHF_LAYERS,
    lr: float = UNI_RLHF_LR,
    epochs: int = 50,
    n_folds: int = 5,
    fold_steps: int = 200,
    rime_updates: int = 50,
    z: float = Z_DEFAULT,
    train: bool = True,
    models: list[nn.Module] | None = None,
    device: str = "cpu",
) -> RelabelResult:
    """Score each transition. ``correction=False`` or ``p=0`` makes FLAP equal r̂.

    RIME-offline filters labels while its own ensemble trains, then returns that
    ensemble's plain mean reward. It does not read environment reward.
    """
    rows = np.asarray(features, dtype=np.float64)
    if rows.ndim != 2:
        raise ValueError("features must have shape (n, d)")
    in_dim = int(seg1.shape[-1])
    if models is None:
        models = build_ensemble(
            in_dim,
            ensemble_size=ensemble_size,
            hidden=hidden,
            n_layers=n_layers,
            seed=seed,
            device=device,
        )
    if train:
        train_ensemble(models, seg1, seg2, labels, epochs=epochs, lr=lr, seed=seed)
    if p_override is None and correction:
        posterior = flip_posterior(
            seg1,
            seg2,
            labels,
            in_dim=in_dim,
            hidden=hidden,
            n_layers=n_layers,
            seed=seed,
            n_folds=n_folds,
            steps=fold_steps,
            lr=lr,
            device=device,
        )
        p = np.asarray(posterior.p, dtype=np.float64)
    elif p_override is None:
        p = np.zeros(np.asarray(labels).reshape(-1).shape[0], dtype=np.float64)
    else:
        p = np.asarray(p_override, dtype=np.float64).reshape(-1)
    r_hat = _mean_reward(models, rows)
    states = []
    flap_parts = []
    for model in models:
        state, delta, p_hard = _member_parts(model, seg1, seg2, labels, p)
        states.append(state)
        if correction:
            flap_parts.append(score_bernstein_cs(model, rows, state.H, state.v, state.M, delta, p_hard))
        else:
            flap_parts.append(forward_reward(model, rows))
    flap = np.mean(np.stack(flap_parts, axis=0), axis=0)
    zhu = ensemble_corrected_reward(models, states, rows, z=z, comparator="zhu")
    sandwich = ensemble_corrected_reward(models, states, rows, z=z, comparator="sandwich")
    enslcb = ensemble_corrected_reward(models, states, rows, z=z, comparator="enslcb")
    rime_models = build_ensemble(
        in_dim,
        ensemble_size=ensemble_size,
        hidden=hidden,
        n_layers=n_layers,
        seed=int(seed) + 404,
        device=device,
    )
    if train:
        train_rime_offline(
            rime_models,
            seg1,
            seg2,
            labels,
            updates=rime_updates,
            lr=lr,
            seed=int(seed) + 404,
        )
    rime = ensemble_mean_reward(rime_models, rows)
    return RelabelResult(
        rewards={
            "r_hat": r_hat,
            "flap": flap,
            "zhu": zhu,
            "sandwich": sandwich,
            "enslcb": enslcb,
            "rime_offline": rime,
        },
        p=p,
        bound_implementation=BOUND_IMPLEMENTATION,
        correction=bool(correction),
    )
