"""MLP Bradley–Terry ensemble. Environment reward is not an input."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from nsd.flap import fit_preference_module, hard_label_index, kfold_flip_posterior

# Clean-Offline-RLHF rlhf/reward_model.py construct_ensemble, opened 2026-10-12:
# Sequential gen_net(H=256, n_layers=3, activation=tanh), ensemble_size default 3, lr=3e-4.
# gen_net uses LeakyReLU between linears and Tanh on the output.
UNI_RLHF_HIDDEN = 256
UNI_RLHF_LAYERS = 3
UNI_RLHF_LR = 3e-4
UNI_RLHF_ENSEMBLE = 3


def reward_mlp(in_dim: int, hidden: int, n_layers: int, device: str = "cpu") -> nn.Sequential:
    """Last linear then Tanh, so ``last_layer_grad`` can see the output nonlinearity."""
    if hidden < 1 or n_layers < 1:
        raise ValueError("hidden and n_layers must be positive")
    layers: list[nn.Module] = []
    width = int(in_dim)
    for _ in range(int(n_layers)):
        layers.extend([nn.Linear(width, int(hidden)), nn.LeakyReLU()])
        width = int(hidden)
    layers.extend([nn.Linear(width, 1), nn.Tanh()])
    return nn.Sequential(*layers).double().to(device)


def build_ensemble(
    in_dim: int,
    *,
    ensemble_size: int,
    hidden: int,
    n_layers: int,
    seed: int,
    device: str = "cpu",
) -> list[nn.Sequential]:
    models = []
    for member in range(int(ensemble_size)):
        torch.manual_seed(int(seed) + member)
        models.append(reward_mlp(in_dim, hidden, n_layers, device=device))
    return models


def hard_pairs(
    seg1: np.ndarray,
    seg2: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop ties. ``nsd.flap`` treats only labels 0 and 1 as hard."""
    _y, index = hard_label_index(labels)
    if index.size == 0:
        raise ValueError("preference training needs at least one hard label")
    y = np.asarray(labels, dtype=np.int64).reshape(-1)[index]
    return np.asarray(seg1)[index], np.asarray(seg2)[index], y


def train_ensemble(
    models: list[nn.Module],
    seg1: np.ndarray,
    seg2: np.ndarray,
    labels: np.ndarray,
    *,
    epochs: int,
    lr: float,
    seed: int,
) -> None:
    """One ``fit_preference_module`` step is one pass, matching an epoch when n > 256."""
    left, right, y = hard_pairs(seg1, seg2, labels)
    for member, model in enumerate(models):
        fit_preference_module(
            model,
            left,
            right,
            y,
            steps=int(epochs),
            lr=float(lr),
            seed=int(seed) + 1009 * (member + 1),
        )


def flip_posterior(
    seg1: np.ndarray,
    seg2: np.ndarray,
    labels: np.ndarray,
    *,
    in_dim: int,
    hidden: int,
    n_layers: int,
    seed: int,
    n_folds: int = 5,
    steps: int = 200,
    lr: float = UNI_RLHF_LR,
    annotator_ids: np.ndarray | None = None,
    device: str = "cpu",
):
    """``kfold_flip_posterior(..., mode='full')``. Annotator ids stay None when absent."""

    def build_model() -> nn.Sequential:
        return reward_mlp(in_dim, hidden, n_layers, device=device)

    return kfold_flip_posterior(
        np.asarray(seg1),
        np.asarray(seg2),
        np.asarray(labels),
        mode="full",
        n_folds=int(n_folds),
        seed=int(seed),
        build_model=build_model,
        steps=int(steps),
        lr=float(lr),
        annotator_ids=annotator_ids,
    )
