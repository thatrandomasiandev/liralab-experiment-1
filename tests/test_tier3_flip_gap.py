"""Full versus last-layer flip probabilities on a synthetic subset."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from tier3.flip_gap import full_versus_last_layer_gap


def _build() -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(3, 4), nn.Tanh(), nn.Linear(4, 1))


def test_gap_is_finite_and_repeatable():
    torch.manual_seed(0)
    base = _build()
    generator = np.random.Generator(np.random.PCG64(1))
    seg1 = generator.normal(size=(8, 3))
    seg2 = generator.normal(size=(8, 3))
    labels = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    kwargs = {"n_folds": 2, "seed": 0, "steps": 4, "lr": 1e-2}
    first = full_versus_last_layer_gap(seg1, seg2, labels, _build, base, **kwargs)
    second = full_versus_last_layer_gap(seg1, seg2, labels, _build, base, **kwargs)
    assert first["p_full"].shape == (8,)
    assert np.isfinite(first["mean_abs_gap"])
    assert first["mean_abs_gap"] == second["mean_abs_gap"]
    assert np.allclose(first["p_full"], second["p_full"])
    assert np.allclose(first["p_last"], second["p_last"])
    assert np.all((first["p_full"] >= 0.0) & (first["p_full"] <= 1.0))
    assert np.all((first["p_last"] >= 0.0) & (first["p_last"] <= 1.0))
