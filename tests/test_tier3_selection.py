"""Best-of-n selection matches the proxy when FLAP's bound is off or p is 0."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from nsd.flap import forward_reward
from nsd.rime import preference_cross_entropy, selection_masks, targets_from_labels, training_indices
from tier3.evaluate import evaluate_curve, gold_of_selection, select_indices
from tier3.methods import enslcb_scores, flap_scores, proxy_scores, rime_train_index
from tier3.proxy_head import fit_scalar_head


def _model() -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1))


def test_flap_off_and_zero_p_select_the_proxy():
    torch.manual_seed(0)
    model = _model()
    generator = np.random.Generator(np.random.PCG64(2))
    seg1 = generator.normal(size=(5, 2))
    seg2 = generator.normal(size=(5, 2))
    labels = np.array([0, 1, 0, 1, 0])
    query = generator.normal(size=(4, 2))
    pairs = (seg1, seg2)
    proxy = proxy_scores(model, query)
    off = flap_scores(model, query, pairs, labels, np.ones(5), bound="off", damping=1e-2)
    zero = flap_scores(model, query, pairs, labels, np.zeros(5), bound="bernstein_cs", damping=1e-2)
    assert off == pytest.approx(proxy)
    assert zero == pytest.approx(proxy)
    assert off == pytest.approx(forward_reward(model, query))
    method = np.stack([proxy[:2], proxy[2:]], axis=0)
    gold = np.array([[0.2, 0.9], [0.4, 0.1]])
    chosen = select_indices(method, 2)
    same = select_indices(np.stack([off[:2], off[2:]], axis=0), 2)
    assert chosen.tolist() == same.tolist()
    curve = evaluate_curve(method, gold, ns=(1, 2))
    assert gold_of_selection(gold, chosen).mean() == pytest.approx(curve[-1]["gold_mean"])


def test_rime_filter_uses_the_library_masks():
    predict = np.array([[0.99, 0.01], [0.01, 0.99], [0.6, 0.4]])
    labels = np.array([0, 0, 0])
    index, flip_index = rime_train_index(predict, labels, tau_lower=0.1, tau_upper=1.0)
    target = targets_from_labels(labels, 0.0, 0.0)
    scores = preference_cross_entropy(predict, target)
    _kept, flip, _excluded, _overlap, trust = selection_masks(scores, 0.1, 1.0)
    direct, direct_flip = training_indices(trust, flip)
    assert np.array_equal(index, direct)
    assert np.array_equal(flip_index, direct_flip)
    assert flip_index.tolist() == [1]


def test_enslcb_is_mean_minus_z_times_std():
    torch.manual_seed(0)
    models = []
    for _ in range(3):
        layer = nn.Linear(2, 1)
        models.append(layer)
    query = np.array([[0.2, -0.4], [1.0, 0.5]])
    got = enslcb_scores(models, query, z=1.64)
    stacked = np.stack([forward_reward(model, query) for model in models], axis=0)
    assert got == pytest.approx(stacked.mean(axis=0) - 1.64 * stacked.std(axis=0, ddof=0))


def test_scalar_head_fits_synthetic_features():
    torch.manual_seed(0)
    generator = np.random.Generator(np.random.PCG64(5))
    features = generator.normal(size=(8, 3))
    seg1 = np.arange(6)
    seg2 = np.arange(2, 8)
    labels = np.array([0, 1, 0, 1, 0, 1])
    model = fit_scalar_head(features, seg1, seg2, labels, seed=5, steps=3, lr=1e-2)
    assert tuple(model.weight.shape) == (1, 3)
