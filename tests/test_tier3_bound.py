"""The Tier 3 wrapper matches nsd.flap's Bernstein bound."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from nsd.flap import (
    b_max_of,
    bernstein_width,
    flap_reward,
    forward_reward,
    hard_label_index,
    last_layer_grad,
    oriented_delta,
    precompute_bound,
    segment_sums_and_grads,
)
from tier3.bound import bernstein_cs


def _model() -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1))


def _data():
    generator = np.random.Generator(np.random.PCG64(0))
    seg1 = generator.normal(size=(6, 2))
    seg2 = generator.normal(size=(6, 2))
    labels = np.array([0, 1, 0, 1, 1, 0])
    query = generator.normal(size=(4, 2))
    return (seg1, seg2), labels, query


def _hard_delta(model: nn.Module, pairs, labels):
    y, index = hard_label_index(labels)
    _s0, _s1, g0, g1 = segment_sums_and_grads(model, pairs[0][index], pairs[1][index])
    return oriented_delta(g0, g1, y[index]), index


def test_zero_flip_probability_matches_proxy_reward():
    torch.manual_seed(0)
    model = _model()
    pairs, labels, query = _data()
    got = bernstein_cs(model, query, pairs, labels, np.zeros(labels.shape[0]), damping=1e-2)
    assert got == pytest.approx(forward_reward(model, query))


def test_wrapper_matches_library_bernstein():
    torch.manual_seed(0)
    model = _model()
    pairs, labels, query = _data()
    p = np.full(labels.shape[0], 0.4)
    got = bernstein_cs(model, query, pairs, labels, p, damping=1e-2)
    h, v, m, radius = precompute_bound(pairs, labels, p, model, 1e-2)
    library = flap_reward(model, query, v, m, bound="bernstein_cs", h=h, b_max=radius)
    grad = last_layer_grad(model, query)
    width = bernstein_width(grad, h, m, radius)
    delta, index = _hard_delta(model, pairs, labels)
    assert got == pytest.approx(library)
    assert got == pytest.approx(forward_reward(model, query) + grad @ v - width)
    assert radius == pytest.approx(b_max_of(delta, p[index], h))


def test_subthreshold_flip_probability_drops_the_range_term():
    torch.manual_seed(0)
    model = _model()
    pairs, labels, query = _data()
    p = np.full(labels.shape[0], 1e-4)
    got = bernstein_cs(model, query, pairs, labels, p, damping=1e-2)
    h, v, m, radius = precompute_bound(pairs, labels, p, model, 1e-2)
    grad = last_layer_grad(model, query)
    assert radius == 0.0
    assert got == pytest.approx(
        forward_reward(model, query) + grad @ v - bernstein_width(grad, h, m, radius)
    )
