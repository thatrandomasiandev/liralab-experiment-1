"""Bernstein stand-in: p = 0 matches the proxy, and the width uses the stated formula."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from nsd.flap import forward_reward, last_layer_grad, precompute, quadratic_form, quadratic_penalty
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


def test_zero_flip_probability_matches_proxy_reward():
    torch.manual_seed(0)
    model = _model()
    pairs, labels, query = _data()
    got = bernstein_cs(model, query, pairs, labels, np.zeros(labels.shape[0]), damping=1e-2)
    assert got == pytest.approx(forward_reward(model, query))


def test_bound_matches_the_bernstein_formula():
    torch.manual_seed(0)
    model = _model()
    pairs, labels, query = _data()
    p = np.full(labels.shape[0], 0.4)
    got = bernstein_cs(model, query, pairs, labels, p, damping=1e-2)
    h, v, m = precompute(pairs, labels, p, model, 1e-2)
    g = last_layer_grad(model, query)
    r_hat = forward_reward(model, query)
    h_inv = np.linalg.solve(h, np.eye(h.shape[0]))
    from nsd.flap import hard_label_index, oriented_delta, segment_sums_and_grads

    y, index = hard_label_index(labels)
    _s0, _s1, g0, g1 = segment_sums_and_grads(model, pairs[0][index], pairs[1][index])
    delta = oriented_delta(g0, g1, y[index])
    b_max = float(quadratic_penalty(delta, h_inv).max())
    b = quadratic_penalty(g, h_inv) * b_max
    sigma2 = np.maximum(quadratic_form(g, m), 0.0)
    width = math.log(20.0)
    rad = (b * width / 3.0) ** 2 + 2.0 * sigma2 * width
    expected = r_hat + g @ v - ((b / 3.0) * width + np.sqrt(rad))
    assert got == pytest.approx(expected)


def test_subthreshold_flip_probability_drops_the_range_term():
    torch.manual_seed(0)
    model = _model()
    pairs, labels, query = _data()
    p = np.full(labels.shape[0], 1e-4)
    got = bernstein_cs(model, query, pairs, labels, p, damping=1e-2)
    _h, v, m = precompute(pairs, labels, p, model, 1e-2)
    g = last_layer_grad(model, query)
    r_hat = forward_reward(model, query)
    sigma2 = np.maximum(quadratic_form(g, m), 0.0)
    width = math.log(20.0)
    penalty = np.sqrt(2.0 * sigma2 * width)
    assert got == pytest.approx(r_hat + g @ v - penalty)
