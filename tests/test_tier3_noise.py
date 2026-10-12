"""Label noise on synthetic gold scores. No model is loaded."""

from __future__ import annotations

import numpy as np
import pytest

from nsd.bt import expected_bt_accuracy, label_bt_matched, label_mistake
from tier3.noise import (
    bt_probability,
    clean_labels,
    hard_pair_bt_temperature,
    matched_accuracy,
    mistake_labels,
    score_gap,
)


def test_clean_and_mistake_match_the_tier1_teacher():
    score_a = np.array([0.0, 1.0, -0.2, 0.4, 0.0])
    score_b = np.array([0.5, 1.0, 0.2, -1.0, 0.3])
    gap = score_gap(score_a, score_b)
    clean = clean_labels(score_a, score_b, np.random.Generator(np.random.PCG64(4)))
    assert np.array_equal(clean, label_mistake(gap, np.random.Generator(np.random.PCG64(4)), 0.0))
    noisy = mistake_labels(score_a, score_b, np.random.Generator(np.random.PCG64(9)), eps=0.2)
    assert np.array_equal(noisy, label_mistake(gap, np.random.Generator(np.random.PCG64(9)), 0.2))


def test_hard_pair_temperature_targets_eighty_percent():
    score_a = np.linspace(-1.5, 1.5, 15)
    score_b = np.linspace(1.5, -1.5, 15)
    labels, beta, temperature = hard_pair_bt_temperature(
        score_a,
        score_b,
        np.random.Generator(np.random.PCG64(3)),
    )
    direct, beta_direct = label_bt_matched(
        score_gap(score_a, score_b),
        np.random.Generator(np.random.PCG64(3)),
        0.8,
    )
    assert np.array_equal(labels, direct)
    assert beta == pytest.approx(beta_direct)
    assert temperature == pytest.approx(1.0 / beta)
    assert matched_accuracy(score_a, score_b, beta) == pytest.approx(0.8, abs=1e-3)
    gap = score_gap(score_a, score_b)
    nontie = np.abs(gap[gap != 0.0])
    assert expected_bt_accuracy(nontie, beta) == pytest.approx(0.8, abs=1e-3)
    assert bt_probability(score_a, score_b, beta=beta).shape == score_a.shape
