"""Proxy-label noise. Synthetic scores only. No live reward model.

The three conditions mirror Tier 1 through ``nsd.bt``:

- ``eps = 0`` is ``label_mistake`` with no flips (the sign of the gold gap).
- Mistake ``eps = 0.2`` is the same teacher with flips.
- The 80% condition is ``label_bt_matched``. Beta is bisected so the expected
  accuracy on the absolute gaps is 0.80. Temperature is ``1 / beta``.
  Large gaps stay mostly correct, so the noise sits on the hard pairs.

``bt_probability`` is ``sigmoid(beta * (score_b - score_a))``, the Tier 1
probability that response B is preferred.
"""

from __future__ import annotations

import numpy as np

from nsd.bt import expected_bt_accuracy, label_bt_matched, label_mistake, sigmoid

from tier3.models import BT_TARGET_ACC, MISTAKE_EPS


def score_gap(score_a: np.ndarray, score_b: np.ndarray) -> np.ndarray:
    """``score_b - score_a``. Positive means B is the gold-preferred response."""
    return np.asarray(score_b, dtype=np.float64) - np.asarray(score_a, dtype=np.float64)


def bt_probability(score_a: np.ndarray, score_b: np.ndarray, beta: float = 1.0) -> np.ndarray:
    """Probability that B beats A under a Bradley-Terry model with scale ``beta``."""
    return sigmoid(float(beta) * score_gap(score_a, score_b))


def clean_labels(score_a: np.ndarray, score_b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mistake teacher at ``eps = 0``. Ties are a fair coin, as in ``nsd.bt``."""
    return label_mistake(score_gap(score_a, score_b), rng, 0.0)


def mistake_labels(
    score_a: np.ndarray,
    score_b: np.ndarray,
    rng: np.random.Generator,
    eps: float = MISTAKE_EPS,
) -> np.ndarray:
    """Mistake teacher. ``eps = 0.2`` is the Tier 3 noisy condition."""
    return label_mistake(score_gap(score_a, score_b), rng, float(eps))


def hard_pair_bt_temperature(
    score_a: np.ndarray,
    score_b: np.ndarray,
    rng: np.random.Generator,
    target_acc: float = BT_TARGET_ACC,
) -> tuple[np.ndarray, float, float]:
    """Accuracy-matched BT labels, the fitted beta, and temperature ``1/beta``.

    Returns ``(labels, beta, temperature)``. A non-finite beta becomes
    temperature ``nan`` and is left as ``nsd.bt`` returned it.
    """
    labels, beta = label_bt_matched(score_gap(score_a, score_b), rng, float(target_acc))
    if beta == 0.0 or beta != beta:
        temperature = float("nan")
    else:
        temperature = float(1.0 / beta)
    return labels, float(beta), temperature


def matched_accuracy(score_a: np.ndarray, score_b: np.ndarray, beta: float) -> float:
    """Expected accuracy of ``beta`` on the non-tied absolute gaps."""
    gap = score_gap(score_a, score_b)
    return expected_bt_accuracy(np.abs(gap[gap != 0.0]), float(beta))
