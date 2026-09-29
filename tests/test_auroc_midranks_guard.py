"""Guard: AUROC must use midranks; sequential ranks inflate under gated nan→0 ties.

C6 reported κ_gated AUROC=0.945 via sim_c5.bootstrap_auroc, which assigns
arange ranks without tie midranks. With many identical 0 scores (undefined
gated → use_nan_as_zero), that path systematically inflates AUROC vs Mann–Whitney
midranks (nsd.stats.auroc / independent replicator ~0.53).
"""
from __future__ import annotations

import numpy as np

from nsd.stats import auroc


def _sequential_rank_auroc(pos, neg) -> float:
    """Replica of sim_c5.auroc_scores (no midranks)."""
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    sum_pos = float(ranks[labels == 1].sum())
    return (sum_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def test_midrank_auroc_not_inflated_by_zero_ties():
    pos = np.array([0.0] * 100 + [0.8] * 60)
    neg = np.array([0.0] * 80)
    mid = auroc(pos, neg)
    broken = _sequential_rank_auroc(pos, neg)
    assert mid < 0.75
    assert broken > 0.90  # can-it-fire: broken path looks like a PASS (≥0.8)
    assert broken - mid > 0.15


def test_library_auroc_matches_known_no_tie_case():
    pos = np.array([1.0, 2.0, 3.0])
    neg = np.array([0.0, 0.5, 0.2])
    assert abs(auroc(pos, neg) - 1.0) < 1e-12
