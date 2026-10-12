"""Extra synthetic flips on top of crowd labels.

PrefMoE (arXiv 2605.00384), HTML opened at https://arxiv.org/html/2605.00384v1 :
the noise section injects additional synthetic label flips at
Δp in {+0.1, +0.2, +0.3} on the natural crowd labels, and the same fraction of
non-tie labels is corrupted for every method. P7's secondary conditions are
+0.1 and +0.2. +0.3 is in PrefMoE and is not a Tier 2 condition.
"""

from __future__ import annotations

import numpy as np

PRIMARY_RATE = 0.0
SECONDARY_RATES = (0.1, 0.2)


def apply_extra_flips(labels: np.ndarray, rate: float, seed: int) -> np.ndarray:
    """Flip a ``rate`` fraction of non-tie labels. Ties (not 0 or 1) stay put."""
    y = np.asarray(labels).reshape(-1).copy()
    if rate < 0.0 or rate > 1.0:
        raise ValueError(f"flip rate must lie in [0, 1], got {rate}")
    hard = np.flatnonzero((y == 0) | (y == 1))
    n_flip = int(round(float(rate) * hard.size))
    if n_flip == 0:
        return y
    generator = np.random.Generator(np.random.PCG64(int(seed)))
    chosen = generator.choice(hard, size=n_flip, replace=False)
    y[chosen] = 1 - y[chosen]
    return y
