"""Bootstrap ε from Test 1 §a. One generator per call, reseeded."""

from __future__ import annotations

import numpy as np

from replica_test1p.spec import BOOTSTRAP_B, BOOTSTRAP_SEED, QUANTILE


def epsilon_from_logp(logp: np.ndarray) -> float:
    """ε = quantile_0.95 of |L_b − L_0| over B resamples with replacement."""
    values = np.asarray(logp, dtype=np.float64).reshape(-1)
    n = int(values.shape[0])
    if n == 0:
        raise ValueError("epsilon requires at least one valid pair")
    generator = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    baseline = float(values.sum())
    deltas = np.empty(BOOTSTRAP_B, dtype=np.float64)
    for draw in range(BOOTSTRAP_B):
        index = generator.choice(n, size=n, replace=True)
        resampled = float(values[index].sum())
        deltas[draw] = abs(resampled - baseline)
    return float(np.quantile(deltas, QUANTILE, method="linear"))
