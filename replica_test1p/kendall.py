"""Kendall τ-b from Test 1 §b.

The displayed formula is

    τ_b = (C − D) / sqrt( (C + D + T_x) (C + D + T_y) )

with joint ties (x and y both tied) skipped. Concordant means the product of
the two differences is positive, so a pair that moves down in both coordinates
counts as concordant.
"""

from __future__ import annotations

import numpy as np


def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float | None:
    """Return τ-b, or None when the denominator is 0."""
    xs = np.asarray(x, dtype=np.float64).reshape(-1)
    ys = np.asarray(y, dtype=np.float64).reshape(-1)
    n = int(xs.shape[0])
    if ys.shape[0] != n or n < 2:
        return None
    if not np.isfinite(xs).all() or not np.isfinite(ys).all():
        return None
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n - 1):
        dx = xs[i + 1 :] - xs[i]
        dy = ys[i + 1 :] - ys[i]
        both = (dx == 0.0) & (dy == 0.0)
        ties_x += int(np.count_nonzero((dx == 0.0) & ~both))
        ties_y += int(np.count_nonzero((dy == 0.0) & ~both))
        product = dx * dy
        concordant += int(np.count_nonzero(product > 0.0))
        discordant += int(np.count_nonzero(product < 0.0))
    left = concordant + discordant + ties_x
    right = concordant + discordant + ties_y
    if left == 0 or right == 0:
        return None
    return (concordant - discordant) / float(np.sqrt(left * right))


def chi_tau_from_tau(tau: float | None) -> float | None:
    if tau is None:
        return None
    value = (1.0 - float(tau)) / 2.0
    if not np.isfinite(value):
        return None
    return float(value)
