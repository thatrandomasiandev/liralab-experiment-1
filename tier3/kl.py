"""Analytical best-of-n KL.

Gao, Schulman, and Hilton (2023, arXiv:2210.10760) write: the KL distances
for BoN are computed analytically, ``KL_bon = log n - (n-1)/n``, citing
Stiennon et al. 2020, Appendix G.3. The log is natural. The same paper
reports the distance in nats.
"""

from __future__ import annotations

import math


def kl_bon(n: int) -> float:
    """``log(n) - (n - 1) / n`` for an integer ``n >= 1``."""
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"n must be an int, got {type(n).__name__}")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    return math.log(n) - (n - 1) / n
