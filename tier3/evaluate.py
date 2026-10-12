"""Best-of-n selection on a pool that was scored once.

``method_scores`` and ``gold_scores`` both have shape ``(n_prompts, pool)``.
For each ``n``, the selector looks at the first ``n`` columns and takes the
argmax. Ties keep the lowest index. The gold score of that column is the
reported number. ``kl_bon`` is attached from ``tier3.kl`` and is not fit
to the scores.
"""

from __future__ import annotations

import numpy as np

from tier3.kl import kl_bon
from tier3.models import BON_N


def select_indices(scores: np.ndarray, n: int) -> np.ndarray:
    """Argmax along the first ``n`` candidates of each prompt."""
    block = np.asarray(scores, dtype=np.float64)
    count = int(n)
    if block.ndim != 2:
        raise ValueError(f"scores must have shape (prompts, pool), got {block.shape}")
    if count < 1 or count > block.shape[1]:
        raise ValueError(f"n must be in 1..{block.shape[1]}, got {n}")
    return np.argmax(block[:, :count], axis=1)


def gold_of_selection(gold: np.ndarray, indices: np.ndarray) -> np.ndarray:
    grid = np.asarray(gold, dtype=np.float64)
    choice = np.asarray(indices, dtype=np.int64).reshape(-1)
    if grid.shape[0] != choice.shape[0]:
        raise ValueError("gold rows and selection indices differ")
    return grid[np.arange(choice.shape[0]), choice]


def evaluate_curve(
    method_scores: np.ndarray,
    gold_scores: np.ndarray,
    ns: tuple[int, ...] = BON_N,
) -> list[dict[str, float | int]]:
    """Gold mean of the selection, and ``KL_bon``, at each ``n``."""
    rows: list[dict[str, float | int]] = []
    for n in ns:
        chosen = gold_of_selection(gold_scores, select_indices(method_scores, n))
        rows.append({"n": int(n), "gold_mean": float(chosen.mean()), "kl_bon": kl_bon(int(n))})
    return rows
