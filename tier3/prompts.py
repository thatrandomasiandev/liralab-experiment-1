"""Train/eval prompt split. The AlpacaFarm files are loaded by Josh, not here."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from tier3.models import EVAL_FRACTION, SPLIT_SEED


def split_prompts(
    ids: Sequence[str],
    *,
    seed: int = SPLIT_SEED,
    eval_fraction: float = EVAL_FRACTION,
) -> tuple[list[str], list[str]]:
    """Return ``(train, eval)`` from a seeded shuffle of ``ids``.

    The eval set is the prefix of the permutation, size ``round(n * fraction)``.
    The same seed and the same id list always produce the same two lists.
    """
    items = [str(item) for item in ids]
    n = len(items)
    if not 0.0 <= float(eval_fraction) <= 1.0:
        raise ValueError(f"eval_fraction must be in [0, 1], got {eval_fraction}")
    generator = np.random.Generator(np.random.PCG64(int(seed)))
    order = np.arange(n)
    generator.shuffle(order)
    n_eval = int(round(n * float(eval_fraction)))
    eval_at = set(order[:n_eval].tolist())
    train: list[str] = []
    held: list[str] = []
    for index, item in enumerate(items):
        if index in eval_at:
            held.append(item)
        else:
            train.append(item)
    return train, held


def subset_ids(ids: Sequence[str], fraction: float, *, seed: int = SPLIT_SEED) -> list[str]:
    """First ``round(n * fraction)`` ids of a seeded shuffle. At least one if ``n > 0``."""
    items = [str(item) for item in ids]
    n = len(items)
    if n == 0:
        return []
    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    generator = np.random.Generator(np.random.PCG64(int(seed)))
    order = np.arange(n)
    generator.shuffle(order)
    take = max(1, int(round(n * float(fraction))))
    return [items[int(i)] for i in order[:take]]
