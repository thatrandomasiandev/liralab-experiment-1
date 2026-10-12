"""Full-model versus last-layer flip posteriors on a caller-supplied subset.

Both calls go through ``nsd.flap.kfold_flip_posterior``. Mode ``last_layer``
freezes the backbone and refits the last linear layer. The gap is the
absolute difference of the two flip probabilities, label by label.
"""

from __future__ import annotations

import numpy as np
import torch

from nsd.flap import kfold_flip_posterior


def full_versus_last_layer_gap(
    seg1: np.ndarray,
    seg2: np.ndarray,
    labels: np.ndarray,
    build_model,
    base_model: torch.nn.Module,
    *,
    n_folds: int = 5,
    seed: int = 0,
    steps: int = 20,
    lr: float = 3e-4,
) -> dict[str, np.ndarray | float]:
    """Mean and max ``|p_full - p_last_layer|`` on this subset."""
    full = kfold_flip_posterior(
        seg1,
        seg2,
        labels,
        mode="full",
        n_folds=n_folds,
        seed=seed,
        build_model=build_model,
        steps=steps,
        lr=lr,
    )
    last = kfold_flip_posterior(
        seg1,
        seg2,
        labels,
        mode="last_layer",
        n_folds=n_folds,
        seed=seed,
        build_model=build_model,
        steps=steps,
        lr=lr,
        base_model=base_model,
    )
    gap = np.abs(full.p - last.p)
    return {
        "mean_abs_gap": float(gap.mean()) if gap.size else float("nan"),
        "max_abs_gap": float(gap.max()) if gap.size else float("nan"),
        "p_full": full.p,
        "p_last": last.p,
        "gap": gap,
    }
