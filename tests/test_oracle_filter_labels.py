"""With oracle_filter on, every stored label is the rational label."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "BPref"))

from reward_model import RewardModel  # noqa: E402


def _pairs(n: int = 80, seg: int = 4, seed: int = 1):
    rng = np.random.RandomState(seed)
    sa1 = rng.randn(n, seg, 5).astype(np.float32)
    sa2 = rng.randn(n, seg, 5).astype(np.float32)
    r1 = rng.randn(n, seg, 1).astype(np.float32)
    r2 = rng.randn(n, seg, 1).astype(np.float32)
    return sa1, sa2, r1, r2


def _make(oracle_filter: bool, val_fraction: float) -> RewardModel:
    return RewardModel(
        ds=3,
        da=2,
        ensemble_size=1,
        mb_size=32,
        size_segment=4,
        capacity=10_000,
        teacher_beta=-1,
        teacher_gamma=1,
        teacher_eps_mistake=0.2,
        teacher_eps_skip=0,
        teacher_eps_equal=0,
        val_fraction=val_fraction,
        oracle_filter=oracle_filter,
    )


def _rational(labels: np.ndarray, r1: np.ndarray, r2: np.ndarray) -> bool:
    labels = np.asarray(labels, dtype=np.float32).reshape(-1)
    left = np.asarray(r1, dtype=np.float32).reshape(-1)
    right = np.asarray(r2, dtype=np.float32).reshape(-1)
    use = np.isfinite(left) & np.isfinite(right) & (left != right)
    if not np.any(use):
        return False
    expected = (left[use] < right[use]).astype(np.float32)
    return bool(np.array_equal(labels[use], expected))


def _stored(rm: RewardModel):
    n_train = rm.buffer_index
    n_val = rm.val_index
    return (
        rm.buffer_label[:n_train],
        rm.buffer_r_seg1[:n_train],
        rm.buffer_r_seg2[:n_train],
        rm.val_label[:n_val],
        rm.val_r_seg1[:n_val],
        rm.val_r_seg2[:n_val],
    )


def test_oracle_filter_stores_only_rational_labels():
    torch.manual_seed(0)
    rm_off = _make(False, 0.0)
    torch.manual_seed(0)
    rm_on = _make(True, 0.2)
    sa1, sa2, r1, r2 = _pairs()

    np.random.seed(4)
    off = rm_off.get_label(sa1, sa2, r1, r2, record_stats=False)
    np.random.seed(4)
    on = rm_on.get_label(sa1, sa2, r1, r2, record_stats=False)

    off_labels = np.asarray(off[4]).reshape(-1)
    off_r1 = np.sum(off[2], axis=1).reshape(-1)
    off_r2 = np.sum(off[3], axis=1).reshape(-1)
    disagree = (off_r1 != off_r2) & (
        off_labels != (off_r1 < off_r2).astype(off_labels.dtype)
    )
    assert int(np.sum(disagree)) > 0
    assert len(on[4]) < len(off[4])
    assert len(on[4]) > 0

    rm_on._store_labeled_batch(*on)
    train_y, train_r1, train_r2, val_y, val_r1, val_r2 = _stored(rm_on)
    assert train_y.shape[0] + val_y.shape[0] == len(on[4])
    assert val_y.shape[0] > 0
    assert _rational(train_y, train_r1, train_r2)
    assert _rational(val_y, val_r1, val_r2)
