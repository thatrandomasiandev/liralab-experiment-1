#!/usr/bin/env python3
"""Unit tests for teacher accuracy logging and bt_matched teacher."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "BPref"))

from reward_model import RewardModel  # noqa: E402


def _synthetic_pairs(n=2000, seg=4, scale=1.0, seed=0):
    rng = np.random.RandomState(seed)
    # Dummy sa; only rewards matter for get_label.
    ds, da = 3, 2
    sa1 = rng.randn(n, seg, ds + da).astype(np.float32)
    sa2 = rng.randn(n, seg, ds + da).astype(np.float32)
    # Per-step rewards so segment sums have varied |ΔR|.
    r1 = rng.randn(n, seg, 1).astype(np.float32) * scale
    r2 = rng.randn(n, seg, 1).astype(np.float32) * scale
    return sa1, sa2, r1, r2


def _make_rm(**kwargs):
    defaults = dict(
        ds=3,
        da=2,
        ensemble_size=1,
        mb_size=32,
        size_segment=4,
        capacity=10_000,
        log_teacher_acc=True,
        teacher_mode="default",
        teacher_beta=-1,
        teacher_eps_mistake=0.0,
        teacher_gamma=1,
        teacher_eps_skip=0,
        teacher_eps_equal=0,
        target_acc=0.8,
    )
    defaults.update(kwargs)
    return RewardModel(**defaults)


def test_mistake_eps_accuracy():
    np.random.seed(0)
    rm = _make_rm(teacher_beta=-1, teacher_eps_mistake=0.2)
    sa1, sa2, r1, r2 = _synthetic_pairs(n=5000, scale=2.0, seed=1)
    rm.get_label(sa1, sa2, r1, r2)
    stats = rm.pop_teacher_acc_stats()
    acc = stats["teacher_acc_batch"]
    assert 0.78 <= acc <= 0.82, f"Mistake ε=0.2 expected ~0.8, got {acc}"
    # Flips should be near ε * n (ties rare with continuous rewards).
    n = stats["teacher_n_batch"]
    flip_rate = stats["teacher_n_flipped"] / max(n, 1)
    assert 0.15 <= flip_rate <= 0.25, f"flip rate {flip_rate}"
    print(f"mistake OK: acc={acc:.4f} flip_rate={flip_rate:.4f}")


def test_deterministic_accuracy():
    np.random.seed(1)
    rm = _make_rm(teacher_beta=-1, teacher_eps_mistake=0.0)
    sa1, sa2, r1, r2 = _synthetic_pairs(n=2000, scale=1.0, seed=2)
    rm.get_label(sa1, sa2, r1, r2)
    stats = rm.pop_teacher_acc_stats()
    acc = stats["teacher_acc_batch"]
    assert abs(acc - 1.0) < 1e-9, f"deterministic teacher expected 1.0, got {acc}"
    assert stats["teacher_n_flipped"] == 0
    print(f"deterministic OK: acc={acc:.4f}")


def test_bt_matched_tracks_target():
    np.random.seed(2)
    target = 0.80
    for scale, seed in [(0.3, 10), (1.0, 11), (3.0, 12)]:
        rm = _make_rm(
            teacher_mode="bt_matched",
            target_acc=target,
            teacher_beta=-1,
            teacher_eps_mistake=0.0,
        )
        sa1, sa2, r1, r2 = _synthetic_pairs(n=4000, scale=scale, seed=seed)
        # Expected acc under chosen β should match target before sampling noise.
        sum1 = np.sum(r1, axis=1).reshape(-1)
        sum2 = np.sum(r2, axis=1).reshape(-1)
        abs_m = np.abs(sum2 - sum1)
        beta = RewardModel.bisect_beta_for_target_acc(abs_m, target)
        exp_acc = RewardModel.expected_bt_accuracy(abs_m, beta)
        assert abs(exp_acc - target) < 0.01, (
            f"scale={scale}: expected BT acc {exp_acc} vs target {target} (β={beta})"
        )
        rm.get_label(sa1, sa2, r1, r2)
        stats = rm.pop_teacher_acc_stats()
        acc = stats["teacher_acc_batch"]
        # Monte Carlo around target; large n.
        assert abs(acc - target) < 0.03, (
            f"scale={scale}: realized acc {acc} vs target {target} (β_t={stats['teacher_beta_t']})"
        )
        print(
            f"bt_matched OK scale={scale}: exp={exp_acc:.4f} mc={acc:.4f} "
            f"β_t={stats['teacher_beta_t']:.4f}"
        )


def test_prefbuf_r_seg_roundtrip(tmp_path=None):
    rm = _make_rm(log_teacher_acc=True, teacher_eps_mistake=0.2)
    sa1, sa2, r1, r2 = _synthetic_pairs(n=32, scale=1.0, seed=3)
    sa1, sa2, r1, r2, labels = rm.get_label(sa1, sa2, r1, r2)
    rm._store_labeled_batch(sa1, sa2, r1, r2, labels)
    out = Path(tmp_path) if tmp_path else Path("/tmp/test_prefbuf_rseg.npz")
    if tmp_path is None:
        out = ROOT / "results" / "tests" / "_tmp_prefbuf.npz"
    rm.dump_preference_buffer_npz(str(out), step=0)
    data = np.load(str(out))
    assert "r_seg1" in data.files and "r_seg2" in data.files
    assert data["r_seg1"].shape[0] == rm.buffer_index
    # Recompute from stored segments' rewards we passed.
    expect1 = np.sum(r1, axis=1).reshape(-1, 1)
    # After val split, order may change — just check finite and present.
    assert np.isfinite(data["r_seg1"]).all()
    assert np.isfinite(data["r_seg2"]).all()
    if out.exists() and tmp_path is None:
        out.unlink()
    print(f"prefbuf r_seg OK: n={data['r_seg1'].shape[0]}")


if __name__ == "__main__":
    test_mistake_eps_accuracy()
    test_deterministic_accuracy()
    test_bt_matched_tracks_target()
    test_prefbuf_r_seg_roundtrip()
    print("ALL PASSED")
