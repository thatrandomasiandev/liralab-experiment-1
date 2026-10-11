"""Phase-2 flip-audit allow-lists. Reward keys are refused before any read."""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from nsd.permitted_loader import (
    PHASE2_ARCHIVE_KEYS,
    PHASE2_PREF_KEYS,
    PermittedArrayError,
    read_npz_keys,
)


def _write_pref(path: Path) -> None:
    np.savez(
        path,
        buffer_seg1=np.zeros((2, 2, 3), dtype=np.float32),
        buffer_seg2=np.ones((2, 2, 3), dtype=np.float32),
        buffer_label=np.array([[0.0], [1.0]], dtype=np.float32),
        r_seg1=np.array([[1.0], [2.0]], dtype=np.float32),
        r_seg2=np.array([[0.5], [4.0]], dtype=np.float32),
        val_r_seg1=np.array([[9.0]], dtype=np.float32),
        val_r_seg2=np.array([[8.0]], dtype=np.float32),
        r_flat=np.array([[7.0]], dtype=np.float32),
        targets=np.array([6.0], dtype=np.float32),
    )


def _write_archive(path: Path) -> None:
    np.savez(
        path,
        sa_flat=np.zeros((4, 3), dtype=np.float32),
        episode_starts=np.array([0], dtype=np.int64),
        episode_lengths=np.array([4], dtype=np.int32),
        n_episodes=np.int64(1),
        r_flat=np.ones((4, 1), dtype=np.float32),
        targets=np.array([5.0], dtype=np.float32),
    )


def _spy(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    read_members: list[str] = []
    real_read = zipfile.ZipFile.read

    def spy(self, name, pwd=None):
        read_members.append(name)
        return real_read(self, name, pwd)

    monkeypatch.setattr(zipfile.ZipFile, "read", spy)
    return read_members


def test_phase2_pref_reads_the_five_train_buffer_arrays(tmp_path: Path, monkeypatch):
    path = tmp_path / "prefbuf_10000.npz"
    _write_pref(path)
    read_members = _spy(monkeypatch)
    loaded = read_npz_keys(path, PHASE2_PREF_KEYS, kind="phase2_pref")
    assert tuple(loaded) == PHASE2_PREF_KEYS
    assert {Path(name).stem for name in read_members} == set(PHASE2_PREF_KEYS)


@pytest.mark.parametrize("key", ["val_r_seg1", "val_r_seg2", "r_flat", "targets"])
def test_phase2_pref_refuses_reward_keys_before_any_read(
    key: str, tmp_path: Path, monkeypatch
):
    path = tmp_path / "prefbuf_10000.npz"
    _write_pref(path)
    read_members = _spy(monkeypatch)
    with pytest.raises(PermittedArrayError):
        read_npz_keys(path, ("buffer_label", key), kind="phase2_pref")
    assert read_members == []


def test_phase2_archive_reads_state_action_structure_only(tmp_path: Path, monkeypatch):
    path = tmp_path / "archive_30000.npz"
    _write_archive(path)
    read_members = _spy(monkeypatch)
    loaded = read_npz_keys(path, PHASE2_ARCHIVE_KEYS, kind="phase2_archive")
    assert tuple(loaded) == PHASE2_ARCHIVE_KEYS
    assert "r_flat" not in loaded
    assert {Path(name).stem for name in read_members} == set(PHASE2_ARCHIVE_KEYS)


@pytest.mark.parametrize("key", ["r_flat", "targets"])
def test_phase2_archive_refuses_reward_keys_before_any_read(
    key: str, tmp_path: Path, monkeypatch
):
    path = tmp_path / "archive_30000.npz"
    _write_archive(path)
    read_members = _spy(monkeypatch)
    with pytest.raises(PermittedArrayError):
        read_npz_keys(path, ("sa_flat", key), kind="phase2_archive")
    assert read_members == []
