"""Plan B's narrow preference-buffer permission for reproduction scoring."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from nsd.permitted_loader import (
    PLANB_PREF_KEYS,
    PermittedArrayError,
    read_npz_keys,
)


def _write_prefbuf(path: Path) -> None:
    np.savez(
        path,
        buffer_seg1=np.zeros((2, 2, 3), dtype=np.float32),
        buffer_seg2=np.ones((2, 2, 3), dtype=np.float32),
        buffer_label=np.array([[0.0], [1.0]], dtype=np.float32),
        r_seg1=np.array([[9.0], [8.0]], dtype=np.float32),
        r_seg2=np.array([[7.0], [10.0]], dtype=np.float32),
        val_r_seg1=np.array([[101.0]], dtype=np.float32),
        val_r_seg2=np.array([[102.0]], dtype=np.float32),
        r_flat=np.array([[103.0]], dtype=np.float32),
        targets=np.array([104.0], dtype=np.float32),
    )


def test_planb_pref_reads_exactly_the_five_authorized_arrays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "prefbuf_190000.npz"
    _write_prefbuf(path)
    read_members: list[str] = []
    real_read = zipfile.ZipFile.read

    def spy(self, name, pwd=None):
        read_members.append(name)
        return real_read(self, name, pwd)

    monkeypatch.setattr(zipfile.ZipFile, "read", spy)
    loaded = read_npz_keys(path, PLANB_PREF_KEYS, kind="planb_pref")

    assert tuple(loaded) == PLANB_PREF_KEYS
    assert {Path(name).stem for name in read_members} == set(PLANB_PREF_KEYS)
    assert not {"val_r_seg1", "val_r_seg2", "r_flat", "targets"} & set(loaded)


@pytest.mark.parametrize("key", ["val_r_seg1", "val_r_seg2", "r_flat", "targets"])
def test_planb_pref_rejects_forbidden_arrays_before_any_member_read(
    key: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "prefbuf_190000.npz"
    _write_prefbuf(path)
    read_members: list[str] = []
    real_read = zipfile.ZipFile.read

    def spy(self, name, pwd=None):
        read_members.append(name)
        return real_read(self, name, pwd)

    monkeypatch.setattr(zipfile.ZipFile, "read", spy)
    with pytest.raises(PermittedArrayError):
        read_npz_keys(path, ("buffer_label", key), kind="planb_pref")

    assert read_members == []


@pytest.mark.parametrize("kind", ["pref", "archive", "unknown"])
@pytest.mark.parametrize("key", ["r_seg1", "r_seg2"])
def test_r_seg_exception_is_planb_pref_only(
    kind: str, key: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "prefbuf_190000.npz"
    _write_prefbuf(path)
    read_members: list[str] = []
    real_read = zipfile.ZipFile.read

    def spy(self, name, pwd=None):
        read_members.append(name)
        return real_read(self, name, pwd)

    monkeypatch.setattr(zipfile.ZipFile, "read", spy)
    with pytest.raises(PermittedArrayError):
        read_npz_keys(path, (key,), kind=kind)

    assert read_members == []
