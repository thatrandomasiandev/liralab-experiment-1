"""Permitted-array loader.

Forbidden keys raise before any zip member is opened. Whole-file SHA-256,
required by the manifest check, is a separate opaque byte hash and does not
decode arrays.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np

PREF_KEYS = frozenset({"buffer_seg1", "buffer_seg2", "buffer_label"})
ARCHIVE_KEYS = frozenset({"sa_flat", "episode_starts", "episode_lengths", "n_episodes"})
ALLOWED_KEYS = PREF_KEYS | ARCHIVE_KEYS
FORBIDDEN_KEYS = frozenset(
    {"r_seg1", "r_seg2", "val_r_seg1", "val_r_seg2", "r_flat", "targets"}
)


class ForbiddenKeyError(KeyError):
    """Caller asked for an array the pre-registration forbids."""


class UnpermittedKeyError(KeyError):
    """Caller asked for a key that is neither permitted nor on the forbid list."""


def is_forbidden(key: str) -> bool:
    return key in FORBIDDEN_KEYS or key.startswith("r_seg") or key.startswith("val_r_seg")


def _reject(keys: tuple[str, ...] | list[str]) -> None:
    for key in keys:
        if is_forbidden(key):
            raise ForbiddenKeyError(key)
    for key in keys:
        if key not in ALLOWED_KEYS:
            raise UnpermittedKeyError(key)


def load_allowed_npz(path: Path | str, keys: list[str] | tuple[str, ...]) -> dict[str, np.ndarray]:
    """Read only ``keys``. Forbidden or unknown keys raise before the zip is opened."""
    requested = list(keys)
    _reject(requested)
    out: dict[str, np.ndarray] = {}
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        for key in requested:
            member = key + ".npy"
            if member not in names:
                raise KeyError(key)
            with archive.open(member, "r") as handle:
                payload = handle.read()
            array = np.load(io.BytesIO(payload), allow_pickle=False)
            out[key] = array
    return out


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
