"""Physically read only the arrays Stage A is allowed to see.

Governing sentences, from ``results/GAUGE_TEST1_PREREG.md`` and the Test 1P
amendment:

- "prefbuf_190000.npz — use buffer_seg1, buffer_seg2, buffer_label only.
  Do not read r_seg1, r_seg2, val_r_seg*."
- "archive_170000.npz — fit archive. Use sa_flat, episode_starts,
  episode_lengths, n_episodes only. Do not read r_flat."
- "The analysis is forbidden to read ... prefbuf r_seg arrays (r_seg1, r_seg2,
  val_r_seg*); archive r_flat and targets."

Requesting a forbidden name raises before any byte of that array is read.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PREF_KEYS = ("buffer_seg1", "buffer_seg2", "buffer_label")
ARCHIVE_KEYS = ("sa_flat", "episode_starts", "episode_lengths", "n_episodes")
FORBIDDEN_EXACT = frozenset({"r_seg1", "r_seg2", "r_flat", "targets"})


class PermittedArrayError(KeyError):
    """Raised when a caller asks for an array Stage A must not read."""


def is_forbidden(key: str) -> bool:
    if key in FORBIDDEN_EXACT:
        return True
    if key.startswith("val_r_seg"):
        return True
    return False


def assert_permitted(key: str, kind: str) -> None:
    """Raise before any read if ``key`` is not on the allow-list for ``kind``."""
    if is_forbidden(key):
        raise PermittedArrayError(key)
    allowed = PREF_KEYS if kind == "pref" else ARCHIVE_KEYS
    if key not in allowed:
        raise PermittedArrayError(key)


def _member_name(names: list[str], key: str) -> str | None:
    suffix = f"{key}.npy"
    for name in names:
        if name.split("/")[-1] == suffix:
            return name
    return None


def read_npz_keys(path: Path, keys: tuple[str, ...] | list[str], *, kind: str) -> dict[str, np.ndarray]:
    """Read exactly ``keys`` from an npz. Forbidden or unknown keys raise first."""
    for key in keys:
        assert_permitted(key, kind)
    out: dict[str, np.ndarray] = {}
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        for key in keys:
            member = _member_name(names, key)
            if member is None:
                raise KeyError(key)
            raw = archive.read(member)
            out[key] = np.load(io.BytesIO(raw), allow_pickle=False)
    return out


def load_reward_member(path: Path) -> nn.Sequential:
    """B-Pref gen_net from a state dict. Input size is the first Linear's in_features.

    Quote: "Architecture of each member is B-Pref gen_net: three Linear →
    LeakyReLU blocks of width 256, then Linear → Tanh." The width and input
    size are taken from the checkpoint, not hardcoded.
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    cleaned = {}
    for key, value in state.items():
        name = key[7:] if str(key).startswith("module.") else key
        cleaned[name] = value
    weight_ids = sorted(int(key.split(".")[0]) for key in cleaned if key.endswith(".weight"))
    if len(weight_ids) < 2:
        raise ValueError(f"{path} has no Linear stack")
    layers: list[nn.Module] = []
    for i, idx in enumerate(weight_ids):
        weight = cleaned[f"{idx}.weight"]
        out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
        layers.append(nn.Linear(in_features, out_features))
        if i < len(weight_ids) - 1:
            layers.append(nn.LeakyReLU())
        else:
            layers.append(nn.Tanh())
    model = nn.Sequential(*layers)
    model.load_state_dict(cleaned)
    model.eval()
    return model
