"""Dense probe Fisher vs the low-rank form, on a tiny net. No Walker runs."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "results"))

from phase1_fullnet_lowrank import assert_matches_dense_probe  # noqa: E402


def test_lowrank_matches_dense_probe():
    assert_matches_dense_probe()
