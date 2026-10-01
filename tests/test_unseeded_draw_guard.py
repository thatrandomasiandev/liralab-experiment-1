"""The unseeded-draw guard flags a test whose pass depends on an unseeded draw."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from check_unseeded_draws import findings_in_source, scan_repo  # noqa: E402


def test_flags_unseeded_linear_and_accepts_a_fixed_seed():
    src = """
import torch
from torch import nn

def test_bad():
    layer = nn.Linear(2, 2)
    assert layer.weight.sum() != 0 or True

def test_seeded():
    torch.manual_seed(0)
    layer = nn.Linear(2, 2)
    assert layer.weight.shape == (2, 2)
"""
    found = findings_in_source(src, "toy.py")
    assert any("test_bad" in item and "Linear" in item for item in found)
    assert not any("test_seeded" in item for item in found)


def test_overwritten_weights_are_not_a_live_draw():
    src = """
import torch
from torch import nn

def helper():
    layer = nn.Linear(1, 1)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.0]]))
        layer.bias.zero_()
    return layer

def test_uses_helper():
    model = helper()
    assert model is not None
"""
    assert findings_in_source(src, "toy.py") == []


def test_caller_seed_covers_a_nested_constructor():
    src = """
import torch
from torch import nn

def test_nested():
    torch.manual_seed(0)

    def tiny():
        return nn.Linear(3, 1)

    def check():
        return tiny()

    check()
"""
    assert findings_in_source(src, "toy.py") == []


def test_repo_tests_have_no_unseeded_draw():
    assert scan_repo(ROOT) == []
