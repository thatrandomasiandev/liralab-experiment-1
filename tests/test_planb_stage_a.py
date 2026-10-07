"""Focused tests for blind Plan B Stage A scoring."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from nsd.planb_stage_a import (
    compute_ensemble_std,
    compute_reproduction,
    protocol_mismatches,
)


def _linear(weight: float, bias: float = 0.0) -> nn.Sequential:
    layer = nn.Linear(1, 1)
    with torch.no_grad():
        layer.weight.fill_(weight)
        layer.bias.fill_(bias)
    return nn.Sequential(layer, nn.Tanh()).eval()


def test_ensemble_std_is_mean_rowwise_population_std() -> None:
    models = [_linear(0.5), _linear(1.0), _linear(1.5)]
    rows = np.array([[-1.0], [0.25], [2.0]], dtype=np.float32)

    observed = compute_ensemble_std(models, rows)
    outputs = np.stack(
        [
            model(torch.from_numpy(rows)).detach().numpy().reshape(-1)
            for model in models
        ],
        axis=0,
    )
    expected = float(np.std(outputs.astype(np.float64), axis=0, ddof=0).mean())

    assert observed == pytest.approx(expected, rel=1e-15, abs=1e-15)


def test_reproduction_uses_r_seg_only_for_registered_fraction() -> None:
    models = [_linear(1.0), _linear(1.0), _linear(1.0)]
    n_pairs = 10
    pref = {
        "buffer_seg1": np.zeros((n_pairs, 2, 1), dtype=np.float32),
        "buffer_seg2": np.ones((n_pairs, 2, 1), dtype=np.float32),
        "buffer_label": np.ones((n_pairs, 1), dtype=np.float32),
        "r_seg1": np.ones((n_pairs, 1), dtype=np.float32),
        "r_seg2": np.zeros((n_pairs, 1), dtype=np.float32),
    }

    assert compute_reproduction(models, pref) == 1.0


def test_reproduction_is_null_below_min_pairs() -> None:
    models = [_linear(1.0), _linear(1.0), _linear(1.0)]
    n_pairs = 9
    pref = {
        "buffer_seg1": np.zeros((n_pairs, 2, 1), dtype=np.float32),
        "buffer_seg2": np.ones((n_pairs, 2, 1), dtype=np.float32),
        "buffer_label": np.ones((n_pairs, 1), dtype=np.float32),
        "r_seg1": np.ones((n_pairs, 1), dtype=np.float32),
        "r_seg2": np.zeros((n_pairs, 1), dtype=np.float32),
    }

    assert compute_reproduction(models, pref) is None


def _run(population: str, seed: int, torch_version: str) -> dict:
    return {
        "population": population,
        "run_versions": {
            "seed": seed,
            "hostname": f"host-{seed}",
            "torch": torch_version,
            "deterministic_cfg": True,
        },
    }


def test_protocol_comparison_ignores_seed_and_hostname() -> None:
    runs = [_run("arm_a", 1, "same"), _run("arm_b", 2, "same")]
    assert protocol_mismatches(runs) == []


def test_protocol_comparison_flags_cross_arm_difference() -> None:
    runs = [_run("arm_a", 1, "left"), _run("arm_b", 2, "right")]
    mismatches = protocol_mismatches(runs)
    assert [item["key"] for item in mismatches] == ["torch"]
