"""Rules for the flip-correction ceiling. No Stoc archive is opened."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("flap_ceiling", ROOT / "tools" / "flap_ceiling.py")
ceiling = importlib.util.module_from_spec(spec)
sys.modules["flap_ceiling"] = ceiling
spec.loader.exec_module(ceiling)

from nsd.flap import FOLD_LR_DEFAULT, FOLD_STEPS_DEFAULT  # noqa: E402


def test_phase2_and_locked_files_are_refused():
    with pytest.raises(RuntimeError):
        ceiling.assert_ceiling_path(Path("results/phase2/stage_a.npz"))
    with pytest.raises(RuntimeError):
        ceiling.assert_ceiling_path(Path("results/flap_replay/PLAN.md"))
    with pytest.raises(RuntimeError):
        ceiling.assert_ceiling_path(Path("results/flap_replay/REPORT.md"))
    with pytest.raises(RuntimeError):
        ceiling.assert_ceiling_path(Path("results/flap_replay/diagnostic/DIAGNOSTIC.md"))
    with pytest.raises(RuntimeError):
        ceiling.assert_ceiling_path(Path("results/flap_replay/diagnostic/CEILING_PLAN.md"))


def test_corrected_labels_change_only_trained_flips():
    labels = ceiling.training_labels(
        np.array([0.0, 1.0, 1.0, np.nan]),
        np.array([1.0, 0.0, 1.0, 2.0]),
        np.array([2.0, 5.0, 1.0, 3.0]),
    )
    assert labels["index"].tolist() == [0, 1, 2]
    assert labels["stored"].tolist() == [0, 1, 1]
    assert labels["corrected"].tolist() == [1, 1, 1]
    assert labels["n_flip"] == 1
    assert labels["n_changed"] == 1
    assert labels["n_untrained_flips"] == 0


def test_a_soft_flip_is_counted_and_not_trained():
    labels = ceiling.training_labels(
        np.array([0.4]),
        np.array([0.0]),
        np.array([1.0]),
    )
    assert labels["n_hard"] == 0
    assert labels["n_flip"] == 1
    assert labels["n_changed"] == 0
    assert labels["n_untrained_flips"] == 1


def test_reading_is_strict_and_a_gap_is_not_an_answer():
    no = ceiling.apply_reading({"rhat": 0.4, "stored_refit": 0.5, "corrected_refit": 0.4}, False)
    assert no["answer"] == "no"
    assert no["corrected_clears_rhat"] is False
    correction = ceiling.apply_reading({"rhat": 0.2, "stored_refit": 0.3, "corrected_refit": 0.5}, False)
    assert correction["answer"] == "yes"
    assert correction["effect"] == "correction"
    refit = ceiling.apply_reading({"rhat": 0.2, "stored_refit": 0.6, "corrected_refit": 0.5}, False)
    assert refit["answer"] == "yes"
    assert refit["effect"] == "refit"
    gap = ceiling.apply_reading({"rhat": 0.2, "stored_refit": 0.3, "corrected_refit": 0.5}, True)
    assert gap["evaluated"] is False
    assert gap["answer"] is None
    missing = ceiling.apply_reading({"rhat": 0.2, "stored_refit": None, "corrected_refit": 0.5}, False)
    assert missing["evaluated"] is False


def test_strict_mean_refuses_a_missing_seed():
    assert ceiling.strict_mean([0.2, None, 0.4]) is None
    assert ceiling.strict_mean([0.2, 0.4]) == pytest.approx(0.3)


def test_wiring_check_flags_a_missing_step_and_a_large_delta():
    committed = [
        {"step": 210000, "spearman": {"rhat": 0.5}},
        {"step": 230000, "spearman": {"rhat": 0.25}},
    ]
    ok = ceiling.wiring_check({210000: 0.5, 230000: 0.25 + 1e-8}, committed)
    assert ok["ok"] is True
    drifted = ceiling.wiring_check({210000: 0.5, 230000: 0.4}, committed)
    assert drifted["ok"] is False
    missing = ceiling.wiring_check({210000: 0.5}, committed)
    assert missing["ok"] is False
    assert missing["missing_steps"] == [230000]


def test_refit_keeps_the_trunk_and_uses_the_q6_fitter(monkeypatch):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(1, 2), nn.Tanh(), nn.Linear(2, 1))
    trunk = model[0].weight.detach().clone()
    calls = []

    def _spy(module, seg1, seg2, labels, *, steps, lr, seed):
        calls.append({"steps": steps, "lr": lr, "seed": seed, "n": int(np.asarray(labels).size)})
        last = module[-1]
        with torch.no_grad():
            last.weight.add_(0.1)

    monkeypatch.setattr(ceiling, "fit_preference_module", _spy)
    seg1 = np.zeros((4, 1, 1), dtype=np.float32)
    seg2 = np.ones((4, 1, 1), dtype=np.float32)
    labels = np.array([0, 1, 0, 1], dtype=np.int64)
    fitted = ceiling.refit_members([model], seg1, seg2, np.arange(4), labels)
    assert calls == [{"steps": FOLD_STEPS_DEFAULT, "lr": FOLD_LR_DEFAULT, "seed": 0, "n": 4}]
    assert torch.allclose(fitted[0][0].weight, trunk)
    assert fitted[0][0].weight.requires_grad is False
    assert fitted[0][-1].weight.requires_grad is True
    assert not torch.allclose(fitted[0][-1].weight, model[-1].weight)
    assert torch.allclose(model[0].weight, trunk)


def test_the_two_labelings_move_the_head_in_opposite_directions():
    """200 steps at the locked learning rate do not have to reverse a slope.

    They do have to step the planted unit toward the label: corrected labels
    prefer the larger segment, stored labels prefer the smaller one.
    """
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(1, 4), nn.Tanh(), nn.Linear(4, 1))
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[1.0], [0.0], [0.0], [0.0]]))
        model[0].bias.zero_()
        model[-1].weight.copy_(torch.tensor([[-2.0, 0.0, 0.0, 0.0]]))
        model[-1].bias.zero_()
    start = model[-1].weight.detach().clone()
    trunk = model[0].weight.detach().clone()
    x = np.linspace(-1.0, 1.0, 16, dtype=np.float32)
    seg1 = x.reshape(-1, 1, 1)
    seg2 = (x + 1.0).reshape(-1, 1, 1)
    index = np.arange(x.size)
    stored_models = ceiling.refit_members([model], seg1, seg2, index, np.zeros(x.size, dtype=np.int64))
    corrected_models = ceiling.refit_members([model], seg1, seg2, index, np.ones(x.size, dtype=np.int64))
    stored_slope = float(stored_models[0][-1].weight.detach()[0, 0])
    corrected_slope = float(corrected_models[0][-1].weight.detach()[0, 0])
    assert stored_slope < float(start[0, 0])
    assert corrected_slope > float(start[0, 0])
    assert torch.allclose(stored_models[0][0].weight, trunk)
    assert torch.allclose(corrected_models[0][0].weight, trunk)
    assert torch.allclose(model[-1].weight, start)


def test_score_models_matches_the_ensemble_mean(tmp_path):
    torch.manual_seed(0)
    first = nn.Sequential(nn.Linear(1, 1))
    second = nn.Sequential(nn.Linear(1, 1))
    with torch.no_grad():
        first[0].weight.fill_(1.0)
        first[0].bias.fill_(0.0)
        second[0].weight.fill_(3.0)
        second[0].bias.fill_(0.0)
    steps = np.linspace(-1.0, 1.0, 150, dtype=np.float32)
    path = tmp_path / "archive_210000.npz"
    np.savez(
        path,
        sa_flat=steps.reshape(-1, 1),
        episode_starts=np.array([0], dtype=np.int64),
        episode_lengths=np.array([150], dtype=np.int64),
        step=np.array([210000], dtype=np.int64),
        r_flat=steps.astype(np.float64),
    )
    scored = ceiling.score_models([first, second], path)
    assert scored["step"] == 210000
    assert scored["n_segments"] == 3
    assert scored["segment_spearman"] == pytest.approx(1.0)
    assert scored["episode_spearman"] is None


def test_renderer_states_the_no_answer_from_the_summary():
    summary = {
        "gap_seeds": [],
        "missing_seeds": [],
        "mean": {
            "segment": {"rhat": 0.4, "stored_refit": 0.45, "corrected_refit": 0.3},
            "episode": {"rhat": 0.2, "stored_refit": 0.1, "corrected_refit": 0.05},
        },
        "reading": {
            "evaluated": True,
            "answer": "no",
            "effect": "ceiling_not_above_rhat",
            "corrected_clears_rhat": False,
        },
        "descriptive": {
            "n_seeds_corrected_above_rhat": 2,
            "n_seeds_corrected_above_stored": 1,
            "n_hard": [8],
            "n_changed": [2],
            "n_flip": [2],
            "wiring_max_abs_delta": [0.0],
        },
    }
    text = ceiling.render(summary)
    assert "The answer is no." in text
    assert "0.4" in text
    assert "0.3" in text
    assert json.dumps(summary["descriptive"]["n_changed"]) in text


def test_aggregate_treats_an_untrained_flip_as_a_gap():
    def _record(seed, untrained):
        mean = {key: {"segment_spearman": 0.2, "episode_spearman": 0.1} for key in ceiling.VARIANTS}
        return {
            "seed": seed,
            "n_pairs": 4,
            "n_hard": 4,
            "n_flip": 1,
            "n_changed": 0 if untrained else 1,
            "n_untrained_flips": untrained,
            "n_archives": 1,
            "wiring": {"max_abs_delta": 0.0},
            "run_mean": mean,
            "archives": [],
        }

    records = [_record(seed, 0) for seed in ceiling.replay.STOC_SEEDS]
    records[0] = _record(ceiling.replay.STOC_SEEDS[0], 1)
    summary = ceiling.aggregate(records)
    assert summary["gap"] is True
    assert summary["reading"]["answer"] is None
    assert summary["mean"]["segment"]["rhat"] is None
