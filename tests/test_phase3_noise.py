"""The phase-3 noise file records the quoted teacher grid and is not a Hydra default."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
NOISE = ROOT / "BPref" / "config" / "phase3_noise.yaml"
TRAIN = ROOT / "BPref" / "config" / "train_PEBBLE.yaml"


def test_noise_grid_quotes_mistake_rates_and_stoc_beta_1():
    grid = yaml.safe_load(NOISE.read_text())
    assert grid["mistake_eps"] == [0, 0.1, 0.2, 0.3]
    assert grid["mistake_overrides"]["teacher_beta"] == -1
    assert grid["stoc"]["teacher_beta"] == 1
    assert grid["stoc"]["teacher_eps_mistake"] == 0
    text = TRAIN.read_text()
    assert "\nteacher_beta: -1\n" in text
    assert "\nteacher_eps_mistake: 0\n" in text
    assert "phase3_noise" not in text
