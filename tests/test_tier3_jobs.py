"""The rendered A100 spec carries both flags from the prompt."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _render() -> str:
    spec_path = ROOT / "tools" / "make_job.py"
    module_spec = importlib.util.spec_from_file_location("make_job", spec_path)
    module = importlib.util.module_from_spec(module_spec)
    assert module_spec.loader is not None
    module_spec.loader.exec_module(module)
    payload = yaml.safe_load((ROOT / "carc" / "jobs" / "specs" / "tier3_subset_a100.yaml").read_text())
    return module.render_spec(payload)


def test_a100_80gb_flags():
    text = _render()
    assert "#SBATCH --gpus-per-task=a100:1" in text
    assert "#SBATCH --constraint=a100-80gb" in text
    assert "--fraction 0.01" in text
    assert "sbatch" not in text.split("set -euo pipefail", 1)[-1]
