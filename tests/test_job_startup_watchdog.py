"""Job-generator startup watchdog regression tests."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from make_job import (  # noqa: E402
    EXIT_CUDA_SANITY,
    EXIT_NVIDIA_SMI,
    STARTUP_WATCHDOG,
    render_spec,
)


def test_startup_watchdog_fragment_has_guards():
    text = STARTUP_WATCHDOG
    assert "heartbeat host=" in text
    assert "timeout 60 nvidia-smi" in text
    assert "timeout 120 python" in text
    assert f"exit {EXIT_NVIDIA_SMI}" in text
    assert f"exit {EXIT_CUDA_SANITY}" in text
    assert "NSD_HOSTNAME" in text
    assert "NSD_GPU_NAME" in text
    assert "torch.randn" in text or "a @ b" in text


def test_render_nullspace_phase1_includes_watchdog():
    spec_path = ROOT / "carc" / "jobs" / "specs" / "nullspace_phase1_walker.yaml"
    spec = yaml.safe_load(spec_path.read_text())
    rendered = render_spec(spec)
    assert "#SBATCH --gpus-per-task=p100:1" in rendered
    assert "#SBATCH --time=10:00:00" in rendered
    assert "timeout 60 nvidia-smi" in rendered
    assert "timeout 120 python" in rendered
    assert "[startup" in rendered and "heartbeat" in rendered
    assert f"exit {EXIT_NVIDIA_SMI}" in rendered
    assert f"exit {EXIT_CUDA_SANITY}" in rendered
    assert "export NSD_HOSTNAME=" in rendered
    assert "export NSD_GPU_NAME" in rendered
    # Training body preserved; unbounded nvidia-smi removed.
    assert 'experiment="PEBBLE_nullspace_phase1_m0.2"' in rendered
    assert "nvidia-smi || true" not in rendered


def test_all_nullspace_specs_render_watchdog():
    specs = sorted((ROOT / "carc" / "jobs" / "specs").glob("nullspace_*.yaml"))
    assert len(specs) >= 5
    for sp in specs:
        rendered = render_spec(yaml.safe_load(sp.read_text()))
        assert "timeout 60 nvidia-smi" in rendered, sp.name
        assert "startup-watchdog" in rendered, sp.name
