"""Job-generator startup watchdog regression tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import pytest

from make_job import (  # noqa: E402
    EXIT_CUDA_SANITY,
    EXIT_NVIDIA_SMI,
    EXIT_VERSION,
    STARTUP_WATCHDOG,
    render_spec,
    require_prelaunch_smoke,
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


def test_cpu_pin_has_no_gpu_and_exits_94_on_version_mismatch():
    rendered = render_spec(
        {
            "cpu": True,
            "partition": "main",
            "cpus": 8,
            "mem": "8G",
            "time_limit": "01:00:00",
            "array": "0-41",
            "log_stem": "gauge-test1p-stage-a",
            "job_name": "gauge_test1p_stage_a",
            "body": "python -u -m nsd.stage_a --task-id ${SLURM_ARRAY_TASK_ID} --device cpu\n",
        }
    )
    assert "#SBATCH --partition=main" in rendered
    assert "#SBATCH --cpus-per-task=8" in rendered
    assert "#SBATCH --mem=8G" in rendered
    assert "gpus-per-task" not in rendered
    assert "nvidia-smi" not in rendered
    assert f"exit {EXIT_VERSION}" in rendered
    assert "torch==2.14.0" in rendered
    assert "numpy==1.26.4" in rendered
    assert "scipy==1.17.1" in rendered
    assert "use_deterministic_algorithms(True)" in rendered
    assert "--device cpu" in rendered


def test_gauge_test1p_specs_are_cpu_partition():
    for name in ("gauge_test1p_stage_a.yaml", "gauge_test1p_replica.yaml"):
        spec = yaml.safe_load((ROOT / "carc" / "jobs" / "specs" / name).read_text())
        rendered = render_spec(spec)
        assert spec["cpu"] is True
        assert "#SBATCH --partition=main" in rendered
        assert "#SBATCH --cpus-per-task=8" in rendered
        assert "#SBATCH --mem=10G" in rendered
        assert "#SBATCH --time=48:00:00" in rendered
        assert "#SBATCH --array=0-41" in rendered
        assert "gpus-per-task" not in rendered
        assert "nvidia-smi" not in rendered
        assert "--device cpu" in rendered
        assert "--population s1" not in rendered
        assert f"exit {EXIT_VERSION}" in rendered


def test_gauge_test1p_s1_specs_are_ten_task_cpu_arrays():
    expected = {
        "gauge_test1p_s1_stage_a.yaml": "python -u -m nsd.stage_a",
        "gauge_test1p_s1_replica.yaml": "python -u -m replica_test1p.run",
    }
    for name, command in expected.items():
        spec = yaml.safe_load((ROOT / "carc" / "jobs" / "specs" / name).read_text())
        rendered = render_spec(spec)
        assert spec["cpu"] is True
        assert spec.get("requires_prelaunch_smoke") is not True
        assert "#SBATCH --partition=main" in rendered
        assert "#SBATCH --cpus-per-task=8" in rendered
        assert "#SBATCH --mem=10G" in rendered
        assert "#SBATCH --time=48:00:00" in rendered
        assert "#SBATCH --array=0-9" in rendered
        assert "gpus-per-task" not in rendered
        assert "nvidia-smi" not in rendered
        assert "--device cpu" in rendered
        assert "--population s1" in rendered
        assert "GAUGE_TEST1P_S1_MANIFEST.sha256" in rendered
        assert command in rendered
        assert "torch==2.14.0" in rendered
        assert "numpy==1.26.4" in rendered
        assert "scipy==1.17.1" in rendered
        assert "use_deterministic_algorithms(True)" in rendered
        assert f"exit {EXIT_VERSION}" in rendered
        assert "exits 93" in rendered


def test_array_generation_refuses_without_a_defined_prelaunch_smoke(tmp_path):
    missing = tmp_path / "missing.json"
    with pytest.raises(SystemExit, match="pre-launch smoke is missing"):
        require_prelaunch_smoke(missing)
    undefined = tmp_path / "undefined.json"
    undefined.write_text('{"incomplete": true, "chi_tau": null, "chi_mag": null, "curves": {}}\n')
    with pytest.raises(SystemExit, match="undefined"):
        require_prelaunch_smoke(undefined)
    defined = tmp_path / "defined.json"
    curves = {"primary": {"tau": {"0.5": 0.1, "1": 0.2, "2": 0.3, "4": 0.4}, "mag": {"0.5": 1.0, "1": 2.0, "2": 3.0, "4": 4.0}}}
    defined.write_text(
        json.dumps(
            {"incomplete": False, "chi_tau": 0.2, "chi_mag": 2.0, "curves": curves}
        )
        + "\n"
    )
    require_prelaunch_smoke(defined)


def test_all_nullspace_specs_render_watchdog():
    specs = sorted((ROOT / "carc" / "jobs" / "specs").glob("nullspace_*.yaml"))
    assert len(specs) >= 5
    for sp in specs:
        rendered = render_spec(yaml.safe_load(sp.read_text()))
        assert "timeout 60 nvidia-smi" in rendered, sp.name
        assert "startup-watchdog" in rendered, sp.name
