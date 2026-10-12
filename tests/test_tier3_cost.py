"""The 1% cost file stays null, and a pasted timing projects without claiming a measurement."""

from __future__ import annotations

import json
from pathlib import Path

from tier3.cost import empty_measurements, measurement_commands, project
from tier3.run_subset import main
from tier3.shards import STAGES

ROOT = Path(__file__).resolve().parents[1]
COMMITTED = ROOT / "tier3" / "cost_measurements.json"


def test_committed_measurements_are_null():
    payload = json.loads(COMMITTED.read_text())
    projected = project(payload)
    assert projected["measured"] is False
    assert projected["full_a100_hours"] is None
    for stage in STAGES:
        assert payload["stages"][stage]["elapsed_sec"] is None
        assert payload["stages"][stage]["a100_hours"] is None


def test_projection_uses_only_pasted_seconds():
    payload = empty_measurements()
    for stage in STAGES:
        payload["stages"][stage]["elapsed_sec"] = 36.0
    projected = project(payload)
    assert projected["kind"] == "projection_from_pasted_subset_seconds"
    assert projected["measured"] is False
    assert projected["full_a100_hours"] == 4.0


def test_commands_name_the_four_stages():
    lines = measurement_commands("WEIGHTS_DIR")
    assert len(lines) == 4
    blob = "\n".join(lines)
    assert "/usr/bin/time -p" in blob
    for stage in STAGES:
        assert f"--stage {stage}" in blob


def test_runner_refuses_without_weights(tmp_path):
    assert main(["--stage", "generation", "--weights-dir", str(tmp_path / "missing")]) == 2
    assert (
        main(
            [
                "--stage",
                "generation",
                "--weights-dir",
                str(tmp_path / "missing"),
                "--execute",
            ]
        )
        == 2
    )
