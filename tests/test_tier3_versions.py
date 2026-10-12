"""versions.json stores the values it is given."""

from __future__ import annotations

import json

from tier3.versions import write_versions


def test_writer_keeps_fake_hardware(tmp_path):
    path = tmp_path / "versions.json"
    payload = write_versions(
        path,
        gpu_type="fake-gpu",
        cuda_version="0.0",
        seeds=[74001, 74002, 74003],
        stratum="unit-test",
    )
    loaded = json.loads(path.read_text())
    assert loaded == payload
    assert loaded["gpu_type"] == "fake-gpu"
    assert loaded["cuda_version"] == "0.0"
    assert loaded["seeds"] == [74001, 74002, 74003]
    assert loaded["stratum"] == "unit-test"
    assert loaded["probed_this_machine"] is False
