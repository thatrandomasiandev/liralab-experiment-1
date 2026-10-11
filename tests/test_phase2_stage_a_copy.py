"""The phase-2 Stage A copy script allow-lists flip-audit inputs only."""
from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "phase2_stage_a_copy.sh"


def test_copy_script_parses_and_names_the_permit_and_the_ban():
    text = SCRIPT.read_text()
    subprocess.check_call(["bash", "-n", str(SCRIPT)])
    assert "PEBBLE_phase2_control_m0.2_fb1000" in text
    assert "PEBBLE_phase2_rime_m0.2_fb1000" in text
    assert "21204" in text and "21239" in text
    assert "21240" in text and "21275" in text
    for banned in ("train.csv", "eval.csv", "causal_window.csv", "reward_update_metrics.csv"):
        assert banned in text
    assert "rime_update_metrics.csv" in text
    assert "sha256sum" not in text
