"""rime=false must match PEBBLE at 4d5ba58 on one CPU.

The 6,000-step comparison is tools/rime_false_differential.py --compare.
This test is the same pair of processes with the step counts cut down.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_rime_false_matches_parent_on_a_short_cpu_smoke():
    root = Path(__file__).resolve().parents[1]
    script = root / "tools" / "rime_false_differential.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--short"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "identical" in completed.stdout
