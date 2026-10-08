"""oracle_filter=false must match the pre-flag commit on one CPU.

The 30-step pair is tools/oracle_filter_false_differential.py --short.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_oracle_filter_false_matches_parent_on_a_short_cpu_smoke():
    root = Path(__file__).resolve().parents[1]
    script = root / "tools" / "oracle_filter_false_differential.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--short"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "identical" in completed.stdout
