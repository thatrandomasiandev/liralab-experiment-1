"""Plan B jobs differ only where the pre-registration says they differ."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from check_seeds import explicit_seeds  # noqa: E402
from planb_rime_power import fisher_power  # noqa: E402

CONTROL = ROOT / "carc" / "jobs" / "planb_control_walker.job"
RIME = ROOT / "carc" / "jobs" / "planb_rime_walker.job"
POWER = ROOT / "results" / "planb" / "planb_rime_power.json"

RIME_KEYS = {
    "rime_threshold_variance": "kl",
    "rime_threshold_alpha": "0.5",
    "rime_threshold_beta_init": "3.0",
    "rime_threshold_beta_min": "1.0",
    "rime_k": "60",
    "rime_flipping_tau": "0.001",
    "rime_least_reward_update": "15",
}


def _hydra(text: str) -> dict[str, str]:
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if "python -u train_PEBBLE.py" in line)
    parts = []
    for line in lines[start:]:
        parts.append(line.strip().removesuffix("\\").strip())
        if not line.rstrip().endswith("\\"):
            break
    tokens = " ".join(parts).split()
    args = tokens[tokens.index("train_PEBBLE.py") + 1 :]
    parsed = {}
    for token in args:
        key, value = token.split("=", 1)
        parsed[key] = value.strip('"')
    return parsed


def _normalize(text: str) -> list[str]:
    """Drop submission labels, comments, the seed base, RIME keys, and the tag."""
    kept = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#") and not stripped.startswith("#SBATCH"):
            continue
        if stripped.startswith("#SBATCH --job-name="):
            continue
        if stripped.startswith("#SBATCH --output=") or stripped.startswith("#SBATCH --error="):
            continue
        if re.match(r"SEED=\$\(\(\d+ \+ \$\{SLURM_ARRAY_TASK_ID\}\)\)", stripped):
            continue
        if stripped.startswith("rime"):
            continue
        if stripped.startswith("experiment="):
            continue
        kept.append(line)
    return kept


def test_planb_jobs_differ_only_in_rime_seeds_and_tag():
    control = CONTROL.read_text()
    rime = RIME.read_text()
    assert _normalize(control) == _normalize(rime)

    control_args = _hydra(control)
    rime_args = _hydra(rime)
    assert control_args["rime"] == "false"
    assert rime_args["rime"] == "true"
    assert control_args["experiment"] == "PEBBLE_planb_control_m0.2_fb1000"
    assert rime_args["experiment"] == "PEBBLE_rime_walker_m0.2_fb1000"
    for key, value in RIME_KEYS.items():
        assert key not in control_args
        assert rime_args[key] == value

    shared_control = {
        key: value
        for key, value in control_args.items()
        if key not in {"rime", "experiment"}
    }
    shared_rime = {
        key: value
        for key, value in rime_args.items()
        if key not in {"rime", "experiment"} and key not in RIME_KEYS
    }
    assert shared_control == shared_rime
    assert set(rime_args) - set(control_args) == set(RIME_KEYS)

    assert explicit_seeds(control) == set(range(21104, 21154))
    assert explicit_seeds(rime) == set(range(21154, 21204))
    assert "#SBATCH --time=08:05:00" in control
    assert "#SBATCH --time=08:05:00" in rime
    assert "#SBATCH --array=0-49" in control
    assert "#SBATCH --array=0-49" in rime
    assert "#SBATCH --gpus-per-task=p100:1" in control
    assert "#SBATCH --gpus-per-task=p100:1" in rime


def test_fisher_headline_matches_the_committed_power_record():
    record = json.loads(POWER.read_text())
    headline = record["fisher"]["headline"]
    assert fisher_power(20, 0.2, 0.0) == headline["n20_elimination"]
    assert fisher_power(40, 0.2, 0.0) == headline["n40_elimination"]
    assert fisher_power(40, 0.2, 0.1) == headline["n40_halving"]
    assert headline["n20_elimination"] == 0.3703517360973315
    assert headline["n40_elimination"] == 0.924085504550108
    assert headline["n40_halving"] == 0.24454457854046785
