"""Phase-2 arm jobs differ only in arm settings, seeds, and tags."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from check_seeds import explicit_seeds  # noqa: E402

JOBS = ROOT / "carc" / "jobs"
ARMS = {
    "A": JOBS / "phase2_control_walker.job",
    "B": JOBS / "phase2_rime_walker.job",
    "C": JOBS / "phase2_oracle_discard_walker.job",
    "Cprime": JOBS / "phase2_oracle_correct_walker.job",
    "E": JOBS / "phase2_btmatched_walker.job",
}
DET = JOBS / "phase2_determinism_walker.job"
DET_HIST = JOBS / "phase2_determinism_histenv_walker.job"

RIME_KEYS = {
    "rime_threshold_variance": "kl",
    "rime_threshold_alpha": "0.5",
    "rime_threshold_beta_init": "3.0",
    "rime_threshold_beta_min": "1.0",
    "rime_k": "60",
    "rime_flipping_tau": "0.001",
    "rime_least_reward_update": "15",
}
ARM_LINE_PREFIXES = (
    "teacher_eps_mistake=",
    "teacher_mode=",
    "target_acc=",
    "rime",
    "oracle_filter=",
    "experiment=",
)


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
        if stripped.startswith('echo "Phase 2'):
            continue
        if stripped.startswith(ARM_LINE_PREFIXES):
            continue
        kept.append(line)
    return kept


def _shared(args: dict[str, str]) -> dict[str, str]:
    drop = {"experiment", "teacher_eps_mistake", "teacher_mode", "target_acc", "rime", "oracle_filter"}
    drop.update(RIME_KEYS)
    return {key: value for key, value in args.items() if key not in drop}


def test_phase2_arm_jobs_differ_only_in_arm_settings_seeds_and_tags():
    texts = {name: path.read_text() for name, path in ARMS.items()}
    normalized = {name: _normalize(text) for name, text in texts.items()}
    reference = normalized["A"]
    for name, lines in normalized.items():
        assert lines == reference, name

    args = {name: _hydra(text) for name, text in texts.items()}
    shared = {name: _shared(parsed) for name, parsed in args.items()}
    for name, parsed in shared.items():
        assert parsed == shared["A"], name

    assert args["A"]["rime"] == "false"
    assert args["A"]["oracle_filter"] == "false"
    assert args["A"]["teacher_eps_mistake"] == "0.2"
    assert args["A"]["teacher_mode"] == "default"
    assert "target_acc" not in args["A"]
    assert args["A"]["experiment"] == "PEBBLE_phase2_control_m0.2_fb1000"

    assert args["B"]["rime"] == "true"
    assert args["B"]["oracle_filter"] == "false"
    assert args["B"]["teacher_eps_mistake"] == "0.2"
    for key, value in RIME_KEYS.items():
        assert args["B"][key] == value
        assert key not in args["A"]
    assert args["B"]["experiment"] == "PEBBLE_phase2_rime_m0.2_fb1000"

    assert args["C"]["rime"] == "false"
    assert args["C"]["oracle_filter"] == "true"
    assert args["C"]["teacher_eps_mistake"] == "0.2"
    assert args["C"]["experiment"] == "PEBBLE_phase2_oracle_discard_m0.2_fb1000"
    assert set(RIME_KEYS).isdisjoint(args["C"])

    assert args["Cprime"]["rime"] == "false"
    assert args["Cprime"]["oracle_filter"] == "false"
    assert args["Cprime"]["teacher_eps_mistake"] == "0"
    assert args["Cprime"]["teacher_mode"] == "default"
    assert args["Cprime"]["experiment"] == "PEBBLE_phase2_oracle_correct_m0.0_fb1000"

    assert args["E"]["rime"] == "false"
    assert args["E"]["oracle_filter"] == "false"
    assert args["E"]["teacher_eps_mistake"] == "0"
    assert args["E"]["teacher_mode"] == "bt_matched"
    assert args["E"]["target_acc"] == "0.8"
    assert args["E"]["experiment"] == "PEBBLE_phase2_btmatched_acc0.8_fb1000"

    expected_seeds = {
        "A": set(range(21204, 21240)),
        "B": set(range(21240, 21276)),
        "C": set(range(21276, 21312)),
        "Cprime": set(range(21312, 21348)),
        "E": set(range(21348, 21384)),
    }
    for name, text in texts.items():
        assert explicit_seeds(text) == expected_seeds[name]
        assert "#SBATCH --time=08:05:00" in text
        assert "#SBATCH --array=0-35" in text
        assert "#SBATCH --gpus-per-task=p100:1" in text
        assert "export PYTHONHASHSEED=0" in text


def test_phase2_determinism_job_reuses_the_named_stoc_seeds():
    text = DET.read_text()
    args = _hydra(text)
    assert explicit_seeds(text) == {21053, 21055, 21051, 21052}
    assert text.index("21053") < text.index("21055") < text.index("21051") < text.index("21052")
    assert "#SBATCH --array=0-3" in text
    assert "#SBATCH --time=08:05:00" in text
    assert "#SBATCH --gpus-per-task=p100:1" in text
    assert args["teacher_eps_mistake"] == "0.2"
    assert args["teacher_mode"] == "default"
    assert args["target_acc"] == "0.8"
    assert args["teacher_beta"] == "-1"
    assert args["rime"] == "false"
    assert args["oracle_filter"] == "false"
    assert args["feed_type"] == "0"
    assert args["num_train_steps"] == "500000"
    assert args["max_feedback"] == "1000"
    assert args["deterministic"] == "true"
    assert args["experiment"] == "PEBBLE_phase2_determinism_m0.2_fb1000"
    assert "export PYTHONHASHSEED=0" in text


def _determinism_body(text: str) -> list[str]:
    """Drop labels, log paths, the hash export, and the experiment tag."""
    kept = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#") and not stripped.startswith("#SBATCH"):
            continue
        if stripped.startswith("#SBATCH --job-name="):
            continue
        if stripped.startswith("#SBATCH --output=") or stripped.startswith("#SBATCH --error="):
            continue
        if stripped == "export PYTHONHASHSEED=0":
            continue
        if stripped.startswith("experiment="):
            continue
        kept.append(line)
    return kept


def test_histenv_determinism_job_omits_pythonhashseed_only():
    seeded = DET.read_text()
    historical = DET_HIST.read_text()
    assert _determinism_body(seeded) == _determinism_body(historical)
    assert "export PYTHONHASHSEED=0" in seeded
    assert not any(
        line.strip().startswith("export PYTHONHASHSEED") for line in historical.splitlines()
    )
    assert "unset PYTHONHASHSEED" not in historical
    assert "export CUBLAS_WORKSPACE_CONFIG=:4096:8" in historical

    seeded_args = _hydra(seeded)
    historical_args = _hydra(historical)
    assert historical_args["experiment"] == "PEBBLE_phase2_determinism_histenv_m0.2_fb1000"
    assert {
        key: value for key, value in historical_args.items() if key != "experiment"
    } == {key: value for key, value in seeded_args.items() if key != "experiment"}
    assert explicit_seeds(historical) == {21053, 21055, 21051, 21052}
    assert historical.index("21053") < historical.index("21055") < historical.index("21051") < historical.index("21052")
    assert "#SBATCH --array=0-3" in historical
    assert "#SBATCH --time=08:05:00" in historical
    assert "#SBATCH --job-name=pebble_phase2_det_hist" in historical
    assert "phase2-determinism-histenv-%A_%a.out" in historical
    assert "phase2-determinism-%A_%a.out" not in historical.replace(
        "phase2-determinism-histenv-%A_%a.out", ""
    )
