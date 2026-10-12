"""Uni-RLHF label locations. This module does not download anything."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Yuan et al., ICLR 2024. PDF: https://arxiv.org/pdf/2402.02423
# Code: https://github.com/pickxiguapi/Clean-Offline-RLHF (GitHub license: MIT).
# The LICENSE blob opened from that repo is the MIT text whose copyright line
# names Ilya Kostrikov, Ashvin Nair, and Sergey Levine (2021).
PAPER_URL = "https://arxiv.org/abs/2402.02423"
PAPER_PDF = "https://arxiv.org/pdf/2402.02423"
REPO_URL = "https://github.com/pickxiguapi/Clean-Offline-RLHF"
RAW_DRIVE_URL = "https://drive.google.com/drive/folders/1JMWyl0iAm2JJ5pOBW5M9kTOj6pJn8H3N?usp=drive_link"
LABEL_DIR_NAME = "crowdsource_human_labels"

# Table 13 of the PDF: Queries Num = 2000 and Queries Length = 200 for each row below.
# Kitchen does not appear in Table 13 or in crowdsource_human_labels on main.
TIER2_TASKS: tuple[str, ...] = (
    "walker2d-medium-replay-v2",
    "walker2d-medium-expert-v2",
    "hopper-medium-replay-v2",
    "hopper-medium-expert-v2",
    "halfcheetah-medium-replay-v2",
    "antmaze-umaze-v2",
)

TASK_FAMILY = {
    "walker2d-medium-replay-v2": "locomotion",
    "walker2d-medium-expert-v2": "locomotion",
    "hopper-medium-replay-v2": "locomotion",
    "hopper-medium-expert-v2": "locomotion",
    "halfcheetah-medium-replay-v2": "locomotion",
    "antmaze-umaze-v2": "antmaze",
}

CLONE_COMMAND = (
    "git clone https://github.com/pickxiguapi/Clean-Offline-RLHF.git\n"
    "# crowdsource_human_labels/ is the processed CS release (small pickles).\n"
    "# Do not treat generated_fake_labels/ as the human set."
)
D4RL_COMMAND = (
    "pip install 'gym==0.23.1'\n"
    "pip install git+https://github.com/Farama-Foundation/D4RL.git\n"
    "# Then, for one task, write observations/actions/rewards/terminals to an npz.\n"
    "# The D4RL code license was not opened here. The trajectory files are large;\n"
    "# do not fetch them until that license is read."
)
DRIVE_NOTE = (
    "Clean-Offline-RLHF README points the raw ~15M-step bundle at\n"
    f"{RAW_DRIVE_URL}\n"
    "The README does not state a separate license for that folder. Not downloaded."
)


@dataclass(frozen=True)
class PreferenceLabels:
    """One task's released CS files. No annotator column is present."""

    env_name: str
    labels: np.ndarray
    indices_1: np.ndarray
    indices_2: np.ndarray
    label_path: str
    indices_1_path: str
    indices_2_path: str

    @property
    def n_labels(self) -> int:
        return int(self.labels.shape[0])


@dataclass(frozen=True)
class Transitions:
    """Offline transitions. ``rewards`` is the dataset reward, oracle IQL only."""

    observations: np.ndarray
    actions: np.ndarray
    next_observations: np.ndarray
    rewards: np.ndarray
    terminals: np.ndarray


def _refuse_phase2(path: Path) -> None:
    text = str(path)
    banned = ("train.csv", "eval.csv", "causal_window.csv", "reward_update_metrics.csv")
    if any(name in text for name in banned):
        raise ValueError(f"refusing a phase-2 outcome path: {path}")


def load_preference_labels(label_root: Path, env_name: str) -> PreferenceLabels:
    """Load the three pickles the Clean-Offline-RLHF trainer sorts by name."""
    root = Path(label_root)
    _refuse_phase2(root)
    folder = root / f"{env_name}_human_labels"
    if not folder.is_dir():
        raise FileNotFoundError(
            f"missing {folder}. Clone command:\n{CLONE_COMMAND}"
        )
    matched = sorted(path.name for path in folder.iterdir() if path.is_file())
    suffix = f"env_{env_name}_num_"
    matched = [name for name in matched if suffix in name or name.startswith(("human_label", "indices_"))]
    if len(matched) < 3:
        raise FileNotFoundError(f"{folder} does not contain label, indices_1, and indices_2")
    # Official loader: sorted names are human_label, indices_1, indices_2.
    label_name, index1_name, index2_name = matched[0], matched[1], matched[2]
    if not label_name.startswith("human_label"):
        raise ValueError(f"expected human_label first after sort, got {label_name}")
    paths = [folder / label_name, folder / index1_name, folder / index2_name]
    arrays = []
    for path in paths:
        _refuse_phase2(path)
        with path.open("rb") as handle:
            arrays.append(np.asarray(pickle.load(handle)))
    labels, indices_1, indices_2 = arrays
    if labels.shape[0] != indices_1.shape[0] or labels.shape[0] != indices_2.shape[0]:
        raise ValueError(f"label and index lengths differ in {folder}")
    return PreferenceLabels(
        env_name=env_name,
        labels=labels.reshape(-1),
        indices_1=indices_1.reshape(-1),
        indices_2=indices_2.reshape(-1),
        label_path=str(paths[0]),
        indices_1_path=str(paths[1]),
        indices_2_path=str(paths[2]),
    )


def segments_from_starts(
    observations: np.ndarray,
    actions: np.ndarray,
    starts: np.ndarray,
    length: int,
) -> np.ndarray:
    """Stack ``length`` steps of ``concat(s, a)`` from each start index.

    Dataset rewards are not read.
    """
    obs = np.asarray(observations, dtype=np.float64)
    act = np.asarray(actions, dtype=np.float64)
    index = np.asarray(starts).reshape(-1)
    width = obs.shape[-1] + act.shape[-1]
    out = np.empty((index.shape[0], int(length), width), dtype=np.float64)
    horizon = obs.shape[0]
    for row, start in enumerate(index):
        begin = int(start)
        end = begin + int(length)
        if begin < 0 or end > horizon:
            raise IndexError(f"segment [{begin}, {end}) is outside 0..{horizon}")
        out[row] = np.concatenate([obs[begin:end], act[begin:end]], axis=-1)
    return out


def load_transitions_npz(path: Path) -> Transitions:
    """Read a local npz. Does not call gym or download D4RL."""
    source = Path(path)
    _refuse_phase2(source)
    if not source.is_file():
        raise FileNotFoundError(f"missing {source}.\n{D4RL_COMMAND}")
    with np.load(source) as payload:
        keys = ("observations", "actions", "next_observations", "rewards", "terminals")
        missing = [key for key in keys if key not in payload]
        if missing:
            raise KeyError(f"{source} is missing {missing}")
        return Transitions(
            observations=np.asarray(payload["observations"], dtype=np.float64),
            actions=np.asarray(payload["actions"], dtype=np.float64),
            next_observations=np.asarray(payload["next_observations"], dtype=np.float64),
            rewards=np.asarray(payload["rewards"], dtype=np.float64).reshape(-1),
            terminals=np.asarray(payload["terminals"], dtype=np.float64).reshape(-1),
        )
