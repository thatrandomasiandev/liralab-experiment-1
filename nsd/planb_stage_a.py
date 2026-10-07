"""Blind Plan B Stage A scoring from named permitted arrays only."""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from nsd.gauge import ensemble_row_std
from nsd.memorization import flipped_label_reproduction, predict_labels
from nsd.permitted_loader import (
    ARCHIVE_KEYS,
    PLANB_PREF_KEYS,
    load_reward_member,
    read_npz_keys,
)

OUTCOME_NAMES = frozenset(
    {"train.csv", "eval.csv", "causal_window.csv", "reward_update_metrics.csv"}
)
CHECKPOINT_NAMES = (
    "prefbuf_190000.npz",
    "archive_190000.npz",
    "reward_model_190000_0.pt",
    "reward_model_190000_1.pt",
    "reward_model_190000_2.pt",
)
PROTOCOL_IGNORED_KEYS = frozenset({"seed", "hostname"})
R_SEG_PURPOSE = (
    "Read r_seg1 and r_seg2 from prefbuf_190000.npz only to compute "
    "nsd.memorization.flipped_label_reproduction, as required by "
    "results/PLANB_RIME_PREREG.md §7; no other r_seg statistic was computed."
)


@dataclass(frozen=True)
class Population:
    name: str
    experiment: str
    first_seed: int
    last_seed: int
    reproduction: bool

    @property
    def seeds(self) -> range:
        return range(self.first_seed, self.last_seed + 1)


POPULATIONS = (
    Population("arm_a", "PEBBLE_planb_control_m0.2_fb1000", 21104, 21153, True),
    Population("arm_b", "PEBBLE_rime_walker_m0.2_fb1000", 21154, 21203, True),
    Population("h1", "PEBBLE_nullspace_heldout_h1_m0.2", 21081, 21083, False),
    Population("s1", "PEBBLE_nullspace_baserate_m0.2_fb1000", 21031, 21040, False),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def locate_run(repo: Path, population: Population, seed: int) -> Path:
    """Locate one Hydra run by directory name without opening its contents."""
    pattern = f"{population.experiment}_*_seed{seed}"
    matches = sorted(
        path for path in (repo / "BPref" / "exp").glob(f"**/{pattern}") if path.is_dir()
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"{population.name} seed {seed}: expected one run directory, found {len(matches)}"
        )
    return matches[0]


def run_input_paths(run_dir: Path) -> list[Path]:
    checkpoint_dir = run_dir / "checkpoints"
    paths = [checkpoint_dir / name for name in CHECKPOINT_NAMES]
    versions = run_dir / "versions.json"
    if versions.is_file():
        paths.append(versions)
    return paths


def discover_inputs(repo: Path) -> dict[tuple[str, int], tuple[Path, list[Path]]]:
    discovered: dict[tuple[str, int], tuple[Path, list[Path]]] = {}
    for population in POPULATIONS:
        for seed in population.seeds:
            run_dir = locate_run(repo, population, seed)
            paths = run_input_paths(run_dir)
            missing = [path for path in paths[: len(CHECKPOINT_NAMES)] if not path.is_file()]
            if missing:
                joined = ", ".join(str(path) for path in missing)
                raise FileNotFoundError(f"{population.name} seed {seed}: missing {joined}")
            discovered[(population.name, seed)] = (run_dir, paths)
    return discovered


def write_manifest(repo: Path, output: Path) -> int:
    discovered = discover_inputs(repo)
    relative_paths = sorted(
        path.resolve().relative_to(repo.resolve())
        for _, paths in discovered.values()
        for path in paths
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for relative in relative_paths:
            digest = sha256_file(repo / relative)
            handle.write(f"{digest}  {relative.as_posix()}\n")
    return len(relative_paths)


def read_manifest(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        digest, relative = line.split(maxsplit=1)
        entries[relative] = digest
    return entries


def verify_manifest(
    repo: Path,
    manifest_path: Path,
    discovered: dict[tuple[str, int], tuple[Path, list[Path]]],
) -> dict[str, str]:
    manifest = read_manifest(manifest_path)
    expected = {
        path.resolve().relative_to(repo.resolve()).as_posix()
        for _, paths in discovered.values()
        for path in paths
    }
    if set(manifest) != expected:
        missing = sorted(expected - set(manifest))
        extra = sorted(set(manifest) - expected)
        raise ValueError(f"manifest path mismatch: missing={missing}, extra={extra}")
    for relative in sorted(expected):
        observed = sha256_file(repo / relative)
        if observed != manifest[relative]:
            raise ValueError(f"manifest hash mismatch: {relative}")
    return manifest


def _model_outputs(model: torch.nn.Module, rows: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(rows, dtype=np.float32))
    with torch.inference_mode():
        return model(tensor).reshape(-1).double()


def compute_ensemble_std(models: list[torch.nn.Module], sa_flat: np.ndarray) -> float:
    if sa_flat.ndim != 2 or sa_flat.shape[0] == 0:
        raise ValueError(f"archive sa_flat must be nonempty rank 2, got {sa_flat.shape}")
    outputs = torch.stack([_model_outputs(model, sa_flat) for model in models], dim=0)
    return ensemble_row_std(outputs)


def _ensemble_segment_sums(
    models: list[torch.nn.Module], segments: np.ndarray
) -> np.ndarray:
    if segments.ndim != 3 or segments.shape[0] == 0:
        raise ValueError(f"segments must be nonempty rank 3, got {segments.shape}")
    n_pairs, length, width = segments.shape
    rows = segments.reshape(n_pairs * length, width)
    member_sums = [
        _model_outputs(model, rows).reshape(n_pairs, length).sum(dim=1)
        for model in models
    ]
    return torch.stack(member_sums, dim=0).mean(dim=0).cpu().numpy()


def compute_reproduction(
    models: list[torch.nn.Module], pref: dict[str, np.ndarray]
) -> float | None:
    labels = np.asarray(pref["buffer_label"])
    sum_seg1 = _ensemble_segment_sums(models, np.asarray(pref["buffer_seg1"]))
    sum_seg2 = _ensemble_segment_sums(models, np.asarray(pref["buffer_seg2"]))
    predicted = predict_labels(sum_seg1, sum_seg2)
    return flipped_label_reproduction(
        labels,
        np.asarray(pref["r_seg1"]),
        np.asarray(pref["r_seg2"]),
        predicted,
    )


def _relative_hashes(
    repo: Path, paths: list[Path], manifest: dict[str, str]
) -> dict[str, str]:
    return {
        path.resolve().relative_to(repo.resolve()).as_posix(): manifest[
            path.resolve().relative_to(repo.resolve()).as_posix()
        ]
        for path in paths
    }


def _load_versions(run_dir: Path) -> tuple[dict[str, Any] | None, str]:
    path = run_dir / "versions.json"
    if not path.is_file():
        return None, "missing"
    return json.loads(path.read_text(encoding="utf-8")), "present"


def score_run(
    repo: Path,
    population: Population,
    seed: int,
    run_dir: Path,
    paths: list[Path],
    manifest: dict[str, str],
) -> dict[str, Any]:
    versions, versions_status = _load_versions(run_dir)
    record: dict[str, Any] = {
        "population": population.name,
        "experiment": population.experiment,
        "seed": seed,
        "status": "complete",
        "incomplete": False,
        "incomplete_reason": None,
        "ensemble_std": None,
        "flipped_label_reproduction": None,
        "reproduction_status": "not_applicable",
        "r_seg_access": R_SEG_PURPOSE if population.reproduction else None,
        "input_hashes": _relative_hashes(repo, paths, manifest),
        "run_versions": versions,
        "run_versions_status": versions_status,
    }
    checkpoint_dir = run_dir / "checkpoints"
    try:
        models = [
            load_reward_member(checkpoint_dir / f"reward_model_190000_{index}.pt")
            for index in range(3)
        ]
        archive = read_npz_keys(
            checkpoint_dir / "archive_190000.npz", ARCHIVE_KEYS, kind="archive"
        )
        record["ensemble_std"] = compute_ensemble_std(models, archive["sa_flat"])
        if population.reproduction:
            pref = read_npz_keys(
                checkpoint_dir / "prefbuf_190000.npz",
                PLANB_PREF_KEYS,
                kind="planb_pref",
            )
            reproduction = compute_reproduction(models, pref)
            record["flipped_label_reproduction"] = reproduction
            record["reproduction_status"] = "defined" if reproduction is not None else "null"
            if reproduction is None:
                record["status"] = "null"
    except Exception as exc:  # noqa: BLE001 - every incomplete run needs its exact failure
        record["status"] = "incomplete"
        record["incomplete"] = True
        record["incomplete_reason"] = f"{type(exc).__name__}: {exc}"
    return record


def protocol_mismatches(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    arms = {
        name: [run for run in runs if run["population"] == name]
        for name in ("arm_a", "arm_b")
    }
    if any(run["run_versions"] is None for arm in arms.values() for run in arm):
        return [{"key": "versions.json", "reason": "missing in at least one Plan B arm run"}]
    keys = sorted(
        {
            key
            for arm in arms.values()
            for run in arm
            for key in run["run_versions"]
            if key not in PROTOCOL_IGNORED_KEYS
        }
    )
    mismatches = []
    for key in keys:
        values = {
            arm_name: sorted(
                {
                    json.dumps(run["run_versions"].get(key), sort_keys=True)
                    for run in arm_runs
                }
            )
            for arm_name, arm_runs in arms.items()
        }
        if values["arm_a"] != values["arm_b"] or any(
            len(arm_values) != 1 for arm_values in values.values()
        ):
            mismatches.append({"key": key, "values": values})
    return mismatches


def _counts(runs: list[dict[str, Any]], population: str) -> dict[str, int]:
    selected = [run for run in runs if run["population"] == population]
    return {
        "complete": sum(run["status"] == "complete" for run in selected),
        "null": sum(run["status"] == "null" for run in selected),
        "incomplete": sum(run["status"] == "incomplete" for run in selected),
    }


def build_record(repo: Path, manifest_path: Path) -> dict[str, Any]:
    discovered = discover_inputs(repo)
    manifest = verify_manifest(repo, manifest_path, discovered)
    runs = []
    for population in POPULATIONS:
        for seed in population.seeds:
            run_dir, paths = discovered[(population.name, seed)]
            runs.append(score_run(repo, population, seed, run_dir, paths, manifest))

    import scipy

    return {
        "schema_version": 1,
        "study": "PLANB_RIME",
        "stage": "A",
        "blind_to_outcomes": True,
        "outcome_files_opened": False,
        "forbidden_outcome_names": sorted(OUTCOME_NAMES),
        "manifest": {
            "path": manifest_path.resolve().relative_to(repo.resolve()).as_posix(),
            "sha256": sha256_file(manifest_path),
            "entries": len(manifest),
        },
        "analysis_versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "device": "cpu",
        },
        "r_seg_access": R_SEG_PURPOSE,
        "ensemble_std_scope": (
            "Computed for arm A, arm B, H1, and S1 because Plan B §7 requires "
            "ensemble standard deviation for every run that will be scored."
        ),
        "counts": {
            population.name: _counts(runs, population.name) for population in POPULATIONS
        },
        "protocol_mismatches_between_arms": protocol_mismatches(runs),
        "runs": runs,
    }
