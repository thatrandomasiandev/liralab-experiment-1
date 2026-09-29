"""Provenance: record results with SHA-256 hashes; refuse dirty / unauditable deps."""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head(repo: Path) -> str:
    return (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    )


def _dirty_paths(repo: Path, paths: Sequence[Path]) -> list[str]:
    """Return porcelain paths among deps that are modified/untracked."""
    out = []
    for p in paths:
        rel = str(p.resolve().relative_to(repo.resolve())) if p.is_absolute() else str(p)
        st = subprocess.check_output(
            ["git", "status", "--porcelain", "--", rel], cwd=repo, text=True
        ).strip()
        if st:
            out.append(rel)
    return out


def _validate_per_seed_records(path: Path) -> None:
    """Refuse toy results that cannot be independently re-audited."""
    if not path.is_file():
        raise RuntimeError(
            f"nsd.provenance: per-seed records missing or not a file: {path}"
        )
    if path.suffix != ".npz":
        raise RuntimeError(
            f"nsd.provenance: per-seed records must be .npz (got {path.suffix})"
        )
    try:
        import numpy as np

        data = np.load(path, allow_pickle=True)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"nsd.provenance: cannot open per-seed records {path}: {e}") from e
    if "seeds" not in data.files or "records" not in data.files:
        raise RuntimeError(
            "nsd.provenance: per-seed npz must contain 'seeds' and 'records' arrays"
        )
    if len(data["seeds"]) == 0 or len(data["records"]) == 0:
        raise RuntimeError("nsd.provenance: per-seed records are empty")
    if len(data["seeds"]) != len(data["records"]):
        raise RuntimeError("nsd.provenance: seeds/records length mismatch")


def record(
    name: str,
    *,
    inputs: Mapping[str, str | Path],
    outputs: Mapping[str, str | Path],
    seeds: Sequence[int] | None,
    command: str,
    repo: str | Path = ".",
    extra: Mapping[str, Any] | None = None,
    registry_dir: str | Path | None = None,
    require_per_seed: bool = False,
    per_seed_key: str = "per_seed_records",
) -> Path:
    """Write results/registry/<name>_<utc>.json. Raises if deps are dirty.

    If require_per_seed is True (toy studies), outputs[per_seed_key] must exist,
    be a non-empty .npz with seeds/records, or registration is refused.
    """
    repo_p = Path(repo).resolve()
    reg = Path(registry_dir) if registry_dir else repo_p / "results" / "registry"
    reg.mkdir(parents=True, exist_ok=True)

    if require_per_seed:
        if per_seed_key not in outputs:
            raise RuntimeError(
                f"nsd.provenance.record refused: toy result missing '{per_seed_key}' "
                "in outputs (class of bug: result cannot be independently re-audited)"
            )
        _validate_per_seed_records(Path(outputs[per_seed_key]))

    in_paths = [Path(v) for v in inputs.values()]
    dirty = _dirty_paths(repo_p, in_paths)
    if dirty:
        raise RuntimeError(
            f"nsd.provenance.record refused: uncommitted changes in dependencies: {dirty}"
        )

    def hash_map(m: Mapping[str, str | Path]) -> dict:
        d = {}
        for k, v in m.items():
            p = Path(v)
            d[k] = {"path": str(p), "sha256": _sha256(p) if p.is_file() else None}
        return d

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    payload = {
        "name": name,
        "utc": stamp,
        "git_commit": _git_head(repo_p),
        "seeds": list(seeds) if seeds is not None else None,
        "command": command,
        "inputs": hash_map(inputs),
        "outputs": hash_map(outputs),
        "extra": dict(extra) if extra else {},
    }
    out = reg / f"{name}_{stamp}.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    return out


def record_toy(
    name: str,
    *,
    per_seed_records: str | Path,
    summary: str | Path,
    seeds: Sequence[int],
    command: str,
    repo: str | Path = ".",
    config: str | Path | None = None,
    extra: Mapping[str, Any] | None = None,
    registry_dir: str | Path | None = None,
) -> Path:
    """Register a toy study; always requires per-seed records."""
    inputs: dict[str, str | Path] = {}
    if config is not None:
        inputs["config"] = config
    return record(
        name,
        inputs=inputs,
        outputs={"per_seed_records": per_seed_records, "summary": summary},
        seeds=seeds,
        command=command,
        repo=repo,
        extra=extra,
        require_per_seed=True,
        registry_dir=registry_dir,
    )
