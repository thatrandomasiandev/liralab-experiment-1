"""Provenance: record results with SHA-256 hashes; refuse dirty dependencies."""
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
) -> Path:
    """Write results/registry/<name>_<utc>.json. Raises if deps are dirty."""
    repo_p = Path(repo).resolve()
    reg = Path(registry_dir) if registry_dir else repo_p / "results" / "registry"
    reg.mkdir(parents=True, exist_ok=True)

    in_paths = [Path(v) for v in inputs.values()]
    out_paths = [Path(v) for v in outputs.values()]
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
