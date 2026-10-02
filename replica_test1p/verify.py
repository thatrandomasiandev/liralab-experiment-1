"""Verify the six Stage A inputs against the lock manifest before any χ."""

from __future__ import annotations

from pathlib import Path

from replica_test1p.loader import sha256_file
from replica_test1p.spec import H1_SEEDS, INPUT_FILENAMES


class VerifyError(Exception):
    """Manifest path missing, file missing, or SHA-256 mismatch. Exit 93."""


def parse_manifest(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2 or len(parts[0]) != 64:
            raise VerifyError(f"manifest line {lineno} is not 'sha256 path'")
        digest, rel = parts[0].lower(), parts[1]
        if rel in found:
            raise VerifyError("duplicate manifest path")
        found[rel] = digest
    return found


def resolve_inputs(
    manifest: dict[str, str],
    experiment: str,
    seed: int,
) -> dict[str, tuple[str, str]]:
    """Map each of the six filenames to ``(manifest relative path, expected sha256)``."""
    if seed in H1_SEEDS or "heldout_h1" in experiment:
        raise VerifyError("refusing H1")
    prefix = experiment + "_"
    token = f"seed{seed}"
    grouped: dict[str, dict[str, tuple[str, str]]] = {}
    for rel, digest in manifest.items():
        parts = rel.split("/")
        if len(parts) < 3 or parts[-2] != "checkpoints":
            continue
        run = parts[-3]
        if "heldout_h1" in run:
            continue
        if run != experiment and not run.startswith(prefix):
            continue
        if not run.endswith("_" + token):
            continue
        filename = parts[-1]
        if filename not in INPUT_FILENAMES:
            continue
        grouped.setdefault(run, {})[filename] = (rel, digest)
    complete = {
        run: files
        for run, files in grouped.items()
        if set(files) == set(INPUT_FILENAMES)
    }
    if len(complete) != 1:
        raise VerifyError("manifest is missing a Stage A input")
    return next(iter(complete.values()))


def hash_inputs(
    repo: Path,
    resolved: dict[str, tuple[str, str]],
) -> dict[str, str]:
    """Re-hash the six files. Raise before returning if any hash disagrees."""
    hashes: dict[str, str] = {}
    for filename in INPUT_FILENAMES:
        rel, expected = resolved[filename]
        path = repo / rel
        if not path.is_file():
            raise VerifyError("manifest path is not a file")
        actual = sha256_file(path).lower()
        if actual != expected.lower():
            raise VerifyError("sha256 mismatch")
        hashes[filename] = actual
    return hashes
