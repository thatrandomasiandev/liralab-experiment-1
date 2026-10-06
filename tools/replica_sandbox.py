"""Copy an allowlisted subset of a repo into a fresh directory outside it.

A replica launch instruction is not a filesystem boundary. This tool is the
boundary: the destination contains only the files the allowlist matched, plus
optional name-only directory listings, plus the manifest of their SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Sequence


class ReplicaSandboxError(ValueError):
    """The sandbox was not created."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _resolve(path: Path) -> Path:
    return path.expanduser().resolve()


def _inside(root: Path, path: Path) -> bool:
    try:
        _resolve(path).relative_to(_resolve(root))
    except ValueError:
        return False
    return True


def _relative_pattern(pattern: str) -> Path:
    path = Path(pattern)
    if pattern.startswith("/") or path.is_absolute() or ".." in path.parts:
        raise ReplicaSandboxError(
            f"allowlist pattern must be a relative glob without '..': {pattern}"
        )
    return path


def _matched_files(repo: Path, pattern: str) -> list[Path]:
    _relative_pattern(pattern)
    found: list[Path] = []
    seen: set[Path] = set()
    for match in sorted(repo.glob(pattern)):
        if match.is_dir() or not match.is_file():
            continue
        resolved = match.resolve()
        if not _inside(repo, resolved):
            raise ReplicaSandboxError(f"allowlist match escapes the repo: {match}")
        rel = match.relative_to(repo)
        if rel in seen:
            continue
        seen.add(rel)
        found.append(rel)
    if not found:
        raise ReplicaSandboxError(f"allowlist pattern matched no files: {pattern}")
    return found


def _listing_bytes(source: Path) -> bytes:
    # Names only. listdir does not read file contents.
    names = sorted(os.listdir(source))
    return ("\n".join(names) + "\n").encode("utf-8")


def build_sandbox(
    repo: Path,
    dest: Path,
    allowlist: Sequence[str],
    *,
    name_listings: Sequence[tuple[str, str]] | None = None,
) -> Path:
    """Copy ``allowlist`` globs from ``repo`` into a fresh ``dest``.

    ``name_listings`` is a sequence of ``(source_dir, listing_path)`` pairs,
    both relative to the repo. Each listing file is the sorted names in that
    directory, one per line. The named files are not copied.

    Returns the manifest path inside ``dest``. Refuses if ``dest`` is inside
    ``repo`` or already exists. A failure removes ``dest``.
    """
    if not allowlist:
        raise ReplicaSandboxError("allowlist is empty")
    repo_r = _resolve(repo)
    if not repo_r.is_dir():
        raise ReplicaSandboxError(f"repo is not a directory: {repo}")
    dest_r = _resolve(dest)
    if _inside(repo_r, dest_r):
        raise ReplicaSandboxError(f"destination is inside the repo: {dest_r}")
    if dest_r.exists():
        raise ReplicaSandboxError(f"destination already exists: {dest_r}")

    copies: list[Path] = []
    seen: set[Path] = set()
    for pattern in allowlist:
        for rel in _matched_files(repo_r, pattern):
            if rel not in seen:
                seen.add(rel)
                copies.append(rel)

    listings: list[tuple[str, str, bytes]] = []
    for source_rel, listing_rel in name_listings or ():
        source_path = Path(source_rel)
        listing_path = Path(listing_rel)
        if (
            source_path.is_absolute()
            or listing_path.is_absolute()
            or ".." in source_path.parts
            or ".." in listing_path.parts
        ):
            raise ReplicaSandboxError(
                "listing paths must be relative and not contain '..': "
                f"{source_rel} -> {listing_rel}"
            )
        source = repo_r / source_path
        if not source.is_dir() or not _inside(repo_r, source):
            raise ReplicaSandboxError(
                f"listing source is not a directory in the repo: {source_rel}"
            )
        if listing_path in seen:
            raise ReplicaSandboxError(f"listing would overwrite a copied file: {listing_rel}")
        listings.append((source_rel, listing_rel, _listing_bytes(source)))

    dest_r.mkdir(parents=True)
    files: list[dict[str, object]] = []
    try:
        for rel in copies:
            data = (repo_r / rel).read_bytes()
            target = dest_r / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            files.append(
                {
                    "relative_path": rel.as_posix(),
                    "sha256": sha256_bytes(data),
                    "bytes": len(data),
                    "kind": "copy",
                }
            )
        for source_rel, listing_rel, data in listings:
            target = dest_r / listing_rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            files.append(
                {
                    "relative_path": listing_rel,
                    "sha256": sha256_bytes(data),
                    "bytes": len(data),
                    "kind": "name_listing",
                    "source_dir": source_rel,
                }
            )
        manifest = {
            "repo": str(repo_r),
            "dest": str(dest_r),
            "n_files": len(files),
            "files": files,
        }
        manifest_path = dest_r / "SANDBOX_MANIFEST.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    except Exception:
        shutil.rmtree(dest_r, ignore_errors=True)
        raise
    return manifest_path


def _parse_listing(value: str) -> tuple[str, str]:
    if "::" not in value:
        raise ReplicaSandboxError(f"listing must be SOURCE::DEST_FILE, got {value}")
    source, dest = value.split("::", 1)
    return source, dest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--allow", action="append", required=True, dest="allowlist")
    parser.add_argument("--listing", action="append", default=[], dest="listings")
    args = parser.parse_args(argv)
    manifest = build_sandbox(
        args.repo,
        args.dest,
        args.allowlist,
        name_listings=[_parse_listing(item) for item in args.listings],
    )
    print(manifest)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ReplicaSandboxError as exc:
        print(f"replica_sandbox: {exc}", file=sys.stderr)
        sys.exit(2)
