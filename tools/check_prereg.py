#!/usr/bin/env python3
"""Pre-registration linter.

A document must be committed before the runs it governs start, or it must
carry a Data-present declaration plus a SHA-256 manifest of its in-scope
inputs. Run start is the ``start`` field of versions.json, else the
modification time of versions.json, else the modification time of train.csv
(never the contents of either fallback).
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCOPE_PATH = ROOT / "results" / "review" / "PREREG_SCOPE.yaml"
HEADING = "Data-present declaration"
MANIFEST_RE = re.compile(r"results/[\w./+-]+\.sha256")


def commit_time(path: Path, root: Path = ROOT) -> str | None:
    """Latest commit time. Kept for the governed-artifact pairs."""
    try:
        out = subprocess.check_output(
            ["git", "log", "-1", "--format=%cI", "--", str(path)],
            cwd=root,
            text=True,
        ).strip()
    except subprocess.CalledProcessError:
        return None
    return out or None


def first_commit_time(path: Path, root: Path = ROOT) -> str | None:
    """First commit that introduced ``path``. Empty if the file is uncommitted."""
    try:
        out = subprocess.check_output(
            ["git", "log", "--follow", "--diff-filter=A", "--format=%cI", "--", str(path)],
            cwd=root,
            text=True,
        ).strip()
    except subprocess.CalledProcessError:
        return None
    if out:
        return out.splitlines()[-1]
    try:
        out = subprocess.check_output(
            ["git", "log", "--reverse", "--format=%cI", "-n", "1", "--", str(path)],
            cwd=root,
            text=True,
        ).strip()
    except subprocess.CalledProcessError:
        return None
    return out or None


def parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value)


def versions_start(path: Path) -> datetime | None:
    """Read only the ``start`` field. Other keys are ignored."""
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    raw = data.get("start")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return parse_iso(raw.strip())
    except ValueError:
        return None


def run_start(run_dir: Path) -> tuple[datetime | None, str]:
    """Return the run-start timestamp and the artifact that established it.

    ``versions.json`` is written at run initialization. Its mtime is therefore
    the outcome-blind fallback when older records omit the explicit ``start``
    field and a blinded local copy intentionally excludes ``train.csv``.
    """
    versions = run_dir / "versions.json"
    if versions.is_file():
        started = versions_start(versions)
        if started is not None:
            return started, "start"
        started = datetime.fromtimestamp(versions.stat().st_mtime).astimezone()
        return started, "versions.json mtime"
    train = run_dir / "train.csv"
    if train.is_file():
        started = datetime.fromtimestamp(train.stat().st_mtime).astimezone()
        return started, "train.csv mtime"
    return None, "missing"


def discover_runs(exp_root: Path) -> list[Path]:
    if not exp_root.is_dir():
        return []
    runs = []
    for versions in exp_root.rglob("versions.json"):
        if "smoke" in str(versions).lower():
            continue
        runs.append(versions.parent)
    return runs


def matching_runs(runs: list[Path], patterns: list[str]) -> list[Path]:
    if not patterns:
        return []
    chosen = []
    for run in runs:
        name = run.name
        if any(fnmatch.fnmatch(name, pattern) for pattern in patterns):
            chosen.append(run)
    return chosen


def has_heading(text: str) -> bool:
    for line in text.splitlines():
        title = line.strip().lstrip("#").strip()
        if title == HEADING:
            return True
    return False


def declaration_body(text: str) -> str:
    """Text of the Data-present declaration section, heading included."""
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip().lstrip("#").strip() == HEADING:
            start = i
            break
    if start is None:
        return ""
    body = [lines[start]]
    for line in lines[start + 1 :]:
        stripped = line.strip()
        if stripped.startswith("#") and stripped.lstrip("#").strip() != HEADING:
            break
        body.append(line)
    return "\n".join(body)


def mentioned_manifest(text: str) -> str | None:
    match = MANIFEST_RE.search(text)
    return match.group(0) if match else None


def declaration_states_required_facts(body: str) -> list[str]:
    missing = []
    lowered = body.lower()
    if "data existed" not in lowered:
        missing.append('the declaration does not state that the data existed')
    if "could have seen" not in lowered:
        missing.append('the declaration does not state who could have seen what')
    if "forbidden" not in lowered:
        missing.append('the declaration does not state which arrays are forbidden')
    return missing


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_manifest(text: str) -> list[tuple[str, str]]:
    rows = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"manifest line {lineno} is not 'sha256 path'")
        rows.append((parts[0], parts[1]))
    return rows


def input_files(run: Path, patterns: list[str]) -> list[Path]:
    found = []
    for pattern in patterns:
        found.extend(p for p in run.glob(pattern) if p.is_file())
    return found


def rel_posix(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


@dataclass
class DocResult:
    ok: bool
    messages: list[str] = field(default_factory=list)


def check_manifest(manifest_path: Path, expected: set[str], root: Path) -> list[str]:
    """expected is the set of repo-relative paths that must be listed."""
    messages = []
    if not manifest_path.is_file():
        return [f"MANIFEST missing file {manifest_path}"]
    try:
        rows = parse_manifest(manifest_path.read_text())
    except ValueError as exc:
        return [f"MANIFEST {manifest_path}: {exc}"]
    listed = {path: digest for digest, path in rows}
    for rel in sorted(expected):
        if rel not in listed:
            messages.append(f"MANIFEST {manifest_path.name} missing in-scope file {rel}")
    for rel, digest in sorted(listed.items()):
        target = root / rel
        if not target.is_file():
            messages.append(f"MANIFEST {manifest_path.name} lists missing file {rel}")
            continue
        actual = sha256_file(target)
        if actual != digest:
            messages.append(
                f"MANIFEST {manifest_path.name} hash mismatch for {rel}: "
                f"recorded {digest} actual {actual}"
            )
    return messages


def assess_document(
    *,
    doc_label: str,
    committed_at: datetime | None,
    earliest: datetime | None,
    earliest_run: str | None,
    declaration: str,
    manifest_path: Path | None,
    expected_inputs: set[str],
    root: Path,
) -> DocResult:
    if committed_at is None:
        return DocResult(False, [f"uncommitted prereg {doc_label}"])
    if earliest is None:
        return DocResult(True, [])
    if committed_at <= earliest:
        return DocResult(True, [])
    when = earliest.isoformat()
    run = earliest_run or "unknown run"
    if not has_heading(declaration):
        return DocResult(
            False,
            [
                f"POST-DATED {doc_label} commit {committed_at.isoformat()} is after "
                f"earliest in-scope start {when} ({run}); missing {HEADING}"
            ],
        )
    body = declaration_body(declaration)
    messages = declaration_states_required_facts(body)
    referenced = mentioned_manifest(body)
    if manifest_path is None:
        messages.append(f"POST-DATED {doc_label} has no manifest in the scope table")
    else:
        try:
            rel = manifest_path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            rel = manifest_path.as_posix()
        if referenced != rel:
            messages.append(
                f"POST-DATED {doc_label} declaration does not reference manifest {rel}"
            )
    if manifest_path is not None and not messages:
        messages.extend(check_manifest(manifest_path, expected_inputs, root))
    if messages:
        prefix = (
            f"POST-DATED {doc_label} commit {committed_at.isoformat()} is after "
            f"earliest in-scope start {when} ({run})"
        )
        return DocResult(False, [prefix + ": " + msg if not msg.startswith(("MANIFEST", "POST-DATED")) else msg for msg in messages])
    return DocResult(True, [])


def _load_scope(path: Path) -> list[dict]:
    data = yaml.safe_load(path.read_text())
    docs = data.get("documents") if isinstance(data, dict) else None
    if not isinstance(docs, list):
        raise ValueError(f"{path} has no documents list")
    return docs


def _globbed_preregs(root: Path) -> list[Path]:
    patterns = [
        "results/NULLSPACE_*PREREG*.md",
        "results/NULLSPACE_*AMENDMENT*.md",
        "results/NULLSPACE_*PREDICTION*.md",
        "results/NULLSPACE_DRIFT_PLAN.md",
        "results/HELD_OUT_FREEZE_RM_GRID_PLAN.md",
        "results/theory/*_PLAN.md",
        "results/theory/C6_AUDIT_PLAN.md",
        "results/*PREREG*.md",
        "results/*AMENDMENT*.md",
    ]
    found = []
    for pattern in patterns:
        found.extend(root.glob(pattern))
    return sorted({p for p in found if p.is_file()})


def _pair_violations(root: Path) -> list[str]:
    violations = []
    pairs = [
        (root / "results/theory/C6_AUDIT_PLAN.md", root / "results/theory/C6_AUDIT.md"),
        (
            root / "results/NULLSPACE_HELDOUT_AMENDMENT5_2026-09-28.md",
            root / "results/tests/test_nullspace_amendment5.py",
        ),
        (root / "results/NULLSPACE_PHASE1_PREDICTION_2026-09-28.md", None),
    ]
    for pre, post in pairs:
        if not pre.exists():
            violations.append(f"missing prereg {pre}")
            continue
        t_pre = commit_time(pre, root)
        if t_pre is None:
            violations.append(f"uncommitted prereg {pre}")
            continue
        if post is None or not post.exists():
            continue
        t_post = commit_time(post, root)
        if t_post is None:
            violations.append(f"uncommitted governed file {post}")
            continue
        if t_post < t_pre:
            violations.append(f"TIMELINE: {post.name} ({t_post}) precedes {pre.name} ({t_pre})")
    return violations


def lint(root: Path = ROOT, scope_path: Path = SCOPE_PATH, exp_root: Path | None = None) -> tuple[list[str], int]:
    """Return (violations, n_documents)."""
    if exp_root is None:
        exp_root = root / "BPref" / "exp"
    violations: list[str] = []
    if not scope_path.is_file():
        return [f"missing scope table {scope_path}"], 0
    try:
        documents = _load_scope(scope_path)
    except (OSError, yaml.YAMLError, ValueError) as exc:
        return [f"scope table {scope_path}: {exc}"], 0

    by_path: dict[str, dict] = {}
    for doc in documents:
        rel = str(doc.get("path", ""))
        if not rel:
            violations.append("scope table entry missing path")
            continue
        if rel in by_path:
            violations.append(f"duplicate scope entry {rel}")
        by_path[rel] = doc

    for path in _globbed_preregs(root):
        rel = path.relative_to(root).as_posix()
        if rel not in by_path:
            violations.append(f"unmapped prereg {rel}")

    runs = discover_runs(exp_root)
    texts: dict[str, str] = {}
    for rel, doc in by_path.items():
        path = root / rel
        if not path.is_file():
            violations.append(f"missing prereg {rel}")
            continue
        texts[rel] = path.read_text()

    n_checked = 0
    for rel, doc in by_path.items():
        if rel not in texts:
            continue
        n_checked += 1
        patterns = list(doc.get("experiments") or [])
        input_globs = list(doc.get("inputs") or [])
        manifest_rel = doc.get("manifest")
        covered_by = doc.get("covered_by")
        scoped = matching_runs(runs, patterns)
        earliest: datetime | None = None
        earliest_run: str | None = None
        expected: set[str] = set()
        for run in scoped:
            started, source = run_start(run)
            if started is None:
                violations.append(
                    f"{rel} in-scope run {run.name} has no start field and no train.csv"
                )
                continue
            if earliest is None or started < earliest:
                earliest = started
                earliest_run = f"{run.name} via {source}"
            for found in input_files(run, input_globs):
                expected.add(rel_posix(found, root))

        declaration = texts[rel]
        if not has_heading(declaration) and covered_by:
            cover_text = texts.get(str(covered_by))
            if cover_text is None:
                cover_path = root / str(covered_by)
                if cover_path.is_file():
                    cover_text = cover_path.read_text()
                    texts[str(covered_by)] = cover_text
            if cover_text and has_heading(cover_text) and rel in cover_text:
                declaration = cover_text
            elif earliest is not None and first_commit_time(root / rel, root) not in (None,):
                # Leave declaration as the parent text so a missing cover fails closed.
                pass

        committed_raw = first_commit_time(root / rel, root)
        committed = parse_iso(committed_raw) if committed_raw else None
        manifest_path = (root / str(manifest_rel)) if manifest_rel else None
        result = assess_document(
            doc_label=rel,
            committed_at=committed,
            earliest=earliest,
            earliest_run=earliest_run,
            declaration=declaration,
            manifest_path=manifest_path,
            expected_inputs=expected,
            root=root,
        )
        if not result.ok:
            violations.extend(result.messages)

    violations.extend(_pair_violations(root))
    return violations, n_checked


def main() -> int:
    violations, n_docs = lint()
    if violations:
        print("PREREG LINT FAIL:")
        for item in violations:
            print(" ", item)
        return 1
    print(f"PREREG LINT OK ({n_docs} scoped documents; pair timeline checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
