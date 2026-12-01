"""Materialize evaluator revisions from pinned Git commits.

A revision is the ``benchmark`` package files the legacy evaluator imports
(``benchmark/__init__.py``, ``benchmark/agents`` and the evaluator package) taken from one
commit with ``git archive``. Nothing is read from the working tree, so the "old" evaluator is
really the old code, and every file is recorded with its SHA-256.

Helpers return ``(result, None)`` on success and ``(None, "error message")`` on failure.
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

EVALUATOR_PACKAGE = "benchmark/eval"
REVISION_PATHS = ("benchmark/__init__.py", "benchmark/agents", EVALUATOR_PACKAGE)

# Known evaluator revisions (see docs/tritongym2-reliability-study.md for the derivation).
KNOWN_REVISIONS: Dict[str, Dict[str, str]] = {
    "legacy": {
        "commit": "3befd9aebbd14d7c1656ca10f6c4473ec1affcdd",
        "description": "Evaluator before PR #6: broadcasting subtraction, NaN mapped to zero error, "
                       "reference and candidate share one input set, correctness read from the last timed call.",
    },
    "pr6": {
        "commit": "3ead5b8e48924bdfd0aa4b38a217311a69f17d59",
        "description": "Yogya Mehrotra's PR #6 commit: strict shape, finite-pattern and fresh-input checks; "
                       "compares through float64 (complex and >2**53 integer regressions found in review).",
    },
    "repaired": {
        "commit": "40ccb2f693e10f138450a0df44618650fdd7d5da",
        "description": "PR #9 integration of PR #6 plus complex, boolean and exact-integer comparison. "
                       "Its evaluator files are byte-identical to main at 2786d7c.",
    },
}
DEFAULT_REVISIONS = ("legacy", "pr6", "repaired")


def _git(repo: Path, *args: str, binary: bool = False) -> Tuple[Optional[object], Optional[str]]:
    try:
        proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"git {' '.join(args[:2])} failed: {exc}"
    if proc.returncode != 0:
        return None, f"git {' '.join(args[:2])} failed: {proc.stderr.decode(errors='replace').strip()[:500]}"
    return (proc.stdout if binary else proc.stdout.decode().strip()), None


def resolve_commit(repo: Path, ref: str) -> Tuple[Optional[str], Optional[str]]:
    """Return the full commit SHA for ``ref`` or an error if the object is not available."""
    sha, err = _git(repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
    if err:
        return None, f"commit {ref!r} is not available in {repo} (shallow clone?): {err}"
    return sha, None


def parse_revision_args(values: Optional[List[str]]) -> Tuple[Optional[Dict[str, str]], Optional[str]]:
    """Parse ``label=commit`` pairs; bare known labels use the pinned commit."""
    chosen: Dict[str, str] = {}
    for value in values or list(DEFAULT_REVISIONS):
        label, sep, ref = value.partition("=")
        label = label.strip()
        if not sep:
            if label not in KNOWN_REVISIONS:
                return None, f"unknown revision label {label!r}; use label=commit"
            ref = KNOWN_REVISIONS[label]["commit"]
        if not label or not label.replace("_", "").replace("-", "").isalnum():
            return None, f"invalid revision label {label!r}"
        if label in chosen:
            return None, f"duplicate revision label {label!r}"
        chosen[label] = ref.strip()
    if len(chosen) < 2:
        return None, "a reliability study needs at least two evaluator revisions"
    return chosen, None


def _hash_tree(root: Path) -> Dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*")) if path.is_file() and "__pycache__" not in path.parts
    }


def materialize_revision(repo: Path, label: str, ref: str, cache_dir: Path) -> Tuple[Optional[dict], Optional[str]]:
    """Extract the evaluator files of ``ref`` into ``cache_dir/<sha>`` and describe them.

    An existing extraction is reused only when its recorded file hashes still match.
    """
    sha, err = resolve_commit(repo, ref)
    if err:
        return None, err
    target = cache_dir / sha
    record_path = cache_dir / f"{sha}.json"
    if target.is_dir() and record_path.is_file():
        try:
            record = json.loads(record_path.read_text())
        except (OSError, json.JSONDecodeError):
            record = None
        if record and record.get("files") == _hash_tree(target):
            return {**record, "label": label, "requested_ref": ref}, None
        shutil.rmtree(target, ignore_errors=True)
    archive, err = _git(repo, "archive", "--format=tar", sha, *REVISION_PATHS, binary=True)
    if err:
        return None, err
    staging = cache_dir / f".{sha}.partial"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
        for member in tar.getmembers():
            name = Path(member.name)
            if name.is_absolute() or ".." in name.parts or not (member.isfile() or member.isdir()):
                return None, f"unexpected archive member {member.name!r}"
        try:
            tar.extractall(staging, filter="data")
        except TypeError:  # Python without extraction filters; members were checked above
            tar.extractall(staging)
    files = _hash_tree(staging)
    if not any(path.startswith(EVALUATOR_PACKAGE + "/") for path in files):
        shutil.rmtree(staging, ignore_errors=True)
        return None, f"commit {sha} has no {EVALUATOR_PACKAGE} package"
    shutil.rmtree(target, ignore_errors=True)
    staging.rename(target)
    record = {
        "commit": sha,
        "tree": str(target),
        "files": files,
        "evaluator_files_sha256": {k: v for k, v in files.items() if k.startswith(EVALUATOR_PACKAGE + "/")},
    }
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return {**record, "label": label, "requested_ref": ref}, None


def git_file_at(repo: Path, commit: str, path: str) -> Tuple[Optional[bytes], Optional[str]]:
    """Return the bytes of ``path`` at ``commit``."""
    data, err = _git(repo, "show", f"{commit}:{path}", binary=True)
    if err:
        return None, err
    return data, None
