"""Freeze a candidate corpus manifest for the reliability study.

The manifest records, per candidate: the SHA-256 of its exact source bytes (also copied into a
content-addressed ``sources/`` directory), its provenance (``natural_model_output`` or
``constructed_probe``; never mixed), its task, the reference that defines its intended
semantics, and model/method labels when the source layout records them.

Helpers return ``(result, None)`` on success and ``(None, "error message")`` on failure.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from .probes import INLINE_TASKS, PROBES
from .revisions import git_file_at, resolve_commit

SCHEMA_VERSION = 1
NATURAL = "natural_model_output"
PROBE = "constructed_probe"
SUITE_PATHS = {
    "data_v2": "benchmark/data_v2/benchmark.json",
    "data_ood_v2": "benchmark/data_ood_v2/benchmark.json",
}
KNOWN_METHODS = ("oneshot", "geak", "alphaevolve", "leader")
# Model label for ``<method>/<op>_code.py`` files directly under a root (no model directory).
# Such candidates are kept for method-level analysis but excluded from model-keyed rankings.
UNRECORDED_MODEL = "unrecorded"
# Legacy spec files are byte-identical at the legacy and repaired commits; pin the repaired one.
DEFAULT_SPEC_COMMIT = "40ccb2f693e10f138450a0df44618650fdd7d5da"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def first_case_numel(input_shapes) -> int:
    """Total input elements of the first shape case (the legacy evaluator's ``shape_index=0``)."""
    raw = input_shapes or []
    if not raw:
        return 0
    if all(isinstance(x, int) for x in raw):
        case = [raw]
    elif all(isinstance(s, (list, tuple)) and all(isinstance(d, int) for d in s) for s in raw):
        case = raw
    else:
        case = raw[0]
    return int(sum(math.prod(shape) for shape in case))


def load_suites(repo: Path, spec_commit: str, suites: Iterable[str]) -> Tuple[Optional[dict], Optional[str]]:
    """Read legacy suite specs from a pinned commit; returns ``{"tasks", "sources"}``."""
    sha, err = resolve_commit(repo, spec_commit)
    if err:
        return None, err
    tasks: Dict[str, dict] = {}
    sources = {}
    for suite in suites:
        if suite not in SUITE_PATHS:
            return None, f"unknown suite {suite!r}; choose from {sorted(SUITE_PATHS)}"
        data, err = git_file_at(repo, sha, SUITE_PATHS[suite])
        if err:
            return None, err
        sources[suite] = {"commit": sha, "path": SUITE_PATHS[suite], "sha256": sha256_bytes(data)}
        for name, entry in json.loads(data).items():
            if name in tasks:
                return None, f"task {name!r} appears in more than one suite"
            tasks[name] = {"suite": suite, "entry": entry}
    return {"tasks": tasks, "sources": sources}, None


def discover_natural(root: Path) -> Tuple[List[dict], Dict[str, int]]:
    """Find ``<model...>/<method>/<op>_code.py`` files under a generated-code root.

    Files directly under the root carry no reliable model/method/task labels and are counted
    as exclusions rather than guessed.
    """
    found, excluded = [], {}
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if len(rel.parts) < 2 or not path.name.endswith("_code.py"):
            key = "unlabelled_file_outside_model_method_layout"
            excluded[key] = excluded.get(key, 0) + 1
            continue
        method = rel.parts[-2]
        if method not in KNOWN_METHODS:
            key = f"unknown_method_directory:{method}"
            excluded[key] = excluded.get(key, 0) + 1
            continue
        model = "/".join(rel.parts[:-2]) or UNRECORDED_MODEL
        found.append({"path": path, "relative_path": str(rel), "model": model, "method": method,
                      "task": path.name[: -len("_code.py")]})
    return found, excluded


def _semantics_ref(task: str, suite_info: dict, spec_sources: dict) -> dict:
    if suite_info["suite"] == "inline":
        return {"kind": "inline_probe_task", "task": task,
                "reference_sha256": sha256_bytes(suite_info["entry"]["torch_operator"].encode()),
                "description": suite_info["entry"].get("semantics", "")}
    src = spec_sources[suite_info["suite"]]
    return {"kind": "legacy_torch_reference", "suite": suite_info["suite"], "task": task,
            "spec_path": src["path"], "spec_commit": src["commit"], "spec_sha256": src["sha256"],
            "reference_sha256": sha256_bytes((suite_info["entry"].get("torch_operator") or "").encode())}


def build_manifest(repo: Path, out_dir: Path, *, include_probes: bool = True,
                   natural_roots: Optional[List[Tuple[str, Path]]] = None, suites=("data_v2", "data_ood_v2"),
                   spec_commit: str = DEFAULT_SPEC_COMMIT, max_input_numel: Optional[int] = None,
                   operators: Optional[List[str]] = None) -> Tuple[Optional[dict], Optional[str]]:
    """Freeze candidates into ``out_dir`` and return the manifest (also written to disk)."""
    loaded, err = load_suites(repo, spec_commit, suites)
    if err:
        return None, err
    tasks = dict(loaded["tasks"])
    for name, entry in INLINE_TASKS.items():
        tasks[name] = {"suite": "inline", "entry": entry}
    candidates: List[dict] = []
    exclusions: Dict[str, int] = {}
    selection = {"max_input_numel": max_input_numel, "operators": sorted(operators) if operators else None,
                 "rule": "Applied to natural candidates before scoring; probes are always included."}

    def bump(reason):
        exclusions[reason] = exclusions.get(reason, 0) + 1

    def add(candidate_id, source: bytes, provenance, task, labels, origin, expected=None):
        digest = sha256_bytes(source)
        row = {"candidate_id": candidate_id, "provenance": provenance, "task": task,
               "suite": tasks[task]["suite"], "source_sha256": digest, "source_path": f"sources/{digest}.py",
               "labels": labels, "origin": origin,
               "semantics_reference": _semantics_ref(task, tasks[task], loaded["sources"])}
        if expected is not None:
            row["construction"] = expected
        candidates.append(row)
        return digest, source

    sources: Dict[str, bytes] = {}
    if include_probes:
        for probe in PROBES:
            digest, data = add(f"probe/{probe['probe_id']}", probe["source"].encode(), PROBE, probe["task"],
                               {"corpus": "probes", "model": "constructed", "method": "probe"},
                               {"module": "benchmark/reliability/probes.py", "probe_id": probe["probe_id"]},
                               probe["expected"])
            sources[digest] = data
    for root_label, root in natural_roots or []:
        root = Path(root).resolve()
        if not root.is_dir():
            return None, f"natural corpus root {root} is not a directory"
        found, excluded = discover_natural(root)
        for reason, count in excluded.items():
            exclusions[f"{root}:{reason}"] = exclusions.get(f"{root}:{reason}", 0) + count
        for item in found:
            task = item["task"]
            if task not in loaded["tasks"]:
                bump("natural:task_not_in_selected_suites")
                continue
            if operators and task not in operators:
                bump("natural:operator_filter")
                continue
            if max_input_numel is not None and first_case_numel(tasks[task]["entry"].get("input_shapes")) > max_input_numel:
                bump("natural:first_case_input_numel_above_limit")
                continue
            data = item["path"].read_bytes()
            mtime = datetime.fromtimestamp(item["path"].stat().st_mtime, tz=timezone.utc).isoformat()
            digest, _ = add(f"natural/{root_label}/{item['model']}/{item['method']}/{task}", data, NATURAL, task,
                            {"corpus": root_label, "model": item["model"], "method": item["method"]},
                            {"root": str(root), "relative_path": item["relative_path"], "file_mtime_utc": mtime})
            sources[digest] = data
    ids = [c["candidate_id"] for c in candidates]
    if len(ids) != len(set(ids)):
        return None, "duplicate candidate ids; give each natural root a distinct label"
    candidates.sort(key=lambda c: c["candidate_id"])
    used = sorted({c["task"] for c in candidates})
    spec_subset = {name: {k: v for k, v in tasks[name]["entry"].items() if k != "semantics"} for name in used}
    spec_bytes = (json.dumps(spec_subset, indent=1, sort_keys=True) + "\n").encode()
    identity = [{"id": c["candidate_id"], "sha256": c["source_sha256"], "task": c["task"],
                 "provenance": c["provenance"]} for c in candidates]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "corpus_sha256": sha256_bytes(canonical_json(identity).encode()),
        "spec_file": {"path": "spec/benchmark/data_v2/benchmark.json", "sha256": sha256_bytes(spec_bytes),
                      "sources": loaded["sources"], "inline_tasks": sorted(INLINE_TASKS),
                      "note": "Task specs used by the corpus, copied from pinned commits plus inline probe tasks. "
                              "Both evaluator revisions read this one file."},
        "selection": selection,
        "counts": {
            "candidates": len(candidates),
            "by_provenance": _count(c["provenance"] for c in candidates),
            "tasks": len(used),
        },
        "exclusions": dict(sorted(exclusions.items())),
        "candidates": candidates,
    }
    existing = out_dir / "manifest.json"
    if existing.is_file():
        try:
            old = json.loads(existing.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            return None, f"cannot read existing manifest: {exc}"
        if old.get("corpus_sha256") != manifest["corpus_sha256"] or old.get("spec_file", {}).get("sha256") != manifest["spec_file"]["sha256"]:
            return None, ("a different frozen corpus already exists in this directory "
                          f"({old.get('corpus_sha256')}); choose a new output directory")
        manifest = old  # keep the original freeze record byte-for-byte
    else:
        (out_dir / "sources").mkdir(parents=True, exist_ok=True)
        for digest, data in sources.items():
            path = out_dir / "sources" / f"{digest}.py"
            if not path.exists():
                path.write_bytes(data)
        spec_path = out_dir / manifest["spec_file"]["path"]
        spec_path.parent.mkdir(parents=True, exist_ok=True)
        spec_path.write_bytes(spec_bytes)
        existing.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    _, err = verify_frozen(out_dir, manifest)
    if err:
        return None, err
    return manifest, None


def verify_frozen(out_dir: Path, manifest: dict) -> Tuple[Optional[bool], Optional[str]]:
    """Check every frozen source and the spec file against their recorded hashes."""
    spec_path = out_dir / manifest["spec_file"]["path"]
    if not spec_path.is_file() or sha256_bytes(spec_path.read_bytes()) != manifest["spec_file"]["sha256"]:
        return None, f"frozen spec file {spec_path} is missing or changed"
    for cand in manifest["candidates"]:
        path = out_dir / cand["source_path"]
        if not path.is_file() or sha256_bytes(path.read_bytes()) != cand["source_sha256"]:
            return None, f"frozen source for {cand['candidate_id']} is missing or changed"
    return True, None


def load_manifest(out_dir: Path) -> Tuple[Optional[dict], Optional[str]]:
    path = out_dir / "manifest.json"
    try:
        manifest = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"cannot read {path}: {exc}"
    ok, err = verify_frozen(out_dir, manifest)
    if err:
        return None, err
    return manifest, None


def _count(values) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return dict(sorted(out.items()))
