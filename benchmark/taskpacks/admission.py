"""Per-task benchmark admission inventory: load, validate, and print.

The inventory (``benchmark/taskpacks/admission.json``) is mutable evidence
bookkeeping kept outside the hash-identified packs. Each task in each tracked
pack has exactly one entry with six ordered statuses. A status may be true only
with an evidence pointer, and only if every earlier status is true. Recorded
pack and task-definition hashes make an entry stale (invalid) as soon as the
pack or task it describes changes.

Evidence is a ``;``-separated list of pointers. The first token of each pointer
(before any whitespace or ``::``) must be either an ``https://`` URL (for
example a CI run or artifact) or a repository-relative path that exists and is
not under a gitignored output directory such as ``reports/``. Commit reviewed
reports under ``benchmark/taskpacks/evidence/`` before pointing at them. A
pointer of the form ``<file> step '<name>'`` must name an existing workflow
step. The same rule applies on a developer machine and on a clean CI checkout.

Helpers return ``(result, None)`` on success and ``(None, "message")`` on failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
import sys
from typing import Any

from . import core


INVENTORY = core.REPO_ROOT / "benchmark/taskpacks/admission.json"
STATUS_FIELDS = ("specified", "cpu_checked", "gpu_reference_checked",
                 "gpu_oracle_checked", "timing_qualified", "final_evaluation_ready")
ENTRY_FIELDS = {"value", "evidence", "note"}
UNTRACKED_OUTPUT_DIRS = ("reports/",)  # gitignored; absent on a clean checkout
_STEP = re.compile(r"\bstep '([^']+)'")


def _reject_duplicate_keys(pairs):
    keys = [key for key, _ in pairs]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"duplicate JSON keys: {duplicates}")
    return dict(pairs)


def load_inventory(path: str | Path = INVENTORY):
    try:
        return json.loads(Path(path).read_text(), object_pairs_hook=_reject_duplicate_keys), None
    except (OSError, ValueError) as exc:
        return None, f"cannot load admission inventory: {exc}"


def check_evidence_pointers(evidence: str, root: str | Path = core.REPO_ROOT):
    """Return (pointers, None) if every pointer resolves on a clean checkout, else (None, message)."""
    root = Path(root).resolve()
    pointers = [part.strip() for part in evidence.split(";")]
    for pointer in pointers:
        if not pointer:
            return None, "evidence has an empty pointer"
        first = pointer.split()[0].split("::")[0]
        if first.startswith("https://"):
            continue
        if first.startswith(UNTRACKED_OUTPUT_DIRS):
            return None, (f"evidence {first!r} is under a gitignored output directory; commit the "
                          "reviewed report under benchmark/taskpacks/evidence/ or cite an https:// URL")
        path = (root / first).resolve()
        if Path(first).is_absolute() or not path.is_relative_to(root) or not path.exists():
            return None, f"evidence {first!r} is neither an https:// URL nor an existing repository path"
        step = _STEP.search(pointer)
        if step and not path.is_file():
            return None, f"evidence {first!r} cites a step but is not a file"
        if step and not re.search(rf"^\s*- name: {re.escape(step.group(1))}\s*$",
                                  path.read_text(), re.MULTILINE):
            return None, f"evidence cites step {step.group(1)!r}, which {first} does not define"
    return pointers, None


def _validate_status(prefix, status, root=core.REPO_ROOT):
    errors = []
    if not isinstance(status, dict) or tuple(status) != STATUS_FIELDS:
        return [f"{prefix}: status must list exactly {list(STATUS_FIELDS)} in order"]
    earlier_false = None
    for field in STATUS_FIELDS:
        entry = status[field]
        where = f"{prefix}.{field}"
        if not isinstance(entry, dict) or not set(entry) <= ENTRY_FIELDS or not {"value", "evidence"} <= set(entry):
            errors.append(f"{where}: needs value and evidence (and optional note) only")
            continue
        value, evidence = entry["value"], entry["evidence"]
        if type(value) is not bool:
            errors.append(f"{where}: value must be a boolean")
            continue
        if evidence is not None and (not isinstance(evidence, str) or not evidence.strip()):
            errors.append(f"{where}: evidence must be a nonempty string or null")
        if "note" in entry and (not isinstance(entry["note"], str) or not entry["note"].strip()):
            errors.append(f"{where}: note must be a nonempty string")
        if value and evidence is None:
            errors.append(f"{where}: a true status requires an evidence pointer")
        if isinstance(evidence, str) and evidence.strip():
            _, pointer_error = check_evidence_pointers(evidence, root)
            if pointer_error:
                errors.append(f"{where}: {pointer_error}")
        if value and earlier_false is not None:
            errors.append(f"{where}: cannot be true while {earlier_false} is false")
        if not value and earlier_false is None:
            earlier_false = field
    return errors


def validate_inventory(inventory: dict[str, Any], root: str | Path = core.REPO_ROOT):
    """Return (summary, None) for a consistent inventory, else (None, message)."""
    root = Path(root).resolve()
    if not isinstance(inventory, dict) or inventory.get("schema_version") != 1:
        return None, "unsupported admission inventory schema"
    if inventory.get("status_fields") != list(STATUS_FIELDS):
        return None, f"status_fields must be {list(STATUS_FIELDS)}"
    packs = inventory.get("packs")
    if not isinstance(packs, list) or not packs:
        return None, "inventory must track at least one pack"
    errors, summary, names, paths = [], [], set(), set()
    for pack_entry in packs:
        if not isinstance(pack_entry, dict) or not isinstance(pack_entry.get("name"), str) \
                or not isinstance(pack_entry.get("path"), str):
            errors.append("each pack needs a name and a repository path")
            continue
        name, relative = pack_entry["name"], pack_entry["path"]
        if name in names or relative in paths:
            errors.append(f"{name}: duplicate pack name or path")
            continue
        names.add(name)
        paths.add(relative)
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            errors.append(f"{name}: pack path must be an existing repository file")
            continue
        raw = path.read_bytes()
        if pack_entry.get("pack_sha256") != hashlib.sha256(raw).hexdigest():
            errors.append(f"{name}: pack_sha256 is stale; re-review every status for the changed pack")
            continue
        try:
            pack = core.load_pack(path)
        except (core.PackError, ValueError) as exc:
            errors.append(f"{name}: pack does not load: {exc}")
            continue
        if pack_entry.get("protocol_version") != pack["protocol_version"]:
            errors.append(f"{name}: protocol_version mismatch")
        tasks = pack_entry.get("tasks")
        pack_tasks = {task["id"]: task for task in pack["tasks"]}
        if not isinstance(tasks, dict):
            errors.append(f"{name}: tasks must be an object keyed by task id")
            continue
        missing, extra = sorted(set(pack_tasks) - set(tasks)), sorted(set(tasks) - set(pack_tasks))
        if missing or extra:
            errors.append(f"{name}: task entries must match the pack exactly "
                          f"(missing {missing}, unknown {extra})")
        counts = dict.fromkeys(STATUS_FIELDS, 0)
        for task_id in sorted(set(tasks) & set(pack_tasks)):
            entry = tasks[task_id]
            prefix = f"{name}/{task_id}"
            if not isinstance(entry, dict):
                errors.append(f"{prefix}: entry must be an object")
                continue
            expected = core.task_fingerprints(pack_tasks[task_id])["task_definition_sha256"]
            if entry.get("task_definition_sha256") != expected:
                errors.append(f"{prefix}: task_definition_sha256 is stale")
            status_errors = _validate_status(prefix, entry.get("status"), root)
            errors.extend(status_errors)
            if not status_errors:
                for field in STATUS_FIELDS:
                    counts[field] += entry["status"][field]["value"]
        summary.append({"name": name, "path": relative, "task_count": len(pack_tasks), "counts": counts})
    if errors:
        return None, "\n".join(errors)
    return {"packs": summary}, None


def format_table(inventory: dict[str, Any]) -> str:
    short = ("spec", "cpu", "gpu_ref", "gpu_oracle", "timing", "final")
    lines = []
    for pack_entry in inventory["packs"]:
        lines.append(f"{pack_entry['name']} ({pack_entry['path']})")
        lines.append("  " + f"{'task':<24}" + " ".join(f"{label:>10}" for label in short))
        for task_id, entry in pack_entry["tasks"].items():
            marks = ("yes" if entry["status"][field]["value"] else "-" for field in STATUS_FIELDS)
            lines.append("  " + f"{task_id:<24}" + " ".join(f"{mark:>10}" for mark in marks))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--json", action="store_true", help="Print the validated count summary as JSON.")
    args = parser.parse_args(argv)
    inventory, error = load_inventory(args.inventory)
    if error is None:
        summary, error = validate_inventory(inventory)
    if error:
        print(f"Invalid admission inventory:\n{error}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2) if args.json else format_table(inventory))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
