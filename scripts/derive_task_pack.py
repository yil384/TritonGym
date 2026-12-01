#!/usr/bin/env python3
"""Derive a public task pack holding exactly selected parent task definitions.

The parent pack is read, never written. Selected task objects are copied without
edits (cases, tolerances, references, and mutation declarations are unchanged),
in the requested order. The derived pack keeps the parent's protocol version,
so task-definition hashes and checker semantics remain identical, and records
its provenance: parent path, parent SHA-256, ordered selection, and purpose.
`--check` detects drift from the parent or from the recorded selection.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.taskpacks import core  # noqa: E402

DERIVATION_SCHEMA = "tritongym.derived-pack.v1"
DEFAULT_PARENT = ROOT / "benchmark/taskpacks/development.json"
STARTING_ORACLE_PACK = ROOT / "benchmark/taskpacks/derived/starting-oracles.json"
STARTING_ORACLE_TASKS = ("add", "log_softmax", "matmul")
STARTING_ORACLE_PURPOSE = (
    "GPU admission gate for the three starting example oracles in "
    "examples/experiments/oracles. Exact copies of the parent task definitions; "
    "this selection conceals no missing oracle of the full development pack."
)


def _display_path(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def derive_pack(parent_path, task_ids, purpose):
    """Return ``(pack, None)`` or ``(None, error)``; never mutates the parent file."""
    if not isinstance(purpose, str) or not purpose.strip():
        return None, "purpose must be a nonempty description"
    task_ids = list(task_ids)
    if not task_ids or any(not isinstance(name, str) or not name for name in task_ids):
        return None, "select at least one task id"
    if len(task_ids) != len(set(task_ids)):
        return None, "task selection contains duplicates"
    parent_path = Path(parent_path)
    try:
        raw = parent_path.read_bytes()
        parent = core.load_pack(parent_path)
    except (OSError, ValueError) as exc:
        return None, f"cannot load parent pack: {exc}"
    if raw != parent_path.read_bytes():
        return None, "parent pack changed while reading"
    if "derived_from" in parent:
        return None, "derive from a primary pack, not from another derived pack"
    tasks = {task["id"]: task for task in parent["tasks"]}
    unknown = [name for name in task_ids if name not in tasks]
    if unknown:
        return None, f"unknown task ids: {unknown}"
    selected = [copy.deepcopy(tasks[name]) for name in task_ids]
    pack = {
        "schema_version": parent["schema_version"],
        "protocol_version": parent["protocol_version"],
        "purpose": purpose.strip(),
        "derived_from": {
            "derivation_schema": DERIVATION_SCHEMA,
            "parent_pack": _display_path(parent_path),
            "parent_pack_sha256": hashlib.sha256(raw).hexdigest(),
            "parent_protocol_version": parent["protocol_version"],
            "selected_task_ids": task_ids,
            "task_definition_sha256": {task["id"]: core.task_fingerprints(task)["task_definition_sha256"]
                                       for task in selected},
            "selection_rule": "exact_parent_task_definitions_no_edits",
            "tool": "scripts/derive_task_pack.py",
        },
        "tasks": selected,
    }
    return pack, None


def render(pack):
    return json.dumps(pack, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def verify_derived_pack(path, *, parent_path=None):
    """Recompute a derived pack from its recorded parent; ``(provenance, None)`` or ``(None, error)``."""
    path = Path(path)
    try:
        text = path.read_text()
        pack = json.loads(text)
        core.load_pack(path)
    except (OSError, ValueError) as exc:
        return None, f"cannot load derived pack: {exc}"
    provenance = pack.get("derived_from")
    if not isinstance(provenance, dict) or provenance.get("derivation_schema") != DERIVATION_SCHEMA:
        return None, "pack has no derived_from provenance"
    if parent_path is None:
        parent_path = Path(provenance.get("parent_pack", ""))
        if not parent_path.is_absolute():
            parent_path = ROOT / parent_path
    expected, error = derive_pack(parent_path, provenance.get("selected_task_ids", []), pack.get("purpose"))
    if error:
        return None, error
    if render(expected) != text:
        return None, "derived pack is stale or edited: its tasks or provenance differ from the parent"
    return provenance, None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--tasks", nargs="+", default=list(STARTING_ORACLE_TASKS),
                        help="Ordered task ids to copy (default: the three starting oracles).")
    parser.add_argument("--purpose", default=STARTING_ORACLE_PURPOSE)
    parser.add_argument("--output", type=Path, default=STARTING_ORACLE_PACK)
    parser.add_argument("--check", action="store_true",
                        help="Verify --output against its recorded parent and selection; write nothing.")
    args = parser.parse_args(argv)
    if args.check:
        provenance, error = verify_derived_pack(args.output)
        if error:
            print(f"Derived pack check failed: {error}", file=sys.stderr)
            return 1
        print(json.dumps({"output": _display_path(args.output), "status": "current",
                          "parent_pack_sha256": provenance["parent_pack_sha256"],
                          "selected_task_ids": provenance["selected_task_ids"]}))
        return 0
    if args.output.resolve() == args.parent.resolve():
        parser.error("output must not overwrite the parent pack")
    pack, error = derive_pack(args.parent, args.tasks, args.purpose)
    if error:
        parser.error(error)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(render(pack))
    temporary.replace(args.output)
    print(json.dumps({"output": _display_path(args.output),
                      "parent_pack_sha256": pack["derived_from"]["parent_pack_sha256"],
                      "selected_task_ids": pack["derived_from"]["selected_task_ids"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
