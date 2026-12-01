"""Checks for the separately versioned public performance pack.

The performance pack reuses development-pack task semantics with larger and
deliberately awkward public cases. This module never times kernels and never
uses a GPU. It provides:

* source-contract checks that detect a drifted parent pack or task definition;
* case-size accounting against the scorer's ``max_input_elements`` limit;
* a documented CPU downscale for CI semantic checks of the same case
  definitions (a downscaled pass never validates a full-size case); and
* an independent float64 cross-check of the reference semantics on CPU.

Helpers return ``(result, None)`` on success and ``(None, "message")`` on a
recoverable failure. Existing ``core`` interfaces are used unchanged.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import torch

from . import core


PERFORMANCE_PACK = core.REPO_ROOT / "benchmark/taskpacks/performance.json"
DEVELOPMENT_PACK = core.REPO_ROOT / "benchmark/taskpacks/development.json"
# Fields copied verbatim from the parent development contract. Only ``cases``
# differs; a change to any inherited field is a contract change, not a new case.
INHERITED_FIELDS = ("id", "description", "reference", "entry_point", "atol", "rtol",
                    "observe_args", "family", "contract_changes")
SCORER_DEFAULT_MAX_INPUT_ELEMENTS = 8_388_608
DEFAULT_DOWNSCALE_BUDGET = 16_384
DOWNSCALE_POLICY = (
    "Each dimension d becomes max(1, ceil(d / f)), plus one when that would turn an odd d "
    "even; f is the smallest integer giving at most the budget's total input elements. "
    "Equal dimensions stay equal (a function of d only), so matrix inner dimensions stay "
    "compatible. Seed, dtype, distribution, layout, and kwargs are unchanged. A downscaled "
    "pass is semantic evidence for the case definition only; it never validates the "
    "full-size case."
)


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def case_input_elements(case: dict[str, Any]) -> int:
    """Total input elements, matching ``core.materialize_case``'s size check."""
    return sum(math.prod(spec["shape"]) for spec in case["args"])


def size_accounting(pack: dict[str, Any], limit: int | None = None):
    """Per-case input-element counts against the pack (or given) limit."""
    if limit is None:
        limit = pack.get("limits", {}).get("max_input_elements", SCORER_DEFAULT_MAX_INPUT_ELEMENTS)
    if type(limit) is not int or limit < 1:
        return None, "max_input_elements must be a positive integer"
    rows, over = [], []
    for task in pack["tasks"]:
        for case in task["cases"]:
            count = case_input_elements(case)
            rows.append({"task_id": task["id"], "case_id": case["id"],
                         "input_elements": count, "fraction_of_limit": count / limit})
            if count > limit:
                over.append(f"{task['id']}/{case['id']} has {count} input elements > {limit}")
    if over:
        return None, "; ".join(over)
    return {"max_input_elements": limit, "cases": rows,
            "largest_case_input_elements": max(row["input_elements"] for row in rows)}, None


def check_source_contracts(pack: dict[str, Any], parent_path: str | Path | None = None):
    """Detect parent-pack or task-definition drift relative to the recorded hashes."""
    parent = pack.get("parent_pack")
    if not isinstance(parent, dict) or not isinstance(parent.get("path"), str):
        return None, "performance pack must record parent_pack.path"
    path = Path(parent_path) if parent_path is not None else core.REPO_ROOT / parent["path"]
    if not path.is_file():
        return None, f"parent pack is missing: {path}"
    actual_hash = file_sha256(path)
    if parent.get("sha256") != actual_hash:
        return None, "parent pack sha256 changed; rebuild and re-review the performance pack"
    try:
        source_pack = core.load_pack(path)
    except (core.PackError, ValueError, OSError) as exc:
        return None, f"parent pack does not load: {exc}"
    if parent.get("protocol_version") != source_pack["protocol_version"]:
        return None, "parent protocol version changed"
    recorded = pack.get("source_contracts")
    if not isinstance(recorded, dict) or set(recorded) != {t["id"] for t in pack["tasks"]}:
        return None, "source_contracts must name exactly the performance-pack tasks"
    sources = {task["id"]: task for task in source_pack["tasks"]}
    checked = {}
    for task in pack["tasks"]:
        source = sources.get(task["id"])
        if source is None:
            return None, f"{task['id']}: absent from the parent pack"
        fingerprints = core.task_fingerprints(source)
        if recorded[task["id"]] != fingerprints:
            return None, f"{task['id']}: source task_definition/reference hash mismatch"
        for field in INHERITED_FIELDS:
            if task.get(field) != source.get(field):
                return None, f"{task['id']}: inherited field {field!r} differs from the parent contract"
        checked[task["id"]] = fingerprints
    return {"parent_sha256": actual_hash, "tasks": checked}, None


def _downscaled_dimension(size: int, factor: int) -> int:
    scaled = max(1, math.ceil(size / factor))
    if size % 2 and not scaled % 2:
        scaled += 1
    return scaled


def downscale_case(case: dict[str, Any], budget: int = DEFAULT_DOWNSCALE_BUDGET):
    """Return a small CPU case derived from ``case`` by ``DOWNSCALE_POLICY``."""
    if type(budget) is not int or budget < 1:
        return None, "budget must be a positive integer"
    if any(spec["distribution"] in {"literal", "arange", "permutation"} for spec in case["args"]):
        return None, f"{case['id']}: explicit-value inputs cannot be downscaled"
    factor = 1
    while True:
        shapes = [[_downscaled_dimension(d, factor) for d in spec["shape"]] for spec in case["args"]]
        if sum(math.prod(shape) for shape in shapes) <= budget:
            break
        if all(d <= 2 for shape in shapes for d in shape):
            return None, f"{case['id']}: cannot fit the downscale budget"
        factor += 1
    scaled = copy.deepcopy(case)
    scaled["id"] = f"{case['id']}__cpu_downscaled"
    for spec, shape in zip(scaled["args"], shapes):
        spec["shape"] = shape
    try:
        core.validate_case(scaled)
    except core.PackError as exc:
        return None, f"{case['id']}: downscaled case is invalid: {exc}"
    return {"case": scaled, "factor": factor}, None


def downscale_pack(pack: dict[str, Any], budget: int = DEFAULT_DOWNSCALE_BUDGET):
    """A derived in-memory pack for CPU CI; never written as a performance pack."""
    derived = copy.deepcopy(pack)
    derived["protocol_version"] = f"{pack['protocol_version']}+cpu-downscaled"
    derived["downscale"] = {"budget": budget, "policy": DOWNSCALE_POLICY, "factors": {}}
    for task in derived["tasks"]:
        cases = []
        for case in task["cases"]:
            result, error = downscale_case(case, budget)
            if error:
                return None, error
            cases.append(result["case"])
            derived["downscale"]["factors"][f"{task['id']}/{case['id']}"] = result["factor"]
        task["cases"] = cases
    return derived, None


def input_sha256(case: dict[str, Any], max_input_elements: int = SCORER_DEFAULT_MAX_INPUT_ELEMENTS):
    """Hash of materialized CPU inputs: values, shapes, strides, and dtypes."""
    try:
        args, kwargs = core.materialize_case(case, "cpu", max_input_elements=max_input_elements)
    except core.PackError as exc:
        return None, str(exc)
    digest = hashlib.sha256()
    for tensor in args:
        digest.update(json.dumps([str(tensor.dtype), list(tensor.shape), list(tensor.stride())]).encode())
        digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    digest.update(json.dumps(kwargs, sort_keys=True).encode())
    return digest.hexdigest(), None


def _float64_add(a, b):
    return (a.double() + b.double()).to(a.dtype)


def _float64_log_softmax(x, dim=-1):
    return torch.log_softmax(x.double(), dim=dim).to(x.dtype)


def _float64_matmul(a, b, transpose_a=False, transpose_b=False):
    if transpose_a:
        a = a.transpose(-2, -1)
    if transpose_b:
        b = b.transpose(-2, -1)
    return (a.double() @ b.double()).to(torch.float16)


# Independent of references.py: float64 math with a single cast to the declared
# output dtype. Keyed by reference symbol so a semantic change is not silent.
FLOAT64_SEMANTICS = {
    ("benchmark/taskpacks/references.py", "torch_add"): _float64_add,
    ("benchmark/taskpacks/references.py", "torch_log_softmax"): _float64_log_softmax,
    ("benchmark/taskpacks/references.py", "torch_matmul"): _float64_matmul,
}


def semantic_check(pack: dict[str, Any], *, max_input_elements: int = SCORER_DEFAULT_MAX_INPUT_ELEMENTS):
    """Compare each CPU reference output with an independent float64 computation.

    Uses the task's own tolerances and ``core.compare_tree``. Runs on whatever
    cases ``pack`` contains: use ``downscale_pack`` for CI-sized evidence.
    """
    tasks = []
    for task in pack["tasks"]:
        independent = FLOAT64_SEMANTICS.get((task["reference"]["path"], task["reference"]["symbol"]))
        if independent is None:
            return None, f"{task['id']}: no independent float64 semantics registered"
        try:
            reference = core.load_reference(task)
        except core.PackError as exc:
            return None, f"{task['id']}: {exc}"
        rows = []
        for case in task["cases"]:
            try:
                args, kwargs = core.materialize_case(case, "cpu", max_input_elements=max_input_elements)
            except core.PackError as exc:
                rows.append({"case_id": case["id"], "status": "input_error", "message": str(exc)})
                continue
            with torch.no_grad():
                actual = reference(*core.clone_args(args), **kwargs)
                expected = independent(*core.clone_args(args), **kwargs)
            mismatches = core.compare_tree(actual, expected, atol=task["atol"], rtol=task["rtol"])
            rows.append({"case_id": case["id"], "status": "wrong" if mismatches else "agrees",
                         "input_elements": case_input_elements(case),
                         "output_dtype": str(actual.dtype), "mismatches": mismatches})
        tasks.append({"task_id": task["id"], "all_agree": all(r["status"] == "agrees" for r in rows),
                      "cases": rows})
    return {"protocol_version": pack["protocol_version"], "device": "cpu",
            "torch_version": torch.__version__,
            "all_agree": all(t["all_agree"] for t in tasks), "tasks": tasks}, None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["accounting", "cpu-semantics"])
    parser.add_argument("--pack", type=Path, default=PERFORMANCE_PACK)
    parser.add_argument("--full-size", action="store_true",
                        help="cpu-semantics on the full-size cases (slow; not run in CI).")
    parser.add_argument("--budget", type=int, default=DEFAULT_DOWNSCALE_BUDGET)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        pack = core.load_pack(args.pack)
    except (core.PackError, OSError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    _, error = check_source_contracts(pack)
    if error:
        print(f"Source contract error: {error}", file=sys.stderr)
        return 2
    limit = pack.get("limits", {}).get("max_input_elements", SCORER_DEFAULT_MAX_INPUT_ELEMENTS)
    if args.command == "accounting":
        report, error = size_accounting(pack, limit)
    else:
        scale = "full_size" if args.full_size else "cpu_downscaled"
        target, error = (pack, None) if args.full_size else downscale_pack(pack, args.budget)
        report = None
        if not error:
            report, error = semantic_check(target, max_input_elements=limit)
        if report is not None:
            report.update(scale=scale, pack_sha256=file_sha256(args.pack),
                          downscale=None if args.full_size else target["downscale"],
                          validates_full_size_cases=args.full_size)
    if error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
        summary = {key: report[key] for key in report if key not in {"tasks", "cases", "downscale"}}
        print(json.dumps(summary, indent=2))
    else:
        print(text, end="")
    return 0 if args.command == "accounting" or report["all_agree"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
