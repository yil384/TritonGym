"""Checkpointed GPU correctness validation; never substitutes CPU or invents timings.

An oracle here is a candidate source file for the declared task contract. Passing
this command establishes functional GPU checks only. Triton eligibility, timing,
and private evaluation remain separate qualification steps.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import sys

import torch

from . import core


def _hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _environment():
    result = {"python": platform.python_version(), "torch": torch.__version__,
              "cuda_runtime": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
    try:
        result["triton"] = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        result["triton"] = None
    if result["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        result.update({"gpu": props.name, "compute_capability": [props.major, props.minor],
                       "memory_bytes": props.total_memory})
    return result


def _reference_standin(task):
    # The reference is deliberately used only for a device smoke test. This
    # generated wrapper is never labeled a Triton oracle or performance result.
    return (
        "import importlib.util\n"
        f"_spec = importlib.util.spec_from_file_location('_ref', {str(core.REPO_ROOT / task['reference']['path'])!r})\n"
        "_mod = importlib.util.module_from_spec(_spec)\n"
        "_spec.loader.exec_module(_mod)\n"
        f"{task['entry_point']} = getattr(_mod, {task['reference']['symbol']!r})\n"
    )


def validate_gpu(pack_path, *, output, oracle_dir=None, reference_only=False,
                 resume=False, timeout=120, max_input_elements=16_777_216):
    if not math.isfinite(timeout) or timeout <= 0:
        raise core.PackError("timeout must be finite and positive")
    pack_path = Path(pack_path)
    pack = core.load_pack(pack_path)
    environment = _environment()
    identity = {
        "pack_sha256": _hash_file(pack_path),
        "checker_sha256": _hash_file(core.__file__),
        "gpu_runner_sha256": _hash_file(__file__),
        "references": {t["id"]: core.task_fingerprints(t)["reference_sha256"] for t in pack["tasks"]},
        "environment": environment,
        "mode": "reference_only" if reference_only else "reference_and_oracle",
        "timeout": timeout,
        "max_input_elements": max_input_elements,
    }
    report = {"schema_version": 1, "protocol_version": pack["protocol_version"],
              "identity": identity, "status": "running", "all_gpu_correct": False,
              "leaderboard_ready": False, "timing_status": "not_measured",
              "triton_eligibility": "not_checked", "tasks": []}
    previous = {}
    if resume and Path(output).exists():
        old = json.loads(Path(output).read_text())
        if old.get("identity") != identity:
            raise core.PackError("resume identity changed: pack, checker, references, mode, timeout, limits, or GPU environment differs")
        previous = {row["task_id"]: row for row in old.get("tasks", [])}
    if not environment["cuda_available"]:
        report.update(status="blocked_no_cuda", message="A CUDA device is required; no CPU fallback was run.")
        _write_report(output, report)
        return report
    if not reference_only and oracle_dir is None:
        raise core.PackError("provide --oracle-dir, or explicitly choose --reference-only")
    _write_report(output, report)
    for task in pack["tasks"]:
        oracle_path = Path(oracle_dir) / f"{task['id']}.py" if oracle_dir else None
        oracle_code = oracle_path.read_bytes().decode("utf-8") if oracle_path and oracle_path.is_file() else None
        oracle_hash = core.code_sha256(oracle_code) if oracle_code is not None else None
        old_row = previous.get(task["id"])
        if old_row and old_row.get("gpu_correct") and old_row.get("oracle_sha256") == oracle_hash:
            report["tasks"].append(old_row)
            _write_report(output, report)
            continue
        options = {"protocol_version": pack["protocol_version"], "device": "cuda",
                   "timeout": timeout, "max_input_elements": max_input_elements}
        reference = core.check_candidate(task, _reference_standin(task), **options)
        row = {"task_id": task["id"], "family": task.get("family", task["id"]),
               "reference_check": reference, "oracle_sha256": oracle_hash,
               "oracle_check": None, "gpu_correct": False}
        if not reference["all_correct"]:
            row["status"] = "reference_failed"
        elif reference_only:
            row.update(status="reference_only_passed", gpu_correct=True)
        elif oracle_code is None:
            row["status"] = "missing_oracle"
        else:
            oracle = core.check_candidate(task, oracle_code, **options)
            row.update(oracle_check=oracle, gpu_correct=oracle["all_correct"],
                       status="gpu_correct" if oracle["all_correct"] else "oracle_failed")
        report["tasks"].append(row)
        _write_report(output, report)
    report["all_gpu_correct"] = (len(report["tasks"]) == len(pack["tasks"])
                                 and all(row["gpu_correct"] for row in report["tasks"]))
    report["status"] = "passed" if report["all_gpu_correct"] else "failed"
    report["task_count"] = len(pack["tasks"])
    report["pending_qualification"] = ["triton_eligibility", "timing", "private_evaluation"]
    if reference_only:
        report["pending_qualification"].insert(0, "oracle_correctness")
    _write_report(output, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=core.DEFAULT_PACK)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--oracle-dir", type=Path)
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--max-input-elements", type=int, default=16_777_216)
    args = parser.parse_args(argv)
    if args.reference_only and args.oracle_dir:
        parser.error("choose --reference-only or --oracle-dir, not both")
    try:
        report = validate_gpu(args.pack, output=args.output, oracle_dir=args.oracle_dir,
                              reference_only=args.reference_only, resume=args.resume,
                              timeout=args.timeout, max_input_elements=args.max_input_elements)
    except (core.PackError, OSError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({key: report[key] for key in (
        "status", "all_gpu_correct", "leaderboard_ready", "timing_status", "triton_eligibility"
    )}, indent=2))
    return 0 if report["all_gpu_correct"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
