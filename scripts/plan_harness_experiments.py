#!/usr/bin/env python3
"""Write a public experiment manifest; never run models, references, or kernels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.taskpacks.core import load_pack, task_fingerprints

DEFAULT_PACK = ROOT / "benchmark/taskpacks/development.json"
METHODS = ("dynamic", "fixed", "resampling", "leader", "typed")
OPERATORS = ("add", "log_softmax", "matmul")


def digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def unique(values, name):
    values = list(values)
    if not values or len(values) != len(set(values)):
        raise ValueError(f"{name} must be nonempty and contain no duplicates")
    return values


def build_plan(pack_path, *, model, methods=METHODS[:3], operators=OPERATORS,
               repeats=3, max_model_calls=10, max_evaluations=10,
               validation_families=(), model_seed=None):
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must identify the intended model version")
    methods, operators = unique(methods, "methods"), unique(operators, "operators")
    if set(methods) - set(METHODS):
        raise ValueError("unknown method")
    for name, value in (("repeats", repeats), ("max_model_calls", max_model_calls),
                        ("max_evaluations", max_evaluations)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if model_seed is not None and (type(model_seed) is not int or model_seed < 0):
        raise ValueError("model_seed must be a nonnegative integer")
    pack_path = Path(pack_path)
    raw = pack_path.read_bytes()
    pack = load_pack(pack_path)
    if raw != pack_path.read_bytes():
        raise ValueError("pack changed while planning; retry with a stable file")
    pack_hash = hashlib.sha256(raw).hexdigest()
    tasks = {task["id"]: task for task in pack["tasks"]}
    if set(operators) - tasks.keys():
        raise ValueError(f"unknown operators: {sorted(set(operators) - tasks.keys())}")
    validation_families = list(validation_families)
    if validation_families:
        unique(validation_families, "validation families")
        if any(not isinstance(t.get("family"), str) or not t["family"].strip()
               for t in tasks.values()):
            raise ValueError("family partition requires a family for every task")
        unknown = set(validation_families) - {t["family"] for t in tasks.values()}
        if unknown:
            raise ValueError(f"unknown validation families: {sorted(unknown)}")
    split_tasks = {"development": [], "selection_validation": []}
    for task in tasks.values():
        split = ("selection_validation" if task.get("family") in validation_families
                 else "development")
        split_tasks[split].append(task["id"])
    if not split_tasks["development"]:
        raise ValueError("family partition leaves no development tasks")
    partitions = {
        "scope": "entire_public_pack",
        "is_private_final_test": False,
        "note": "Selection-validation feedback is development data, not final evidence.",
        **{split: {"task_ids": ids, "families": sorted({tasks[i]["family"]
                  for i in ids if tasks[i].get("family")})}
           for split, ids in split_tasks.items()},
    }
    jobs, input_specs = [], {}
    for operator in operators:
        task = tasks[operator]
        fingerprints = task_fingerprints(task)
        input_specs[operator] = task["cases"]
        split = ("selection_validation" if operator in split_tasks["selection_validation"]
                 else "development")
        for method in methods:
            for repeat in range(repeats):
                jobs.append({
                    "task": operator, "family": task.get("family"), "split": split,
                    "model": model.strip(), "method": method, "repeat": repeat + 1,
                    "requested_model_seed": None if model_seed is None else model_seed + repeat,
                    "public_case_ids": [case["id"] for case in task["cases"]],
                    "input_spec_sha256": digest(task["cases"]),
                    "pack_sha256": pack_hash, **fingerprints,
                    "limits": {"max_model_calls": max_model_calls,
                               "max_evaluation_batches": max_evaluations,
                               "max_individual_case_checks": max_evaluations * len(task["cases"])},
                    "execution_status": "not_run",
                })
    plan_id = digest({"jobs": jobs, "partitions": partitions})[:20]
    for job in jobs:
        job["run_id"] = f"{plan_id}-{job['task']}-{job['method']}-r{job['repeat']:03d}"
    return {
        "schema_version": 1, "plan_id": plan_id, "execution_status": "not_run",
        "protocol_version": pack["protocol_version"],
        "pack_path": str(pack_path.resolve()), "pack_sha256": pack_hash,
        "partitions": partitions, "public_input_specs": input_specs,
        "seed_policy": "Repeat is an index; optional requested model seeds are base + index. "
                       "Provider seed support and reproducibility are not verified.",
        "budget_semantics": {
            "model_calls": "Includes planning, generation, judging, and failed calls.",
            "evaluation_batches": "Each candidate evaluation checks the whole public case set; "
                                  "failed or timed-out evaluations still consume a batch.",
            "reservation": "Upper bounds only; no execution, token/dollar estimate, or GPU admission.",
        },
        "reservation_totals": {"runs": len(jobs), **{
            key: sum(job["limits"][key] for job in jobs)
            for key in ("max_model_calls", "max_evaluation_batches", "max_individual_case_checks")}},
        "jobs": jobs,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--model", required=True, help="Record an exact intended model/version; no API call.")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS[:3]))
    parser.add_argument("--operators", nargs="+", default=list(OPERATORS))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-model-calls", type=int, default=10)
    parser.add_argument("--max-evaluations", type=int, default=10, help="Candidate batches, each using all cases.")
    parser.add_argument("--validation-families", nargs="+", default=[])
    parser.add_argument("--model-seed", type=int, help="Record a requested base seed only if appropriate for your provider.")
    parser.add_argument("--output", type=Path, default=Path("reports/plan.json"))
    args = parser.parse_args(argv)
    if args.output.resolve() == args.pack.resolve():
        parser.error("output must not overwrite the input pack")
    try:
        plan = build_plan(args.pack, model=args.model, methods=args.methods,
                          operators=args.operators, repeats=args.repeats,
                          max_model_calls=args.max_model_calls, max_evaluations=args.max_evaluations,
                          validation_families=args.validation_families, model_seed=args.model_seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({"output": str(args.output), "execution_status": "not_run",
                      **plan["reservation_totals"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
