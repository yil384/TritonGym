#!/usr/bin/env python3
"""Self-profile reviewed oracles on a public pack to qualify timing; CUDA only.

Each task's oracle is profiled as both candidate and oracle through the shared
scorer (scoring.profile_candidate), unchanged. Because the two sides run the
same source, the per-case ratio candidate_median / oracle_median measures the
candidate-only runtime-guard overhead (instrumentation bias) on that shape, and
the relative IQRs measure timing stability. Run the command at least twice, in
separate processes, with distinct --label values; one process's samples are not
independent observations. Without CUDA every task row is blocked_no_cuda and no
timing is produced. Existing output files are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.experiments import profiling  # noqa: E402
from benchmark.taskpacks import core, gpu_validate, scoring  # noqa: E402


DEFAULT_PACK = ROOT / "benchmark/taskpacks/performance.json"
DEFAULT_CONFIG = ROOT / "examples/experiments/performance-profile.json"


def guard_bias_rows(report):
    """Per-case same-source timing ratios; (rows, None) or (None, message)."""
    rows = []
    for case in report.get("cases", []):
        candidate, oracle = case.get("candidate_timing"), case.get("oracle_timing")
        if not candidate or not oracle:
            rows.append({"case_id": case.get("case_id"), "status": case.get("status"),
                         "candidate_over_oracle_median": None})
            continue
        if oracle["median_ms"] <= 0:
            return None, f"{case.get('case_id')}: nonpositive oracle median"
        rows.append({"case_id": case.get("case_id"), "status": case.get("status"),
                     "candidate_median_ms": candidate["median_ms"], "oracle_median_ms": oracle["median_ms"],
                     "candidate_relative_iqr": candidate["relative_iqr"],
                     "oracle_relative_iqr": oracle["relative_iqr"],
                     "candidate_over_oracle_median": candidate["median_ms"] / oracle["median_ms"]})
    return rows, None


def self_profile(pack_path, config_path, *, tasks=None, label="run-1"):
    pack_path, config_path = Path(pack_path), Path(config_path)
    pack = core.load_pack(pack_path)
    task_ids = list(tasks) if tasks else [task["id"] for task in pack["tasks"]]
    # The shared loader requires the manifest's exact oracle set; select afterward.
    configured = json.loads(config_path.read_text()).get("oracles", {})
    if not isinstance(configured, dict) or set(task_ids) - set(configured):
        raise ValueError("profile manifest lacks an oracle for a requested task")
    configs = profiling.load_config(config_path, set(configured))
    report = {"schema_version": 1, "label": label, "purpose": "same-source oracle self-profile",
              "pack_path": str(pack_path.resolve()), "protocol_version": pack["protocol_version"],
              "pack_sha256": hashlib.sha256(pack_path.read_bytes()).hexdigest(),
              "profile_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
              "environment": gpu_validate._environment(), "scored_submission": False,
              "tasks": []}
    for task_id in task_ids:
        task = core.load_task(pack, task_id)
        config = configs[task_id]
        source = config["oracle_code"]
        result = scoring.profile_candidate(
            task, source, source, protocol_version=pack["protocol_version"], device="cuda",
            settings=config.get("settings"), timeout=config.get("timeout", 120),
            max_input_elements=config.get("max_input_elements", 8_388_608))
        rows, error = guard_bias_rows(result)
        report["tasks"].append({"task_id": task_id, "status": result["status"],
                                "qualified": result["qualified"], "oracle_sha256": core.code_sha256(source),
                                "guard_bias": rows, "guard_bias_error": error, "raw_profile": result})
    report["all_qualified"] = all(row["qualified"] for row in report["tasks"])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--profile-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--label", default="run-1", help="Distinguish independent process invocations.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output exists; evidence is never overwritten, choose a new path")
    try:
        report = self_profile(args.pack, args.profile_config, tasks=args.tasks, label=args.label)
    except (core.PackError, OSError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "all_qualified": report["all_qualified"],
                      "tasks": {row["task_id"]: row["status"] for row in report["tasks"]}}, indent=2))
    return 0 if report["all_qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
