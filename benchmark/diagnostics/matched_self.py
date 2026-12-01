"""DIAGNOSTIC ONLY: self-vs-self check of the matched_replay_v1 timing protocol.

``matched_timing.profile_candidate_matched(task, oracle, oracle)`` times
identical source as candidate and oracle. Under a matched protocol every
per-case ratio (candidate / oracle per-invocation median) should be ~1.0. For
each case this tool reports the ratio with a paired-bootstrap 95% interval over
within-process sample pairs (reusing ``timing_bias.bootstrap_ratio``) and
whether that interval intersects ``[1 - tolerance, 1 + tolerance]``.

Verdicts: ``passed`` (every case measured and within tolerance), ``failed`` (a
measured case's interval excludes the band), ``incomplete`` (missing oracle,
any profile status other than ``profiled`` -- including ``timing_unstable`` --
an unstable case, or missing samples). Reports are labeled
``diagnostic_matched_self_vs_self`` and are never scored results. Passing this
check on one host is necessary, not sufficient, for GPU qualification of the
protocol; run it twice in separate processes on an idle device.
"""
from __future__ import annotations

import math
from pathlib import Path
import time

import torch

from benchmark.diagnostics import common, timing_bias
from benchmark.taskpacks import core, matched_timing


REPORT_KIND = "diagnostic_matched_self_vs_self"
DEFAULT_PACK = core.REPO_ROOT / "benchmark/taskpacks/performance.json"
LABELS = {"report_kind": REPORT_KIND, "scored_result": False, "scored_submission": False,
          "leaderboard_ready": False, "private_evaluation": "not_run",
          "timing_protocol": matched_timing.TIMING_PROTOCOL,
          "scoring_protocol_version": matched_timing.MATCHED_PROTOCOL_VERSION,
          "sample_independence": ("Bootstrap intervals resample within-process sample pairs; "
                                  "they are not independent task-level observations.")}
EXIT_STATUS = {"passed": 0, "failed": 1, "blocked_no_cuda": 3, "incomplete": 4}


def analyze_case(row, *, tolerance, resamples, seed):
    """``(analysis, None)`` or ``(None, error)`` for one matched case row (pure; CPU-testable)."""
    candidate, oracle = row.get("candidate_timing"), row.get("oracle_timing")
    if not isinstance(candidate, dict) or not isinstance(oracle, dict):
        return None, "case has no matched timing"
    if candidate.get("batch_invocations") != oracle.get("batch_invocations"):
        return None, "candidate and oracle batch sizes differ"
    ratio, error = timing_bias.bootstrap_ratio(candidate.get("samples_ms", []), oracle.get("samples_ms", []),
                                               resamples=resamples, seed=seed)
    if error:
        return None, error
    low, high = ratio["ci95"]
    return {"case_id": row.get("case_id"), "batch_invocations": candidate["batch_invocations"],
            "candidate_over_oracle": ratio, "tolerance": tolerance,
            "within_tolerance": low <= 1 + tolerance and high >= 1 - tolerance,
            "candidate_median_ms": candidate.get("median_ms"), "oracle_median_ms": oracle.get("median_ms"),
            "stable": bool(candidate.get("stable") and oracle.get("stable"))}, None


def verdict(tasks):
    """Overall verdict from per-task rows."""
    if not tasks or any(task.get("status") != "measured" for task in tasks):
        return "incomplete"
    cases = [case for task in tasks for case in task["cases"]]
    if not cases or any("analysis_error" in case for case in cases):
        return "incomplete"
    return "passed" if all(case["within_tolerance"] for case in cases) else "failed"


def measure(output, *, pack_path=DEFAULT_PACK, oracle_dir=None, profile_config=None, tasks=None, settings=None,
            max_input_elements=8_388_608, timeout=900, tolerance=0.05, resamples=2000, seed=0):
    """Run the self-vs-self check on every selected task; ``(report, None)`` or ``(None, error)``."""
    started = time.monotonic()
    settings, error = matched_timing.normalize_settings(settings)
    if error:
        return None, error
    if type(tolerance) not in {int, float} or not math.isfinite(tolerance) or not 0 <= tolerance < 1:
        return None, "tolerance must be finite and in [0, 1)"
    if type(resamples) is not int or not 100 <= resamples <= 100_000:
        return None, "resamples must be an integer in [100, 100000]"
    if type(max_input_elements) is not int or max_input_elements < 1:
        return None, "max_input_elements must be a positive integer"
    if type(timeout) not in {int, float} or not math.isfinite(timeout) or not 0 < timeout <= 3600:
        return None, "timeout must be finite and in (0, 3600]"
    output = Path(output)
    if output.exists():
        return None, f"{output} exists; diagnostic evidence is never overwritten"
    try:
        pack = core.load_pack(Path(pack_path))
    except (OSError, ValueError) as exc:
        return None, f"cannot load pack: {exc}"
    available = [task["id"] for task in pack["tasks"]]
    task_ids = list(available if tasks is None else tasks)
    if not task_ids or len(task_ids) != len(set(task_ids)) or set(task_ids) - set(available):
        return None, "tasks must be a nonempty, duplicate-free subset of the pack"
    if oracle_dir is None and profile_config is None:
        oracle_dir = timing_bias.DEFAULT_ORACLE_DIR
    oracles, error = timing_bias.resolve_oracles(task_ids, oracle_dir=oracle_dir, profile_config=profile_config)
    if error:
        return None, error
    cuda = torch.cuda.is_available()
    report = {**LABELS, "schema_version": 1, "status": "running", "git": common.git_identity(),
              "environment": common.environment(cuda), "pack_path": str(pack_path),
              "pack_sha256": common.sha256_file(pack_path), "protocol_version": pack["protocol_version"],
              "settings": settings, "max_input_elements": max_input_elements, "timeout": timeout,
              "tolerance": tolerance, "bootstrap_resamples": resamples, "bootstrap_seed": seed,
              "oracle_sha256": {task: None if oracles[task] is None else core.code_sha256(oracles[task][1])
                                for task in task_ids},
              "matched_sources": matched_timing.source_fingerprints(),
              "diagnostic_sha256": common.sha256_file(__file__), "tasks": []}
    if not cuda:
        report.update(status="blocked_no_cuda", verdict="blocked_no_cuda",
                      tasks=[{"task_id": task, "status": "blocked_no_cuda"} for task in task_ids],
                      message="A CUDA device is required; nothing was executed and no CPU timing was substituted.",
                      wall_seconds=time.monotonic() - started)
        common.write_json(output, report)
        return report, None
    for index, task_id in enumerate(task_ids):
        row = {"task_id": task_id, "status": "missing_oracle", "cases": []}
        report["tasks"].append(row)
        if oracles[task_id] is None:
            continue
        code = oracles[task_id][1]
        profile = matched_timing.profile_candidate_matched(
            core.load_task(pack, task_id), code, code, protocol_version=pack["protocol_version"],
            settings=settings, timeout=timeout, max_input_elements=max_input_elements)
        row.update(profile=profile, profile_status=profile["status"])
        for case_index, case in enumerate(profile.get("cases", [])):
            analysis, problem = analyze_case(case, tolerance=tolerance, resamples=resamples,
                                             seed=seed + 1000 * index + case_index)
            row["cases"].append(analysis if problem is None else {"case_id": case.get("case_id"),
                                                                  "analysis_error": problem})
        # Only a qualified, stable profile counts as measured; timing_unstable is incomplete.
        complete = (profile["status"] == "profiled" and profile.get("qualified") is True
                    and len(row["cases"]) == len(profile.get("cases", [])) and row["cases"]
                    and all(case.get("stable") is True for case in row["cases"]))
        row["status"] = "measured" if complete else "incomplete"
        common.write_json(output, report)
    report["verdict"] = verdict(report["tasks"])
    report["status"] = "measured" if report["verdict"] in {"passed", "failed"} else "incomplete"
    report["wall_seconds"] = time.monotonic() - started
    common.write_json(output, report)
    return report, None
