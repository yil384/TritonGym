"""Pinned public profiling configuration and independently checked cost evidence.

Profile attempts have their own finite cap. They never masquerade as a single
correctness check: reservations and actual repeated GPU work remain explicit.
"""
from __future__ import annotations

import copy
import ast
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
from collections import Counter

from benchmark.taskpacks import core, eligibility, matched_timing, scoring


HASH = re.compile(r"[0-9a-f]{64}")
STATUSES = {"profiled", "candidate_incorrect", "candidate_error", "oracle_error",
            "reference_error", "ineligible", "timing_unstable", "timing_error",
            "blocked_no_cuda", "timeout", "worker_error", "eligibility_error", "sources_changed"}
INFRASTRUCTURE_FAILURES = {"oracle_error", "reference_error", "timing_error",
                           "blocked_no_cuda", "timeout", "worker_error", "eligibility_error", "sources_changed"}
ORACLE_IMPORT_ROOTS = {"torch", "triton", "math", "typing", "functools", "operator",
                       "collections", "itertools", "dataclasses"}
# The diagnostic protocol is the default; its identity carries no
# ``timing_protocol`` key, so existing diagnostic identities are unchanged.
DIAGNOSTIC_TIMING_PROTOCOL = "diagnostic_v1"
TIMING_PROTOCOLS = (DIAGNOSTIC_TIMING_PROTOCOL, matched_timing.TIMING_PROTOCOL)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_paths(timing_protocol=DIAGNOSTIC_TIMING_PROTOCOL):
    paths = {"scorer": Path(scoring.__file__), "eligibility": Path(eligibility.__file__),
             "profile_adapter": Path(__file__)}
    if timing_protocol == matched_timing.TIMING_PROTOCOL:
        paths["matched_scorer"] = Path(matched_timing.__file__)
    return paths


def timing_protocol(identity):
    """The timing protocol a profile identity (or report) declares; absence means diagnostic."""
    if identity is None:
        return None
    return identity.get("timing_protocol", DIAGNOSTIC_TIMING_PROTOCOL)


def _matched(identity):
    return timing_protocol(identity) == matched_timing.TIMING_PROTOCOL


def metric_name(identity):
    """The only speedup field a report under this identity may carry."""
    return matched_timing.METRIC_NAME if _matched(identity) else "speedup_vs_oracle"


def _normalize_settings(protocol, settings):
    if protocol == matched_timing.TIMING_PROTOCOL:
        settings, error = matched_timing.normalize_settings(settings)
        _require(error is None, error or "")
        return settings
    return scoring.normalize_settings(settings)


def profile_function(identity):
    """The scorer entry point for this identity (looked up at call time)."""
    return matched_timing.profile_candidate_matched if _matched(identity) else scoring.profile_candidate


def prepare(config, *, device):
    """Normalize a trusted operator configuration without executing its oracle."""
    if config is None:
        return None
    _require(device == "cuda", "profiling requires CUDA; CPU timings are not a substitute")
    _require(isinstance(config, dict)
             and set(config).issubset({"oracle_code", "max_profile_calls", "settings",
                                       "timeout", "max_input_elements", "timing_protocol"}),
             "invalid profiling configuration")
    protocol = config.get("timing_protocol", DIAGNOSTIC_TIMING_PROTOCOL)
    _require(protocol in TIMING_PROTOCOLS, "timing_protocol must be diagnostic_v1 or matched_replay_v1")
    code = config.get("oracle_code")
    _require(isinstance(code, str) and code.strip() and len(code.encode()) <= 1_048_576,
             "profiling requires a bounded, nonempty oracle source")
    # Trusted, reviewed oracles must be self-contained. This catches ordinary
    # unpinned helper imports; it is not a hostile-Python security boundary.
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("oracle source must be valid Python") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            _require(all(alias.name.split(".")[0] in ORACLE_IMPORT_ROOTS for alias in node.names),
                     "oracle must be self-contained; unsupported helper import")
        elif isinstance(node, ast.ImportFrom):
            _require(node.level == 0 and node.module is not None
                     and node.module.split(".")[0] in ORACLE_IMPORT_ROOTS,
                     "oracle must be self-contained; unsupported helper import")
        elif isinstance(node, ast.Name) and node.id in {"__import__", "exec", "eval", "compile"}:
            raise ValueError("oracle dynamic code loading is not supported")
    cap = config.get("max_profile_calls")
    _require(type(cap) is int and 1 <= cap <= 100, "max_profile_calls must be in [1, 100]")
    timeout = config.get("timeout", 120)
    _require(type(timeout) in {int, float} and math.isfinite(timeout) and 0 < timeout <= 3600,
             "profile timeout must be finite and in (0, 3600]")
    elements = config.get("max_input_elements", 8_388_608)
    _require(type(elements) is int and 0 < elements <= 134_217_728,
             "profile input limit must be in [1, 134217728]")
    settings = _normalize_settings(protocol, config.get("settings"))
    identity = {"schema_version": 1, "protocol_version": scoring.SCORING_PROTOCOL_VERSION,
                "max_profile_calls": cap, "timeout": timeout, "max_input_elements": elements,
                "settings": settings, "oracle_sha256": core.code_sha256(code),
                "source_sha256": {name: _hash_file(path) for name, path in source_paths(protocol).items()}}
    if protocol == matched_timing.TIMING_PROTOCOL:
        identity.update(protocol_version=matched_timing.MATCHED_PROTOCOL_VERSION, timing_protocol=protocol)
    return identity


def validate_identity(identity):
    _require(isinstance(identity, dict) and type(identity.get("schema_version")) is int
             and identity["schema_version"] == 1, "invalid profile identity")
    protocol = timing_protocol(identity)
    _require(protocol in TIMING_PROTOCOLS and (protocol != DIAGNOSTIC_TIMING_PROTOCOL
                                               or "timing_protocol" not in identity),
             "unsupported timing protocol")
    _require(identity.get("protocol_version") == (matched_timing.MATCHED_PROTOCOL_VERSION if _matched(identity)
                                                   else scoring.SCORING_PROTOCOL_VERSION),
             "unsupported profile protocol")
    _require(type(identity.get("max_profile_calls")) is int
             and 1 <= identity["max_profile_calls"] <= 100, "invalid profile cap")
    _require(type(identity.get("timeout")) in {int, float}
             and math.isfinite(identity["timeout"]) and 0 < identity["timeout"] <= 3600,
             "invalid profile timeout")
    _require(type(identity.get("max_input_elements")) is int
             and 0 < identity["max_input_elements"] <= 134_217_728, "invalid profile input cap")
    try:
        normalized = _normalize_settings(protocol, identity.get("settings"))
    except ValueError:
        normalized = None
    _require(normalized == identity.get("settings"), "invalid normalized profile settings")
    hashes = identity.get("source_sha256")
    _require(isinstance(hashes, dict) and set(hashes) == set(source_paths(protocol)),
             "invalid profile source identity")
    for value in [identity.get("oracle_sha256"), *hashes.values()]:
        _require(isinstance(value, str) and HASH.fullmatch(value), "invalid profile source hash")


def reservation(identity, case_count):
    if _matched(identity):
        result, error = matched_timing.work_reservation(case_count, identity["settings"])
        _require(error is None, error or "")
        return result
    return scoring.work_reservation(case_count, identity["settings"])


def gpu_ms_fields(identity):
    return list(matched_timing.GPU_MS_FIELDS) if _matched(identity) else ["sampled_gpu_ms"]


def empty_usage(identity, case_count):
    keys = [*reservation(identity, case_count), *gpu_ms_fields(identity)]
    return {"profile_calls": 0, "profile_failures": 0,
            "max_profile_calls": identity["max_profile_calls"],
            "reserved_work": {key: 0 for key in reservation(identity, case_count)},
            "known_work": {key: 0 for key in keys},
            "unknown_work_calls": {key: 0 for key in keys},
            "known_wall_seconds": 0, "unknown_wall_calls": 0}


def charge(usage, identity, case_count):
    _require(usage["profile_calls"] < identity["max_profile_calls"], "profile budget exhausted")
    usage["profile_calls"] += 1
    for key, value in reservation(identity, case_count).items():
        usage["reserved_work"][key] += value


def account(usage, report):
    usage["profile_failures"] += int(not report["qualified"])
    for key in usage["known_work"]:
        value = report["work"][key]
        if value is None:
            usage["unknown_work_calls"][key] += 1
        else:
            usage["known_work"][key] += value
    wall = report.get("wall_seconds")
    if wall is None:
        usage["unknown_wall_calls"] += 1
    else:
        usage["known_wall_seconds"] += wall


def account_invalid(usage):
    """An invalid selection consumes a call but runs no GPU work."""
    usage["profile_failures"] += 1


def snapshot(usage):
    result = copy.deepcopy(usage)
    result["remaining_calls"] = result["max_profile_calls"] - result["profile_calls"]
    result["work"] = {key: None if result["unknown_work_calls"][key] else value
                      for key, value in result["known_work"].items()}
    result["wall_seconds"] = None if result["unknown_wall_calls"] else result["known_wall_seconds"]
    return result


def _close(actual, expected, message):
    _require(type(actual) in {int, float} and math.isfinite(actual)
             and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-9), message)


def _eligible(evidence, policy_hash, *, cuda):
    _require(isinstance(evidence, dict) and evidence.get("eligible") is True
             and evidence.get("status") == "eligible"
             and evidence.get("policy_version") == eligibility.POLICY_VERSION
             and evidence.get("policy_sha256") == policy_hash,
             "profile lacks matching runtime eligibility evidence")
    _require(evidence.get("denied_ops") == {} and evidence.get("observation_problems") == [],
             "eligible profile contains runtime policy violations")
    launches = evidence.get("triton_launches")
    _require(isinstance(launches, list) and launches
             and all(isinstance(row, dict) and isinstance(row.get("kernel_name"), str)
                     and row["kernel_name"] for row in launches), "eligible profile lacks Triton launches")
    if cuda:
        events = evidence.get("cuda_kernel_events")
        _require(isinstance(events, list) and events and evidence.get("unmatched_cuda_events") == [],
                 "eligible profile lacks CUDA kernel evidence")
        for event in events:
            _require(isinstance(event, dict) and isinstance(event.get("kernel_name"), str),
                     "invalid CUDA kernel event")
            duration = event.get("duration_us")
            _require(type(duration) in {int, float} and math.isfinite(duration) and duration > 0,
                     "invalid CUDA kernel duration")
        _require(Counter(row["kernel_name"] for row in launches)
                 == Counter(row["kernel_name"] for row in events), "Triton launches differ from CUDA events")


def _complete_case(row, identity):
    settings = identity["settings"]
    _require(row.get("candidate_correctness") is True, "timed case lacks correctness")
    _eligible(row.get("eligibility"), identity["source_sha256"]["eligibility"], cuda=True)
    summaries = {}
    for role in ("candidate", "oracle"):
        saved = row.get(role + "_timing")
        _require(isinstance(saved, dict) and isinstance(saved.get("samples_ms"), list)
                 and len(saved["samples_ms"]) == settings["measured_iterations"],
                 "timed case has incomplete samples")
        computed = scoring.summarize_samples(saved["samples_ms"], settings["max_relative_iqr"])
        for key in ("median_ms", "q1_ms", "q3_ms", "relative_iqr"):
            _close(saved.get(key), computed[key], "timing summary differs from raw samples")
        _require(type(saved.get("stable")) is bool and saved["stable"] == computed["stable"],
                 "stability differs from raw samples")
        summaries[role] = computed
    stable = all(summary["stable"] for summary in summaries.values())
    _require(row.get("status") == ("profiled" if stable else "timing_unstable"),
             "case qualification differs from timing stability")
    if stable:
        _close(row.get("speedup_vs_oracle"), summaries["oracle"]["median_ms"] / summaries["candidate"]["median_ms"],
               "case speedup differs from raw samples")
    else:
        _require(row.get("speedup_vs_oracle") is None, "unstable case has a speedup")
    guards = row.get("guarded_invocations")
    phases = (["warmup"] * settings["warmup_iterations"]
              + ["measured"] * settings["measured_iterations"] + ["correctness"])
    _require(isinstance(guards, list) and len(guards) == len(phases), "timed case lacks per-call runtime guards")
    for index, (guard, phase) in enumerate(zip(guards, phases)):
        _require(isinstance(guard, dict) and guard.get("phase") == phase
                 and type(guard.get("invocation_index")) is int and guard["invocation_index"] == index,
                 "runtime guard sequence differs")
        _eligible(guard.get("evidence"), identity["source_sha256"]["eligibility"], cuda=False)
    return sum(sum(summary["samples_ms"]) for summary in summaries.values())


def validate_report(report, run_identity, candidate):
    """Validate the scorer envelope before feedback, selection, or aggregation."""
    identity = run_identity["profiling"]
    if _matched(identity):
        return validate_matched_report(report, run_identity, candidate)
    _require(isinstance(report, dict) and report.get("status") in STATUSES,
             "invalid profile report status")
    _require(type(report.get("qualified")) is bool and report.get("scored_submission") is False,
             "invalid public profile qualification")
    _require(report["qualified"] == (report["status"] == "profiled"), "inconsistent profile qualification")
    correctness = report.get("candidate_correctness")
    _require(correctness is None or type(correctness) is bool, "invalid profile correctness")
    _require(not report["qualified"] or correctness is True, "qualified profile lacks correctness")
    _require(report["status"] not in {"candidate_incorrect", "candidate_error"} or correctness is False,
             "candidate failure lacks a failing observation")
    expected = {"task_id": run_identity["task_id"], "candidate_sha256": candidate,
                "oracle_sha256": identity["oracle_sha256"], "protocol_version": run_identity["protocol_version"],
                "task_definition_sha256": run_identity["task_definition_sha256"],
                "reference_sha256": run_identity["reference_sha256"], "device": "cuda",
                "case_count": len(run_identity["public_case_ids"]), "settings": identity["settings"],
                "scorer_sha256": identity["source_sha256"]["scorer"],
                "eligibility_sha256": identity["source_sha256"]["eligibility"]}
    expected.update(schema_version=1, scoring_protocol_version=identity["protocol_version"],
                    checker_sha256=run_identity["checker_sha256"], timeout=identity["timeout"],
                    max_input_elements=identity["max_input_elements"], redact_env=run_identity["redact_env"],
                    private_evaluation="not_run", leaderboard_ready=False,
                    timing_protocol="cuda_events_device_completion_fresh_inputs_checked_every_invocation",
                    latency_metric="synchronized_invocation_latency", host_completion_gap_in_timing=True,
                    start_event_synchronized_before_invocation=True,
                    sample_order="alternating_candidate_oracle_pairs", oracle_kind="supplied_callable",
                    input_reset_in_timing=False, initial_compilation_in_timing=False,
                    later_recompilation_policy="included_if_triggered_by_timed_invocation",
                    timed_output_validation="every_invocation_after_end_event",
                    candidate_runtime_guard_in_timing=True, oracle_runtime_guard_in_timing=False)
    _require(all(report.get(key) == value for key, value in expected.items()), "profile report identity differs")
    cases = report.get("cases")
    _require(isinstance(cases, list) and all(isinstance(row, dict) for row in cases), "invalid profile cases")
    ids = [row.get("case_id") for row in cases]
    _require(all(isinstance(name, str) for name in ids) and len(ids) == len(set(ids))
             and set(ids).issubset(run_identity["public_case_ids"]), "unknown or repeated profile case")
    if report["qualified"]:
        _require(set(ids) == set(run_identity["public_case_ids"]), "qualified profile is incomplete")
    ratio = report.get("speedup_vs_oracle")
    if report["qualified"]:
        _require(type(ratio) in {int, float} and math.isfinite(ratio) and ratio > 0, "invalid public speedup")
    else:
        _require(ratio is None, "unqualified profile has a speedup")
    caps = reservation(identity, len(run_identity["public_case_ids"]))
    _require(report.get("work_reserved") == caps, "profile work reservation differs")
    work = report.get("work")
    _require(isinstance(work, dict) and set(work) == {*caps, "sampled_gpu_ms"}, "invalid profile work accounting")
    for key, value in work.items():
        if value is None:
            _require(not report["qualified"], "qualified profile has unknown work")
        elif key == "sampled_gpu_ms":
            _require(type(value) in {int, float} and math.isfinite(value) and value >= 0, "invalid sampled GPU time")
        else:
            _require(type(value) is int and 0 <= value <= caps[key], "profile exceeded its work reservation")
    wall = report.get("wall_seconds")
    _require(wall is None or type(wall) in {int, float} and math.isfinite(wall) and wall >= 0,
             "invalid profile wall time")
    _require(isinstance(report.get("timing_status"), str) and isinstance(report.get("triton_eligibility"), str),
             "profile lacks timing and eligibility statuses")
    sample_total = 0.0
    for row in cases:
        if row.get("status") in {"profiled", "timing_unstable"}:
            sample_total += _complete_case(row, identity)
    if report["status"] in {"profiled", "timing_unstable"}:
        _require(set(ids) == set(run_identity["public_case_ids"]) and correctness is True
                 and all(row.get("status") in {"profiled", "timing_unstable"} for row in cases),
                 "completed profile lacks all public cases")
        stable = all(row["status"] == "profiled" for row in cases)
        _require(report["qualified"] == stable and report["timing_status"] == ("measured" if stable else "unstable")
                 and report["triton_eligibility"] == "eligible_under_runtime_policy_v1",
                 "profile qualification metadata differs")
        _require(all(work[key] == value for key, value in caps.items()), "completed profile work is incomplete")
        _close(work["sampled_gpu_ms"], sample_total, "sampled GPU interval differs from raw samples")
        _require(report.get("precision") == {"float32_matmul_precision": "highest",
                 "cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": False}, "profile precision policy differs")
        _require(report.get("execution_defaults") == {"dtype": "torch.float32", "device": "cpu"},
                 "profile tensor defaults differ")
        runtime = report.get("runtime")
        _require(isinstance(runtime, dict) and all(runtime.get(key) == run_identity["runtime"].get(key)
                  for key in ("python", "torch", "triton", "cuda_runtime")), "profile runtime differs")
        _require(report.get("gpu") == {"name": run_identity["runtime"].get("gpu"),
                  "compute_capability": run_identity["runtime"].get("compute_capability"),
                  "memory_bytes": run_identity["runtime"].get("gpu_memory_bytes")},
                 "profile GPU differs from the pinned run device")
        if stable:
            expected_ratio = math.exp(statistics.mean(math.log(row["speedup_vs_oracle"]) for row in cases))
            _close(ratio, expected_ratio, "aggregate speedup differs from public case samples")
    return "evaluator_error" if report["status"] in INFRASTRUCTURE_FAILURES else None


def _complete_matched_case(row, identity):
    """Recompute one timed matched case from raw evidence; return (interval sum, calibration sum, K)."""
    settings = identity["settings"]
    metric = matched_timing.METRIC_NAME
    _require("speedup_vs_oracle" not in row, "matched case carries a diagnostic speedup field")
    _require(row.get("candidate_correctness") is True and row.get("qualification") == "passed",
             "timed matched case lacks guarded qualification")
    _eligible(row.get("eligibility"), identity["source_sha256"]["eligibility"], cuda=True)
    saved = row.get("calibration")
    _require(isinstance(saved, dict) and isinstance(saved.get("oracle_single_call_samples_ms"), list)
             and len(saved["oracle_single_call_samples_ms"]) == settings["calibration_iterations"]
             and type(saved.get("mutating_inputs")) is bool, "invalid batch calibration")
    calibration, error = matched_timing.calibrate_batch(
        saved["oracle_single_call_samples_ms"], target_interval_ms=settings["target_interval_ms"],
        max_batch_invocations=settings["max_batch_invocations"], input_elements=saved.get("input_elements"),
        output_elements=saved.get("output_elements"), mutating=saved["mutating_inputs"],
        max_batch_elements=settings["replay_memory_factor"] * identity["max_input_elements"])
    _require(error is None, "invalid batch calibration")
    recorded = saved.get("refinement")
    _require(isinstance(recorded, list) and all(isinstance(step, dict) for step in recorded),
             "invalid batch calibration refinement")
    replay = iter(recorded)

    def measure(size):
        step = next(replay, None)
        _require(step is not None and step.get("batch_invocations") == size,
                 "batch calibration refinement differs from its rule")
        return step.get("interval_ms")

    calibration, error = matched_timing.refine_batch(calibration, measure,
                                                     rounds=settings["calibration_refine_rounds"])
    _require(error is None and next(replay, None) is None, "batch calibration refinement differs from its rule")
    for key, value in calibration.items():
        if isinstance(value, float):
            _close(saved.get(key), value, "batch calibration differs from its samples")
        else:
            _require(saved.get(key) == value, "batch calibration differs from its samples")
    batch = calibration["batch_invocations"]
    summaries = {}
    for role in ("candidate", "oracle"):
        timing = row.get(role + "_timing")
        _require(isinstance(timing, dict) and timing.get("batch_invocations") == batch,
                 "candidate and oracle batch sizes differ")
        intervals = timing.get("interval_samples_ms")
        _require(isinstance(intervals, list) and len(intervals) == settings["measured_iterations"],
                 "timed matched case has incomplete samples")
        computed, error = matched_timing.summarize_batches(intervals, batch, settings["max_relative_iqr"])
        _require(error is None, "invalid matched timing samples")
        _require(isinstance(timing.get("samples_ms"), list) and len(timing["samples_ms"]) == len(intervals),
                 "per-invocation latencies differ from raw intervals")
        for saved_value, value in zip(timing["samples_ms"], computed["samples_ms"]):
            _close(saved_value, value, "per-invocation latencies differ from raw intervals")
        for key in ("median_ms", "q1_ms", "q3_ms", "relative_iqr"):
            _close(timing.get(key), computed[key], "timing summary differs from raw samples")
        _require(type(timing.get("stable")) is bool and timing["stable"] == computed["stable"],
                 "stability differs from raw samples")
        summaries[role] = computed
    achieved = statistics.median(summaries["oracle"]["interval_samples_ms"])
    _close(saved.get("achieved_oracle_median_interval_ms"), achieved, "achieved batch interval differs from samples")
    _require(saved.get("target_interval_reached") is (achieved >= settings["target_interval_ms"]),
             "achieved batch interval differs from samples")
    stable = all(summary["stable"] for summary in summaries.values())
    _require(row.get("status") == ("profiled" if stable else "timing_unstable"),
             "case qualification differs from timing stability")
    if stable:
        _close(row.get(metric), summaries["oracle"]["median_ms"] / summaries["candidate"]["median_ms"],
               "case matched speedup differs from raw samples")
    else:
        _require(row.get(metric) is None, "unstable case has a speedup")
    positions = matched_timing.sentinel_positions(settings["measured_iterations"], settings["sentinel_interval"])
    _require(row.get("sentinels") == [{"before_sample": index, "status": "passed"} for index in positions],
             "sentinel sequence differs")
    guards = row.get("guarded_invocations")
    phases = ["warmup"] * settings["warmup_iterations"] + ["sentinel"] * len(positions) + ["correctness"]
    _require(isinstance(guards, list) and len(guards) == len(phases), "timed case lacks per-call runtime guards")
    for index, (guard, phase) in enumerate(zip(guards, phases)):
        _require(isinstance(guard, dict) and guard.get("phase") == phase
                 and type(guard.get("invocation_index")) is int and guard["invocation_index"] == index,
                 "runtime guard sequence differs")
        _eligible(guard.get("evidence"), identity["source_sha256"]["eligibility"], cuda=False)
    refinement_calls = sum(step["batch_invocations"] for step in calibration["refinement"])
    return (sum(sum(summary["interval_samples_ms"]) for summary in summaries.values()),
            sum(saved["oracle_single_call_samples_ms"]) + sum(step["interval_ms"] for step in calibration["refinement"]),
            batch, refinement_calls)


def _matched_expected_fields(run_identity, candidate):
    identity = run_identity["profiling"]
    settings = identity["settings"]
    return {"schema_version": 1, "task_id": run_identity["task_id"], "candidate_sha256": candidate,
            "oracle_sha256": identity["oracle_sha256"], "protocol_version": run_identity["protocol_version"],
            "task_definition_sha256": run_identity["task_definition_sha256"],
            "reference_sha256": run_identity["reference_sha256"], "device": "cuda",
            "case_count": len(run_identity["public_case_ids"]), "settings": settings,
            "scorer_sha256": identity["source_sha256"]["scorer"],
            "eligibility_sha256": identity["source_sha256"]["eligibility"],
            "matched_scorer_sha256": identity["source_sha256"]["matched_scorer"],
            "checker_sha256": run_identity["checker_sha256"],
            "scoring_protocol_version": identity["protocol_version"], "timeout": identity["timeout"],
            "max_input_elements": identity["max_input_elements"],
            "max_batch_elements": settings["replay_memory_factor"] * identity["max_input_elements"],
            "sentinel_positions": matched_timing.sentinel_positions(settings["measured_iterations"],
                                                                    settings["sentinel_interval"]),
            "redact_env": run_identity["redact_env"], "private_evaluation": "not_run",
            "leaderboard_ready": False, **matched_timing.PROTOCOL_FLAGS}


def validate_matched_report(report, run_identity, candidate):
    """Validate a matched_replay_v1 envelope; never accepts a diagnostic speedup field."""
    identity = run_identity["profiling"]
    metric = matched_timing.METRIC_NAME
    _require(isinstance(report, dict) and report.get("status") in STATUSES, "invalid profile report status")
    _require("speedup_vs_oracle" not in report, "matched report carries a diagnostic speedup field")
    _require(type(report.get("qualified")) is bool and report.get("scored_submission") is False,
             "invalid public profile qualification")
    _require(report["qualified"] == (report["status"] == "profiled"), "inconsistent profile qualification")
    correctness = report.get("candidate_correctness")
    _require(correctness is None or type(correctness) is bool, "invalid profile correctness")
    _require(not report["qualified"] or correctness is True, "qualified profile lacks correctness")
    _require(report["status"] not in {"candidate_incorrect", "candidate_error"} or correctness is False,
             "candidate failure lacks a failing observation")
    expected = _matched_expected_fields(run_identity, candidate)
    _require(all(report.get(key) == value for key, value in expected.items()), "profile report identity differs")
    cases = report.get("cases")
    _require(isinstance(cases, list) and all(isinstance(row, dict) for row in cases), "invalid profile cases")
    ids = [row.get("case_id") for row in cases]
    _require(all(isinstance(name, str) for name in ids) and len(ids) == len(set(ids))
             and set(ids).issubset(run_identity["public_case_ids"]), "unknown or repeated profile case")
    ratio = report.get(metric)
    if report["qualified"]:
        _require(set(ids) == set(run_identity["public_case_ids"]), "qualified profile is incomplete")
        _require(type(ratio) in {int, float} and math.isfinite(ratio) and ratio > 0, "invalid matched speedup")
    else:
        _require(ratio is None, "unqualified profile has a speedup")
    caps = reservation(identity, len(run_identity["public_case_ids"]))
    _require(report.get("work_reserved") == caps, "profile work reservation differs")
    work = report.get("work")
    _require(isinstance(work, dict) and set(work) == {*caps, *matched_timing.GPU_MS_FIELDS},
             "invalid profile work accounting")
    for key, value in work.items():
        if value is None:
            _require(not report["qualified"], "qualified profile has unknown work")
        elif key in matched_timing.GPU_MS_FIELDS:
            _require(type(value) in {int, float} and math.isfinite(value) and value >= 0, "invalid sampled GPU time")
        else:
            _require(type(value) is int and 0 <= value <= caps[key], "profile exceeded its work reservation")
    wall = report.get("wall_seconds")
    _require(wall is None or type(wall) in {int, float} and math.isfinite(wall) and wall >= 0,
             "invalid profile wall time")
    for key in ("timing_status", "triton_eligibility", "qualification_status", "sentinel_status"):
        _require(isinstance(report.get(key), str), "profile lacks timing, eligibility, or sentinel statuses")
    _require(all(row.get(metric) is None for row in cases if row.get("status") != "profiled"),
             "untimed case has a speedup")
    totals = {"sampled_gpu_ms": 0.0, "calibration_gpu_ms": 0.0}
    expected_work = {key: 0 for key in caps}
    for row in cases:
        if row.get("status") in {"profiled", "timing_unstable"}:
            intervals, calibration, batch, refinement_calls = _complete_matched_case(row, identity)
            totals["sampled_gpu_ms"] += intervals
            totals["calibration_gpu_ms"] += calibration
            for key, value in matched_timing.expected_case_work(identity["settings"], batch,
                                                                refinement_calls).items():
                expected_work[key] += value
    if report["status"] in {"profiled", "timing_unstable"}:
        _require(set(ids) == set(run_identity["public_case_ids"]) and correctness is True
                 and all(row.get("status") in {"profiled", "timing_unstable"} for row in cases),
                 "completed profile lacks all public cases")
        stable = all(row["status"] == "profiled" for row in cases)
        _require(report["qualified"] == stable and report["timing_status"] == ("measured" if stable else "unstable")
                 and report["triton_eligibility"] == "eligible_under_runtime_policy_v1"
                 and report["qualification_status"] == "passed" and report["sentinel_status"] == "clean",
                 "profile qualification metadata differs")
        _require(all(work[key] == value for key, value in expected_work.items()),
                 "completed profile work differs from its calibrated batches")
        for key, value in totals.items():
            _close(work[key], value, "sampled GPU interval differs from raw samples")
        _require(report.get("precision") == {"float32_matmul_precision": "highest",
                 "cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": False}, "profile precision policy differs")
        _require(report.get("execution_defaults") == {"dtype": "torch.float32", "device": "cpu"},
                 "profile tensor defaults differ")
        runtime = report.get("runtime")
        _require(isinstance(runtime, dict) and all(runtime.get(key) == run_identity["runtime"].get(key)
                  for key in ("python", "torch", "triton", "cuda_runtime")), "profile runtime differs")
        _require(report.get("gpu") == {"name": run_identity["runtime"].get("gpu"),
                  "compute_capability": run_identity["runtime"].get("compute_capability"),
                  "memory_bytes": run_identity["runtime"].get("gpu_memory_bytes")},
                 "profile GPU differs from the pinned run device")
        if stable:
            expected_ratio = math.exp(statistics.mean(math.log(row[metric]) for row in cases))
            _close(ratio, expected_ratio, "aggregate matched speedup differs from public case samples")
    return "evaluator_error" if report["status"] in INFRASTRUCTURE_FAILURES else None


def matched_failure_report(identity, candidate, error_type):
    """Matched counterpart of ``failure_report``: unknown work stays unknown."""
    caps = reservation(identity["profiling"], len(identity["public_case_ids"]))
    return {**_matched_expected_fields(identity, candidate), "status": "worker_error", "qualified": False,
            "scored_submission": False, "candidate_correctness": None, matched_timing.METRIC_NAME: None,
            "timing_status": "not_measured", "triton_eligibility": "inconclusive",
            "qualification_status": "not_run", "sentinel_status": "not_run",
            "work_reserved": caps, "cases": [], "wall_seconds": None,
            "work": {key: None for key in [*caps, *matched_timing.GPU_MS_FIELDS]}, "error_type": error_type}


def selected_correct(check, profile):
    return check["all_correct"] and (profile is None or profile.get("candidate_correctness") is not False)


def failure_report(identity, candidate, error_type):
    """Unknown work stays unknown if the scorer itself fails to return evidence."""
    config = identity["profiling"]
    if _matched(config):
        return matched_failure_report(identity, candidate, error_type)
    return {"schema_version": 1, "status": "worker_error", "qualified": False, "scored_submission": False,
            "candidate_correctness": None, "task_id": identity["task_id"],
            "candidate_sha256": candidate, "oracle_sha256": config["oracle_sha256"],
            "protocol_version": identity["protocol_version"], "device": "cuda",
            "task_definition_sha256": identity["task_definition_sha256"],
            "reference_sha256": identity["reference_sha256"],
            "case_count": len(identity["public_case_ids"]), "settings": config["settings"],
            "scorer_sha256": config["source_sha256"]["scorer"],
            "eligibility_sha256": config["source_sha256"]["eligibility"],
            "checker_sha256": identity["checker_sha256"],
            "scoring_protocol_version": config["protocol_version"],
            "timeout": config["timeout"], "max_input_elements": config["max_input_elements"],
            "redact_env": identity["redact_env"], "private_evaluation": "not_run", "leaderboard_ready": False,
            "timing_protocol": "cuda_events_device_completion_fresh_inputs_checked_every_invocation",
            "latency_metric": "synchronized_invocation_latency", "host_completion_gap_in_timing": True,
            "start_event_synchronized_before_invocation": True,
            "sample_order": "alternating_candidate_oracle_pairs", "oracle_kind": "supplied_callable",
            "input_reset_in_timing": False, "initial_compilation_in_timing": False,
            "later_recompilation_policy": "included_if_triggered_by_timed_invocation",
            "timed_output_validation": "every_invocation_after_end_event",
            "candidate_runtime_guard_in_timing": True, "oracle_runtime_guard_in_timing": False,
            "work_reserved": reservation(config, len(identity["public_case_ids"])),
            "cases": [], "speedup_vs_oracle": None, "timing_status": "not_measured",
            "triton_eligibility": "inconclusive", "wall_seconds": None,
            "work": {key: None for key in [*reservation(config, len(identity["public_case_ids"])), "sampled_gpu_ms"]},
            "error_type": error_type}


def selected_metadata(profile):
    return {"timing_status": "not_measured" if profile is None else profile["timing_status"],
            "triton_eligibility": "not_checked" if profile is None else profile["triton_eligibility"]}


def comparison_identity(identity):
    if identity is None:
        return None
    validate_identity(identity)
    return {key: copy.deepcopy(value) for key, value in identity.items() if key != "oracle_sha256"}


class TraceValidator:
    """Reconstruct profile attempts from durable events, including failures."""

    def __init__(self, run_identity, file_loader):
        self.run_identity = run_identity
        self.identity = run_identity.get("profiling")
        self.file_loader = file_loader
        self.active = None
        self.profiles = {}
        self.usage = None
        if self.identity is not None:
            validate_identity(self.identity)
            _require(run_identity["runtime"]["device"] == "cuda", "profile evidence requires CUDA")
            self.usage = empty_usage(self.identity, len(run_identity["public_case_ids"]))
            oracle = file_loader("profiles/oracle.py")
            _require(_hash_file(oracle) == self.identity["oracle_sha256"], "frozen profile oracle differs")

    def invalidate(self, candidate):
        if self.profiles.get(candidate, {}).get("candidate_correctness") is not False:
            self.profiles.pop(candidate, None)

    def handle(self, row, checks):
        _require(self.identity is not None, "profile event without an enabled tool")
        event = row["event"]
        if event in {"profile_started", "profile_error"}:
            _require(self.active is None, "overlapping profile attempts")
            charge(self.usage, self.identity, len(self.run_identity["public_case_ids"]))
            _require(type(row.get("attempt")) is int and row["attempt"] == self.usage["profile_calls"],
                     "profile attempt number differs")
        if event == "profile_started":
            candidate = row.get("candidate_sha256")
            _require(isinstance(candidate, str) and candidate in checks
                     and selected_correct(checks[candidate], self.profiles.get(candidate)),
                     "profile candidate was not previously correct")
            source = self.file_loader(row.get("source_path"))
            _require(_hash_file(source) == candidate, "profile source hash differs")
            _require(row.get("oracle_path") == "profiles/oracle.py", "profile oracle path differs")
            expected = reservation(self.identity, len(self.run_identity["public_case_ids"]))
            _require(json.dumps(row.get("reservation"), sort_keys=True) == json.dumps(expected, sort_keys=True),
                     "profile reservation differs")
            self.active = row
        elif event == "profile_finished":
            _require(self.active is not None and type(row.get("attempt")) is int
                     and row["attempt"] == self.active["attempt"], "profile completion has no matching start")
            candidate = self.active["candidate_sha256"]
            failure = validate_report(row.get("report"), self.run_identity, candidate)
            wall = row["report"].get("wall_seconds")
            if wall is not None:
                _require(wall <= row["elapsed_seconds"] - self.active["elapsed_seconds"],
                         "profile wall time exceeds its recorded interval")
            account(self.usage, row["report"])
            self.profiles[candidate] = row["report"]
            self.active = None
            return failure
        elif event == "profile_error":
            _require(row.get("profiler_called") is False and row.get("kind") == "invalid_candidate",
                     "invalid uncalled profile attempt")
            account_invalid(self.usage)
        else:
            raise ValueError("unknown profile event")
        return None

    def validate_denial(self, row):
        _require(self.identity is not None and type(row.get("required")) is int and row["required"] == 1
                 and self.usage["profile_calls"] >= self.identity["max_profile_calls"],
                 "profile denial contradicts accounting")

    def finish(self, usage):
        _require(self.active is None, "unfinished profile attempt in completed run")
        if self.identity is None:
            _require("profiling" not in usage, "profile costs without an enabled tool")
        else:
            _require(json.dumps(usage.get("profiling"), sort_keys=True, allow_nan=False)
                     == json.dumps(snapshot(self.usage), sort_keys=True, allow_nan=False),
                     "saved profile costs differ from trace")

    def selected(self, candidate, saved):
        expected = self.profiles.get(candidate)
        _require(json.dumps(saved, sort_keys=True, allow_nan=False)
                 == json.dumps(expected, sort_keys=True, allow_nan=False),
                 "selected profile differs from latest evidence")
        return expected


def load_config(path, tasks):
    """Load one public oracle per planned task; never import it or read a key."""
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, "duplicate profile configuration field")
            result[key] = value
        return result
    path = Path(path).resolve()
    before = path.read_bytes()
    data = json.loads(before, object_pairs_hook=unique)
    _require(isinstance(data, dict) and set(data).issubset({"schema_version", "max_profile_calls", "settings",
                                                           "timeout", "max_input_elements", "oracles",
                                                           "timing_protocol"})
             and type(data.get("schema_version")) is int and data["schema_version"] == 1,
             "invalid profile configuration manifest")
    oracles = data.get("oracles")
    _require(isinstance(oracles, dict) and set(oracles) == set(tasks),
             "profile manifest must supply exactly the planned public tasks")
    base = {key: value for key, value in data.items() if key not in {"schema_version", "oracles"}}
    configs = {}
    for task, relative in oracles.items():
        _require(isinstance(relative, str) and relative, "invalid oracle source path")
        source = (path.parent / relative).resolve()
        code = source.read_bytes().decode("utf-8")
        config = {**base, "oracle_code": code}
        prepare(config, device="cuda")
        configs[task] = config
    _require(before == path.read_bytes(), "profile manifest changed while loading")
    return configs
