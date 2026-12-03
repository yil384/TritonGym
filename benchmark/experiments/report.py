"""Validate saved public experiment evidence before producing descriptive tables.

Hashes detect changed artifacts; they are not signatures or a security sandbox.
No performance, private-test, or official benchmark score is produced here.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

from . import policy_config as policy_configs, profiling as profile_tools


class ReportError(ValueError):
    pass


LIMITS = ("max_model_calls", "max_evaluation_batches", "max_individual_case_checks")
COUNTERS = (
    "model_calls", "model_calls_failed", "evaluation_batches", "individual_case_checks",
    "case_results_returned", "evaluation_failures", "known_input_tokens",
    "known_output_tokens", "known_reasoning_tokens", "input_tokens_unknown_calls",
    "output_tokens_unknown_calls", "reasoning_tokens_unknown_calls",
)
STATUSES = {"completed", "model_error", "evaluator_error"}
MODES = {"offline_smoke", "model_experiment"}
HASH = re.compile(r"[0-9a-f]{64}")
METHODS = ("dynamic", "fixed", "resampling", "leader", "typed")
LEADER_LABEL = "Leader-SS (shared-session adaptation)"
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def _require(condition, message):
    if not condition:
        raise ReportError(message)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _equal(left, right):
    return _canonical(left) == _canonical(right)


def _digest(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _finite(value):
    if isinstance(value, float):
        _require(math.isfinite(value), "nonfinite JSON value")
    elif isinstance(value, dict):
        for child in value.values():
            _finite(child)
    elif isinstance(value, list):
        for child in value:
            _finite(child)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def _json(raw):
    try:
        result = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ReportError("invalid JSON evidence") from exc
    _finite(result)
    return result


def _inside_file(directory, relative):
    _require(isinstance(relative, str) and relative, "invalid artifact path")
    path = Path(relative)
    _require(not path.is_absolute(), "artifact path must be relative")
    path = (directory / path).resolve()
    _require(path.is_relative_to(directory), "artifact path escapes the run directory")
    _require(path.is_file(), "required artifact is missing")
    return path


def _number(value, name, *, integer=True):
    if integer:
        _require(type(value) is int and value >= 0, f"invalid {name}")
    else:
        _require(type(value) in {int, float} and math.isfinite(value) and value >= 0, f"invalid {name}")
    return value


def _hash(value, name):
    _require(isinstance(value, str) and HASH.fullmatch(value), f"invalid {name}")
    return value


def _job_binding(identity, job):
    _require(isinstance(job, dict), "job must be an object")
    _require(_equal(identity.get("metadata", {}).get("job"), job), "identity metadata differs from planned job")
    expected = {"run_id": job.get("run_id"), "task_id": job.get("task"),
                "pack_sha256": job.get("pack_sha256"),
                "reference_sha256": job.get("reference_sha256"),
                "task_definition_sha256": job.get("task_definition_sha256"),
                "limits": job.get("limits"), "public_case_ids": job.get("public_case_ids")}
    _require(all(value is not None and _equal(identity.get(key), value)
                 for key, value in expected.items()), "run identity differs from planned task or budget")
    _require(identity.get("backend", {}).get("model") == job.get("model"), "backend model differs from planned model")


def _method_binding(identity, records):
    """Bind a planned method to its frozen adapter evidence (Leader-SS only)."""
    job = identity["metadata"].get("job")
    if job is None:
        return
    method = job.get("method")
    _require(method in METHODS, "unknown planned method")
    adapter = identity["metadata"].get("leader_adapter")
    if method != "leader":
        _require(adapter is None, "non-Leader run carries Leader adapter metadata")
        return
    _require(isinstance(adapter, dict) and adapter.get("label") == LEADER_LABEL
             and isinstance(adapter.get("config"), dict) and adapter["config"].get("label") == LEADER_LABEL,
             "Leader run lacks its frozen adapter identity")
    _require(_hash(adapter.get("config_sha256"), "Leader adapter hash") == _digest(adapter["config"]),
             "Leader adapter configuration hash differs")
    starts = [row for row in records if row.get("event") == "action" and row.get("action") == "leader_adapter_started"]
    _require(len(records) > 1 and len(starts) == 1 and starts[0] is records[1]
             and isinstance(starts[0].get("details"), dict)
             and starts[0]["details"].get("config_sha256") == adapter["config_sha256"],
             "Leader trace lacks its frozen configuration record")


def _check_report(report, identity, candidate):
    _require(isinstance(report, dict), "invalid check report")
    statuses = {"correct", "wrong", "compile_error", "runtime_error", "timeout", "reference_error", "evaluator_error"}
    _require(report.get("status") in statuses and type(report.get("all_correct")) is bool, "invalid check status")
    _require((report["status"] == "correct") == report["all_correct"], "inconsistent check status")
    cases = report.get("cases")
    _require(isinstance(cases, list) and all(isinstance(case, dict) for case in cases), "invalid check cases")
    allowed = identity["public_case_ids"]
    ids = [case.get("case_id") for case in cases]
    _require(all(isinstance(name, str) for name in ids) and len(ids) == len(set(ids))
             and set(ids).issubset(allowed), "unknown or repeated public case result")
    _require(all(case.get("status") in {"correct", "wrong", "runtime_error", "reference_error"}
                 for case in cases), "invalid case status")
    for key, expected in (("task_id", identity["task_id"]), ("candidate_sha256", candidate),
                          ("case_count", len(allowed))):
        _require(_equal(report.get(key), expected), "check report identity differs")
    synthesized = report["status"] == "evaluator_error" and "protocol_version" not in report
    if synthesized:
        _require(not cases and isinstance(report.get("error_type"), str), "invalid evaluator-error report")
    for key in ("protocol_version", "task_definition_sha256", "reference_sha256"):
        if not synthesized or key in report:
            _require(report.get(key) == identity[key], "check report source identity differs")
    if not synthesized or "device" in report:
        _require(report.get("device") == identity["runtime"]["device"], "check device differs")
    if report["all_correct"]:
        _require(set(ids) == set(allowed) and all(case["status"] == "correct" for case in cases),
                 "passing check lacks complete public evidence")
    if report["status"] in {"compile_error", "timeout"}:
        _require(not cases, "unexpected case results for pre-case failure")
    failure = ("evaluator_error" if report["status"] in {"reference_error", "evaluator_error"}
               or any(case["status"] == "reference_error" for case in cases)
               else None if report["all_correct"] else "candidate_error")
    _require(report.get("failure_class") == failure, "incorrect failure classification")
    for key, expected in (("latency_ms", None), ("timing_status", "not_measured"),
                          ("triton_eligibility", "not_checked")):
        if key in report:
            _require(report[key] == expected, "correctness report claims unsupported scoring")
    return failure


def _validate_trace(directory, records, result):
    identity = result["identity"]
    _require(len(records) >= 2, "trace is incomplete")
    first, final = records[0], records[-1]
    _require(first.get("event") == "session_started" and final.get("event") == "session_finished", "trace is incomplete")
    _require(_equal(first.get("identity"), identity) and first.get("identity_sha256") == result["identity_sha256"],
             "trace session identity differs")
    _require(final.get("status") == result["status"] and _equal(final.get("usage"), result["usage"]),
             "trace final status or usage differs")
    usage = {key: 0 for key in COUNTERS}
    limits = identity["limits"]
    count = len(identity["public_case_ids"])
    active_model, active_check = None, None
    checks, source_paths, returned_models = {}, {}, set()
    profiler = profile_tools.TraceValidator(identity, lambda path: _inside_file(directory, path))
    terminal = None
    last_elapsed = 0

    def reserve(resource, amount):
        usage[resource] += amount
        _require(usage[resource] <= limits["max_" + resource], "trace exceeded a resource budget")

    def tokens(values):
        _require(isinstance(values, dict), "invalid model usage")
        for key, value in values.items():
            if key.endswith("_tokens") and value is not None:
                _number(value, "token count")
        for name in ("input", "output", "reasoning"):
            value = values.get(name + "_tokens")
            if value is None:
                usage[name + "_tokens_unknown_calls"] += 1
            else:
                usage["known_" + name + "_tokens"] += _number(value, "token count")

    for sequence, row in enumerate(records):
        _require(isinstance(row, dict) and type(row.get("sequence")) is int
                 and row["sequence"] == sequence, "trace sequence is not contiguous")
        elapsed = _number(row.get("elapsed_seconds"), "trace time", integer=False)
        _require(elapsed >= last_elapsed, "trace time moved backwards")
        last_elapsed = elapsed
        event = row.get("event")
        if sequence == 0 or sequence == len(records) - 1:
            continue
        if profiler.active is not None:
            _require(event == "profile_finished", "overlapping profile and other session events")
        if event == "model_started":
            _require(active_model is None and active_check is None and terminal is None, "overlapping or terminal model attempt")
            reserve("model_calls", 1)
            _require(type(row.get("attempt")) is int and row["attempt"] == usage["model_calls"], "invalid model attempt number")
            _require(all(isinstance(row.get(key), str) for key in ("system", "prompt", "purpose"))
                     and row["purpose"], "invalid model request evidence")
            active_model = row
        elif event == "model_finished":
            _require(active_model is not None and _equal(row.get("attempt"), active_model["attempt"])
                     and row.get("purpose") == active_model["purpose"], "model completion has no matching start")
            _require(isinstance(row.get("text"), str), "invalid model reply text")
            _require(all(row.get(key) is None or isinstance(row[key], str)
                         for key in ("model", "response_id", "stop_reason")), "invalid model reply metadata")
            tokens(row.get("usage"))
            if row.get("model") is not None:
                returned_models.add(row["model"])
            active_model = None
        elif event == "model_error":
            _require(type(row.get("backend_called")) is bool and isinstance(row.get("kind"), str), "invalid model error evidence")
            if row["backend_called"]:
                _require(active_model is not None and _equal(row.get("attempt"), active_model["attempt"]),
                         "model error has no matching start")
                tokens({})
                active_model = None
            else:
                _require(active_model is None and active_check is None and terminal is None
                         and row["kind"] == "invalid_request", "invalid uncalled model attempt")
                reserve("model_calls", 1)
                _require(_equal(row.get("attempt"), usage["model_calls"]), "invalid model attempt number")
            usage["model_calls_failed"] += 1
        elif event == "check_started":
            _require(active_check is None and active_model is None and terminal is None, "overlapping or terminal check attempt")
            reserve("evaluation_batches", 1)
            reserve("individual_case_checks", count)
            _require(_equal(row.get("attempt"), usage["evaluation_batches"]), "invalid check attempt number")
            _require(_equal(row.get("scheduled_case_ids"), identity["public_case_ids"]), "check scheduled different cases")
            candidate = _hash(row.get("candidate_sha256"), "candidate hash")
            source = _inside_file(directory, row.get("source_path"))
            _require(hashlib.sha256(source.read_bytes()).hexdigest() == candidate, "candidate source hash differs")
            active_check = row
            source_paths[candidate] = row["source_path"]
        elif event == "check_finished":
            _require(active_check is not None and _equal(row.get("attempt"), active_check["attempt"]),
                     "check completion has no matching start")
            report = row.get("report")
            candidate = active_check["candidate_sha256"]
            failure = _check_report(report, identity, candidate)
            usage["case_results_returned"] += len(report["cases"])
            usage["evaluation_failures"] += int(not report["all_correct"])
            if failure == "evaluator_error":
                terminal = "evaluator_error"
            checks[candidate] = report
            profiler.invalidate(candidate)
            active_check = None
        elif event == "check_error":
            _require(active_check is None and active_model is None and terminal is None
                     and row.get("checker_called") is False and row.get("kind") == "invalid_source", "invalid uncalled check attempt")
            reserve("evaluation_batches", 1)
            reserve("individual_case_checks", count)
            _require(_equal(row.get("attempt"), usage["evaluation_batches"]), "invalid check attempt number")
            usage["evaluation_failures"] += 1
        elif event == "budget_denied":
            resource = row.get("resource")
            if resource == "profile_calls":
                profiler.validate_denial(row)
                continue
            _require(resource in {"model_calls", "evaluation_batches", "individual_case_checks"}, "invalid denied resource")
            expected = count if resource == "individual_case_checks" else 1
            _require(_equal(row.get("required"), expected)
                     and usage[resource] + expected > limits["max_" + resource], "budget denial contradicts accounting")
        elif event == "action":
            _require(isinstance(row.get("action"), str) and row["action"] and isinstance(row.get("details"), dict),
                     "invalid action evidence")
        elif event in {"profile_started", "profile_finished", "profile_error"}:
            _require(active_model is None and active_check is None and terminal is None,
                     "overlapping or terminal profile attempt")
            failure = profiler.handle(row, checks)
            if failure:
                terminal = failure
        else:
            raise ReportError("unknown or repeated session event")
    _require(active_model is None and active_check is None, "unfinished attempt in completed trace")
    saved_usage = result["usage"]
    profiler.finish(saved_usage)
    for key, expected in usage.items():
        _require(type(saved_usage.get(key)) is int and saved_usage[key] == expected, "saved resource accounting differs from trace")
    _require(_equal(saved_usage.get("limits"), limits), "saved limits differ")
    remaining = {name: limits["max_" + name] - usage[name]
                 for name in ("model_calls", "evaluation_batches", "individual_case_checks")}
    _require(_equal(saved_usage.get("remaining"), remaining), "remaining budget differs")
    for name in ("input", "output", "reasoning"):
        total = None if usage[name + "_tokens_unknown_calls"] else usage["known_" + name + "_tokens"]
        _require(_equal(saved_usage.get(name + "_tokens"), total), "saved token total differs")
    _require(saved_usage.get("returned_models") == sorted(returned_models), "returned model versions differ")
    _require(saved_usage.get("terminal_status") == terminal, "terminal evaluator state differs")
    _require(terminal is None or result["status"] == terminal, "evaluator failure was relabeled")
    _require(result["status"] != "evaluator_error" or terminal == "evaluator_error", "evaluator-error status lacks a check error")
    wall = _number(saved_usage.get("wall_seconds"), "wall time", integer=False)
    _require(wall <= final["elapsed_seconds"], "wall time exceeds final trace time")
    if result["status"] == "model_error":
        _require(usage["model_calls_failed"] > 0, "model-error status lacks a model error")
    selected = result.get("selected_candidate")
    selected_hash = None
    if selected is not None:
        _require(isinstance(selected, dict), "invalid selected candidate")
        selected_hash = _hash(selected.get("candidate_sha256"), "selected hash")
        _require(selected_hash in checks and _equal(selected.get("check"), checks[selected_hash]),
                 "selected check differs from latest recorded check")
        profile = profiler.selected(selected_hash, selected.get("profile"))
        _require(type(selected.get("public_correct")) is bool
                 and selected["public_correct"] == profile_tools.selected_correct(checks[selected_hash], profile),
                 "selected correctness differs")
        _require(selected.get("source_path") == source_paths[selected_hash]
                 and selected.get("submission_path") == "submission.py", "selected artifact path differs")
        source = _inside_file(directory, selected["source_path"]).read_bytes()
        submission = _inside_file(directory, selected["submission_path"]).read_bytes()
        _require(source == submission and hashlib.sha256(submission).hexdigest() == selected_hash,
                 "frozen submission differs from selected source")
    else:
        _require(not (directory / "submission.py").exists(), "unselected submission artifact exists")
    _require(final.get("selected_candidate_sha256") == selected_hash, "final selection differs from trace")
    metadata = profile_tools.selected_metadata(selected.get("profile") if selected else None)
    _require(all(_equal(result.get(key), value) for key, value in metadata.items()),
             "result timing or eligibility differs from selected evidence")


def read_completed_run(directory, *, expected_identity=None, expected_job=None):
    """Return a completed result only after validating its complete evidence."""
    directory = Path(directory).resolve()
    result = _json(_inside_file(directory, "result.json").read_bytes())
    _require(isinstance(result, dict) and type(result.get("schema_version")) is int
             and result["schema_version"] == 1, "invalid result schema")
    identity = result.get("identity")
    _require(isinstance(identity, dict) and type(identity.get("schema_version")) is int
             and identity["schema_version"] == 1, "invalid identity schema")
    _require(isinstance(identity.get("run_id"), str) and identity["run_id"].strip()
             and identity["run_id"] == result.get("run_id"), "run ID differs")
    _require(isinstance(identity.get("task_id"), str) and isinstance(identity.get("protocol_version"), str), "invalid task identity")
    _require(isinstance(identity.get("metadata"), dict) and isinstance(identity.get("backend"), dict)
             and isinstance(identity.get("runtime"), dict), "invalid identity metadata")
    _require(identity["runtime"].get("device") in {"cpu", "cuda"}, "invalid runtime device")
    for key in ("task_definition_sha256", "reference_sha256", "pack_sha256", "checker_sha256",
                "session_sha256", "backend_source_sha256"):
        _hash(identity.get(key), key)
    _require(_hash(result.get("identity_sha256"), "identity hash") == _digest(identity), "identity hash differs")
    if expected_identity is not None:
        _require(_equal(identity, expected_identity), "run identity changed")
    if expected_job is not None:
        _job_binding(identity, expected_job)
    elif "job" in identity["metadata"]:
        _job_binding(identity, identity["metadata"]["job"])
    ids = identity.get("public_case_ids")
    _require(isinstance(ids, list) and ids and all(isinstance(name, str) and name for name in ids)
             and len(ids) == len(set(ids)), "invalid public case identity")
    limits = identity.get("limits")
    _require(isinstance(limits, dict) and set(limits) == set(LIMITS)
             and all(type(value) is int and value > 0 for value in limits.values()), "invalid run limits")
    _require(result.get("status") in STATUSES and isinstance(result.get("usage"), dict), "run is incomplete or status unsupported")
    for key, expected in (("scored_submission", False), ("private_evaluation", "not_run")):
        _require(_equal(result.get(key), expected), "result claims unsupported scoring")
    trace = _inside_file(directory, "trace.jsonl").read_bytes()
    _require(_hash(result.get("trace_sha256"), "trace hash") == hashlib.sha256(trace).hexdigest(), "trace hash differs")
    _require(trace.endswith(b"\n"), "trace has an unfinished line")
    records = [_json(line) for line in trace.splitlines()]
    _require(all(isinstance(row, dict) for row in records), "invalid trace record")
    try:
        _validate_trace(directory, records, result)
        _method_binding(identity, records)
    except ValueError as exc:
        raise ReportError(str(exc)) from exc
    return result


def comparison_signatures(identity):
    """Return common and per-requested-model settings for fair aggregation.

    Task-specific hashes/case counts are bound to each planned job separately.
    The model-call and evaluation-batch caps must still match across tasks.
    Only scripted offline fixtures may vary their task/method routing fields.
    Returned dictionaries are independent copies of the supplied identity.
    """
    _finite(identity)
    _require(isinstance(identity, dict), "comparison identity must be an object")
    metadata, limits = identity.get("metadata"), identity.get("limits")
    backend, runtime = identity.get("backend"), identity.get("runtime")
    _require(all(isinstance(value, dict) for value in (metadata, limits, backend, runtime)),
             "comparison identity lacks configuration")
    mode = metadata.get("execution_mode")
    _require(mode in MODES, "comparison identity lacks execution mode")
    source_hashes = metadata.get("source_sha256")
    _require(isinstance(source_hashes, dict) and source_hashes,
             "comparison identity lacks source hashes")
    for name, value in source_hashes.items():
        _require(isinstance(name, str) and name, "invalid source hash name")
        _hash(value, "comparison source hash")
    _hash(metadata.get("plan_sha256"), "comparison plan hash")
    for key in ("pack_sha256", "checker_sha256", "session_sha256", "backend_source_sha256"):
        _hash(identity.get(key), key)
    _require(isinstance(identity.get("protocol_version"), str) and identity["protocol_version"],
             "comparison identity lacks protocol version")
    _require(type(identity.get("timeout")) in {int, float} and identity["timeout"] > 0,
             "invalid comparison timeout")
    for key in ("max_model_calls", "max_evaluation_batches"):
        _require(type(limits.get(key)) is int and limits[key] > 0, "invalid comparison budget")
    _require(isinstance(backend.get("provider"), str) and backend["provider"].strip()
             and isinstance(backend.get("model"), str) and backend["model"].strip(),
             "comparison identity lacks requested backend")
    common = {key: identity[key] for key in (
        "protocol_version", "pack_sha256", "checker_sha256", "session_sha256", "runtime", "timeout")}
    common.update(source_sha256=source_hashes, plan_sha256=metadata["plan_sha256"],
                  execution_mode=mode,
                  limits={key: limits[key] for key in ("max_model_calls", "max_evaluation_batches")})
    if "policy_config_sha256" in metadata or "policy_config" in metadata:
        # Present only for non-default policy configurations.
        config, error = policy_configs.validate_policy_config(metadata.get("policy_config"))
        _require(error is None and config == metadata["policy_config"]
                 and not policy_configs.is_default(config)
                 and metadata.get("policy_config_sha256") == policy_configs.policy_sha256(config),
                 "invalid or mismatched policy configuration identity")
        common["policy_config_sha256"] = metadata["policy_config_sha256"]
    common["profiling"] = profile_tools.comparison_identity(identity.get("profiling"))
    common["profile_oracle_sha256"] = metadata.get("profile_oracle_sha256")
    if identity.get("profiling") is not None:
        oracles = common["profile_oracle_sha256"]
        _require(isinstance(oracles, dict) and oracles, "comparison lacks shared oracle identities")
        for name, value in oracles.items():
            _require(isinstance(name, str) and name, "invalid oracle task")
            _hash(value, "comparison oracle hash")
        _require(oracles.get(identity["task_id"]) == identity["profiling"]["oracle_sha256"],
                 "task oracle differs from comparison configuration")
    else:
        _require(common["profile_oracle_sha256"] is None, "oracle identity without profiling")
    configuration = json.loads(_canonical(backend))
    if mode == "offline_smoke" and configuration.get("provider") == "scripted":
        _hash(configuration.get("fixture_sha256"), "scripted fixture hash")
        configuration.pop("task", None)
        configuration.pop("method", None)
    redacted = identity.get("redact_env", [])
    _require(isinstance(redacted, list) and all(isinstance(name, str) for name in redacted)
             and redacted == sorted(set(redacted)), "invalid credential-redaction configuration")
    per_model = {"backend_source_sha256": identity["backend_source_sha256"],
                 "backend": configuration, "redact_env": redacted}
    return json.loads(_canonical(common)), json.loads(_canonical(per_model))


def _aggregate(rows):
    counts = {key: 0 for key in ("planned", "completed", "public_correct", "candidate_failed",
                                "evaluator_error", "model_error", "interrupted", "not_run")}
    counts["planned"] = len(rows)
    complete = [row for row in rows if row["status"] not in {"interrupted", "not_run"}]
    counts["completed"] = len(complete)
    for row in rows:
        counts[row["status"]] += 1
    usage = {"scope": "validated completed runs; interrupted-run usage is unknown"}
    for key in ("model_calls", "model_calls_failed", "evaluation_batches", "individual_case_checks",
                "case_results_returned", "evaluation_failures"):
        known = sum(row["usage"][key] for row in complete)
        usage["known_" + key] = known
        usage[key] = None if counts["interrupted"] else known
    for name in ("input", "output", "reasoning"):
        known = sum(row["usage"]["known_" + name + "_tokens"] for row in complete)
        unknown = sum(row["usage"][name + "_tokens_unknown_calls"] for row in complete)
        usage["known_" + name + "_tokens"] = known
        usage[name + "_tokens_unknown_calls"] = unknown
        usage[name + "_tokens"] = None if unknown or counts["interrupted"] else known
    usage["known_wall_seconds"] = sum(row["usage"]["wall_seconds"] for row in complete)
    usage["wall_seconds"] = None if counts["interrupted"] else usage["known_wall_seconds"]
    profiles = [row["usage"]["profiling"] for row in complete if "profiling" in row["usage"]]
    if profiles:
        _require(len(profiles) == len(complete), "mixed profile accounting")
        profile_usage = {"known_profile_calls": sum(item["profile_calls"] for item in profiles),
                         "known_profile_failures": sum(item["profile_failures"] for item in profiles)}
        for key in ("profile_calls", "profile_failures"):
            profile_usage[key] = None if counts["interrupted"] else profile_usage["known_" + key]
        profile_usage["reserved_work"] = {key: sum(item["reserved_work"][key] for item in profiles)
                                          for key in profiles[0]["reserved_work"]}
        profile_usage["known_work"] = {key: sum(item["known_work"][key] for item in profiles)
                                       for key in profiles[0]["known_work"]}
        profile_usage["unknown_work_calls"] = {key: sum(item["unknown_work_calls"][key] for item in profiles)
                                               for key in profiles[0]["unknown_work_calls"]}
        profile_usage["work"] = {key: None if counts["interrupted"] or profile_usage["unknown_work_calls"][key]
                                 else value for key, value in profile_usage["known_work"].items()}
        profile_usage["known_wall_seconds"] = sum(item["known_wall_seconds"] for item in profiles)
        profile_usage["unknown_wall_calls"] = sum(item["unknown_wall_calls"] for item in profiles)
        profile_usage["wall_seconds"] = (None if counts["interrupted"] or profile_usage["unknown_wall_calls"]
                                          else profile_usage["known_wall_seconds"])
        usage["profiling"] = profile_usage
    return {"counts": counts, "usage": usage}


def _atomic(path, text):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def write_summary(plan: dict, output_root):
    """Validate planned results, then atomically write summary.json/summary.md."""
    _finite(plan)
    _require(isinstance(plan, dict) and type(plan.get("schema_version")) is int
             and plan["schema_version"] == 1 and isinstance(plan.get("jobs"), list), "invalid experiment plan")
    root = Path(output_root).resolve()
    rows, seen, modes = [], set(), set()
    common_signature, backend_signatures = None, {}
    leader_configs, timing_protocols = set(), set()
    for job in plan["jobs"]:
        _require(isinstance(job, dict), "invalid planned job")
        run_id = job.get("run_id")
        _require(isinstance(run_id, str) and RUN_ID.fullmatch(run_id) and run_id not in seen, "invalid or repeated run ID")
        seen.add(run_id)
        _require(all(isinstance(job.get(key), str) and job[key] for key in ("task", "model", "method")), "invalid job labels")
        _require(job["method"] in METHODS, "unknown planned method")
        directory = root / run_id
        _require(directory.resolve().is_relative_to(root), "run directory escapes output root")
        row = {key: job[key] for key in ("run_id", "task", "model", "method")}
        if not directory.exists() and not directory.is_symlink():
            row.update(status="not_run", public_correct=None, usage=None)
        elif not directory.is_dir():
            raise ReportError("run path is not a directory")
        elif not (directory / "result.json").exists() and not (directory / "result.json").is_symlink():
            row.update(status="interrupted", public_correct=None, usage=None)
        else:
            result = read_completed_run(directory, expected_job=job)
            identity = result["identity"]
            _require(identity["protocol_version"] == plan.get("protocol_version")
                     and identity["pack_sha256"] == plan.get("pack_sha256"), "run differs from plan protocol or pack")
            specs = plan.get("public_input_specs", {}).get(job["task"])
            _require(isinstance(specs, list) and all(isinstance(case, dict) for case in specs)
                     and _digest(specs) == job.get("input_spec_sha256")
                     and [case.get("id") for case in specs] == job.get("public_case_ids"), "planned input specifications differ")
            mode = identity["metadata"].get("execution_mode")
            _require(mode in MODES, "missing or unsupported execution mode")
            if job["method"] == "leader":
                leader_configs.add(identity["metadata"]["leader_adapter"]["config_sha256"])
            modes.add(mode)
            if identity.get("profiling") is not None:
                timing_protocols.add(profile_tools.timing_protocol(identity["profiling"]))
                _require(len(timing_protocols) == 1,
                         "cannot aggregate runs with different timing protocols (diagnostic_v1 vs matched_replay_v1)")
            common, backend = comparison_signatures(identity)
            if common_signature is None:
                common_signature = common
            else:
                _require(_equal(common_signature, common),
                         "cannot aggregate runs with different benchmark, runtime, source, or budget configuration")
            if job["model"] in backend_signatures:
                _require(_equal(backend_signatures[job["model"]], backend),
                         "cannot aggregate different backend configurations for one requested model")
            else:
                backend_signatures[job["model"]] = backend
            selected = result["selected_candidate"]
            status = (result["status"] if result["status"] in {"evaluator_error", "model_error"}
                      else "public_correct" if selected and selected["public_correct"] else "candidate_failed")
            row.update(status=status, completion_status=result["status"], execution_mode=mode,
                       public_correct=None if status in {"evaluator_error", "model_error"}
                                      or selected is None else selected["public_correct"],
                       candidate_sha256=selected["candidate_sha256"] if selected else None,
                       returned_models=result["usage"]["returned_models"], usage=result["usage"])
            if identity.get("profiling") is not None:
                profile = selected.get("profile") if selected else None
                row["public_profile"] = (None if profile is None else
                    {key: profile[key] for key in ("status", "qualified", "candidate_correctness",
                                                   "timing_status", "triton_eligibility",
                                                   profile_tools.metric_name(identity["profiling"]))})
        rows.append(row)
    _require(len(modes) <= 1, "cannot aggregate offline smoke and model experiments together")
    _require(len(leader_configs) <= 1, "cannot aggregate different Leader-SS configurations")
    mode = next(iter(modes), "no_completed_runs")
    profiling = common_signature is not None and common_signature.get("profiling") is not None
    groups = []
    for model, method in sorted({(row["model"], row["method"]) for row in rows}):
        matching = [row for row in rows if (row["model"], row["method"]) == (model, method)]
        groups.append({"model": model, "method": method,
                       "returned_models": sorted({name for row in matching for name in row.get("returned_models", [])}),
                       **_aggregate(matching)})
    description = ("OFFLINE SMOKE: scripted responses exercise the pipeline. These are not model-performance results."
                   if mode == "offline_smoke" else
                   "Public correctness with optional bounded profiling diagnostics. No official benchmark or private-test score."
                   if profiling else
                   "Public correctness observations only; no verified Triton eligibility, performance, or private-test score.")
    summary = {"schema_version": 1, "plan_id": plan.get("plan_id"), "execution_mode": mode,
               "comparison_signature": common_signature, "backend_signatures": backend_signatures,
               "description": description, "scored_submission": False,
               "timing_status": "public_diagnostics_only" if profiling else "not_measured",
               "triton_eligibility": "runtime_policy_evidence_only" if profiling else "not_checked",
               "private_evaluation": "not_run",
               **_aggregate(rows), "groups": groups, "runs": rows}
    if profiling and timing_protocols != {profile_tools.DIAGNOSTIC_TIMING_PROTOCOL}:
        # Only non-default protocols add fields; diagnostic summaries are unchanged.
        summary.update(timing_protocol=next(iter(timing_protocols)),
                       metric_name=profile_tools.metric_name(common_signature["profiling"]),
                       timing_status="public_matched_replay_not_gpu_qualified")
    if leader_configs:
        summary["leader_adapter"] = {"label": LEADER_LABEL, "config_sha256": next(iter(leader_configs))}
    markdown = ["# Public experiment summary", "", f"**{description}**", "",
                f"Plan: `{_cell(plan.get('plan_id'))}`. Mode: `{mode}`.", "",
                "Evaluator failures are unadjudicated; they are not counted as incorrect candidates.",
                "Missing token usage and interrupted-run costs remain unknown. Known totals cover validated completed runs.", ""]
    if leader_configs:
        markdown += [f"Method `leader` is {LEADER_LABEL}, config `{next(iter(leader_configs))[:16]}`; "
                     "it is not a faithful reproduction of the historical Leader agent.", ""]
    markdown += [
                "| Model | Method | Planned | Completed | Public correct | Candidate failed | Evaluator error | Model error | Interrupted | Not run |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for group in groups:
        counts = group["counts"]
        markdown.append("| " + " | ".join([_cell(group["model"]), _cell(group["method"])]
                         + [str(counts[key]) for key in ("planned", "completed", "public_correct", "candidate_failed",
                             "evaluator_error", "model_error", "interrupted", "not_run")]) + " |")
    markdown += ["", "## Resource accounting", "",
                 "Each evaluation batch reserves all public cases. Returned case results can be fewer after a crash or timeout.", "",
                 "| Model | Method | Model attempts | Evaluation batches | Scheduled cases | Returned cases | Input tokens | Output tokens |",
                 "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for group in groups:
        usage = group["usage"]
        cells = [usage[key] for key in ("model_calls", "evaluation_batches", "individual_case_checks",
                                        "case_results_returned", "input_tokens", "output_tokens")]
        markdown.append("| " + " | ".join([_cell(group["model"]), _cell(group["method"])]
                         + ["unknown" if value is None else str(value) for value in cells]) + " |")
    markdown += ["", "`candidate_failed` means no publicly correct submission was selected; a run may end without a candidate.", ""]
    if profiling:
        markdown += ["## Public profiling costs", "",
                     "Profiling has a separate cap. Its repeated checks, warmups, and timed invocations are additional work,",
                     "not included in the correctness-batch column. Reserved work is a bound; unknown actual work remains unknown.",
                     "Sampled CUDA-event intervals include the global completion barrier and are not total device-active time.", "",
                     "| Model | Method | Profile attempts | Unqualified attempts | Sampled interval ms | Profile wall seconds |",
                     "| --- | --- | ---: | ---: | ---: | ---: |"]
        for group in groups:
            costs = group["usage"].get("profiling", {})
            values = [costs.get("profile_calls"), costs.get("profile_failures"),
                      costs.get("work", {}).get("sampled_gpu_ms"), costs.get("wall_seconds")]
            markdown.append("| " + " | ".join([_cell(group["model"]), _cell(group["method"])]
                            + ["unknown" if value is None else str(value) for value in values]) + " |")
        markdown += ["", "Per-run qualification and speedup versus the pinned oracle are retained in `summary.json`.",
                     "These diagnostics require real GPU admission and representative performance shapes before research claims.", ""]
    root.mkdir(parents=True, exist_ok=True)
    _atomic(root / "summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")
    _atomic(root / "summary.md", "\n".join(markdown))
    return summary
