"""Matched replay timing, ``matched_replay_v1``: a publication-candidate protocol.

NOT YET GPU-QUALIFIED. This module sits beside, and never replaces, the
diagnostic scorer in ``scoring.py`` (``diagnostic_v1``). Its reports carry their
own protocol name/version and metric name, ``speedup_vs_oracle_matched``; they
must never be mixed with ``speedup_vs_oracle`` or labeled ``Perf@1``.

One attempt runs in one fresh spawned worker, with the candidate and oracle
loaded once:

1. **Guarded qualification (all cases first).** For every public case the
   existing diagnostic checks run unchanged and untimed: fresh-input
   correctness of candidate and oracle, the full CUDA-profiler eligibility
   probe of the candidate, and ``warmup_iterations`` guarded candidate
   invocations (plus oracle warmups), each output checked. Any failure stops
   the attempt and no case is timed.
2. **Matched replay timing (per case).** Candidate and oracle go through the
   same ``_timed_batch`` path: inputs prepared and synchronized before the
   start event, start event completed before the first invocation, ``K``
   back-to-back invocations with no runtime guard on either side, a full device
   barrier before the end event, latency ``interval / K``. ``K`` is calibrated
   once per case from the oracle's median single-call interval and used for
   both sides. Pairs alternate order. Every timed output, all declared mutated
   state, and all read-only inputs are checked after the end event.
3. **Sentinels.** Before predeclared samples, an untimed *guarded* candidate
   invocation must pass the runtime policy and correctness; a failure
   invalidates the whole attempt. A final guarded candidate and oracle
   correctness call follows the samples.

Limitation (by design, documented): timed replays are unguarded. A candidate
that detects the guard (or timing) could behave differently in unguarded
replays; sentinels and per-invocation output checks reduce, but do not remove,
that possibility. This is not a sandbox.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import statistics
import tempfile
import time

import torch

from benchmark.taskpacks import core, eligibility, scoring


TIMING_PROTOCOL = "matched_replay_v1"
MATCHED_PROTOCOL_VERSION = "tritongym.matched-replay.v1"
METRIC_NAME = "speedup_vs_oracle_matched"
GPU_QUALIFICATION_STATUS = "not_gpu_qualified"
DEFAULT_SETTINGS = {
    "warmup_iterations": 5, "measured_iterations": 20, "max_relative_iqr": 0.25,
    "target_interval_ms": 1.0, "max_batch_invocations": 256, "calibration_iterations": 5,
    "replay_warmup_batches": 2, "sentinel_interval": 5, "replay_memory_factor": 8,
}
INTEGER_RANGES = {"warmup_iterations": (1, 100), "measured_iterations": (5, 200),
                  "max_batch_invocations": (1, 1024), "calibration_iterations": (3, 50),
                  "replay_warmup_batches": (1, 20), "sentinel_interval": (1, 200),
                  "replay_memory_factor": (1, 64)}
COUNT_FIELDS = (
    "reference_calls", "correctness_candidate_calls", "correctness_oracle_calls",
    "eligibility_candidate_calls", "warmup_candidate_calls", "warmup_oracle_calls",
    "calibration_oracle_calls", "replay_warmup_candidate_calls", "replay_warmup_oracle_calls",
    "replay_candidate_calls", "replay_oracle_calls", "sentinel_candidate_calls",
    "candidate_output_checks", "oracle_output_checks",
)
GPU_MS_FIELDS = ("sampled_gpu_ms", "calibration_gpu_ms")
PROTOCOL_FLAGS = {
    "timing_protocol": TIMING_PROTOCOL,
    "metric_name": METRIC_NAME,
    "gpu_qualification_status": GPU_QUALIFICATION_STATUS,
    "qualification_protocol": scoring.SCORING_PROTOCOL_VERSION,
    "qualification_phase": "guarded_correctness_eligibility_warmups_all_cases_before_any_timing",
    "latency_metric": "amortized_batch_invocation_latency",
    "batch_size_calibration": "ceil(target_interval_ms / oracle_single_call_median_ms), capped, once per case",
    "batch_size_shared_by_candidate_and_oracle": True,
    "instrumentation_matched": True,
    "candidate_runtime_guard_in_timing": False,
    "oracle_runtime_guard_in_timing": False,
    "host_completion_gap_in_timing": True,
    "start_event_synchronized_before_invocation": True,
    "device_barrier_before_end_event": True,
    "sample_order": "alternating_candidate_oracle_pairs",
    "oracle_kind": "supplied_callable",
    "input_reset_in_timing": False,
    "replay_input_policy": ("fresh_copy_per_invocation_for_declared_mutations; "
                            "one_fresh_shared_copy_per_batch_for_read_only_tasks"),
    "initial_compilation_in_timing": False,
    "later_recompilation_policy": "included_if_triggered_by_timed_invocation",
    "timed_output_validation": "every_invocation_after_end_event",
    "sentinel_policy": "untimed_guarded_candidate_invocation_before_each_predeclared_sample",
    "sentinel_limitation": ("A candidate that detects the runtime guard can behave differently in unguarded "
                            "timed replays; sentinels and output checks do not prevent that."),
}


def normalize_settings(settings=None):
    """``(settings, None)`` with every knob set, or ``(None, error)``; unknown knobs rejected."""
    settings = {} if settings is None else settings
    if not isinstance(settings, dict) or set(settings) - set(DEFAULT_SETTINGS):
        return None, "unknown matched timing settings"
    result = {**DEFAULT_SETTINGS, **settings}
    for name, (lower, upper) in INTEGER_RANGES.items():
        if type(result[name]) is not int or not lower <= result[name] <= upper:
            return None, f"{name} must be an integer in [{lower}, {upper}]"
    value = result["max_relative_iqr"]
    if type(value) not in {int, float} or not math.isfinite(value) or not 0 <= value <= 1:
        return None, "max_relative_iqr must be finite and in [0, 1]"
    value = result["target_interval_ms"]
    if type(value) not in {int, float} or not math.isfinite(value) or not 0.01 <= value <= 100:
        return None, "target_interval_ms must be finite and in [0.01, 100]"
    result["max_relative_iqr"] = float(result["max_relative_iqr"])
    result["target_interval_ms"] = float(result["target_interval_ms"])
    return result, None


def sentinel_positions(measured_iterations, sentinel_interval):
    """Sample indices preceded by a guarded sentinel; fixed before any sample is taken."""
    return list(range(0, measured_iterations, sentinel_interval))


def work_reservation(case_count, settings=None):
    """``(maximum counts, None)`` or ``(None, error)``, reserved before an attempt.

    Replay counts assume the cap ``max_batch_invocations`` for every case; the
    calibrated ``K`` is usually smaller, so actual counts are at most these.
    """
    if type(case_count) is not int or case_count < 1:
        return None, "case_count must be a positive integer"
    settings, error = normalize_settings(settings)
    if error:
        return None, error
    n, warmup, measured = case_count, settings["warmup_iterations"], settings["measured_iterations"]
    calibration, replay_warmup = settings["calibration_iterations"], settings["replay_warmup_batches"]
    cap = settings["max_batch_invocations"]
    sentinels = len(sentinel_positions(measured, settings["sentinel_interval"]))
    replay_checks = n * (replay_warmup + measured) * cap
    return {"reference_calls": 4 * n,
            "correctness_candidate_calls": 2 * n, "correctness_oracle_calls": 2 * n,
            "eligibility_candidate_calls": n,
            "warmup_candidate_calls": warmup * n, "warmup_oracle_calls": warmup * n,
            "calibration_oracle_calls": calibration * n,
            "replay_warmup_candidate_calls": replay_warmup * cap * n,
            "replay_warmup_oracle_calls": replay_warmup * cap * n,
            "replay_candidate_calls": measured * cap * n, "replay_oracle_calls": measured * cap * n,
            "sentinel_candidate_calls": sentinels * n,
            "candidate_output_checks": (3 + warmup + sentinels) * n + replay_checks,
            "oracle_output_checks": (2 + warmup + calibration) * n + replay_checks}, None


def expected_case_work(settings, batch_invocations):
    """Exact counts one fully completed case charges, given its calibrated ``K``."""
    warmup, measured = settings["warmup_iterations"], settings["measured_iterations"]
    calibration, replay_warmup = settings["calibration_iterations"], settings["replay_warmup_batches"]
    sentinels = len(sentinel_positions(measured, settings["sentinel_interval"]))
    replay = (replay_warmup + measured) * batch_invocations
    return {"reference_calls": 4, "correctness_candidate_calls": 2, "correctness_oracle_calls": 2,
            "eligibility_candidate_calls": 1, "warmup_candidate_calls": warmup, "warmup_oracle_calls": warmup,
            "calibration_oracle_calls": calibration,
            "replay_warmup_candidate_calls": replay_warmup * batch_invocations,
            "replay_warmup_oracle_calls": replay_warmup * batch_invocations,
            "replay_candidate_calls": measured * batch_invocations,
            "replay_oracle_calls": measured * batch_invocations,
            "sentinel_candidate_calls": sentinels,
            "candidate_output_checks": 3 + warmup + sentinels + replay,
            "oracle_output_checks": 2 + warmup + calibration + replay}


def batch_elements(batch_invocations, input_elements, output_elements, mutating):
    """Elements live during one timed batch: input copies plus every retained output."""
    copies = batch_invocations if mutating else 1
    return copies * input_elements + batch_invocations * output_elements


def calibrate_batch(single_call_samples_ms, *, target_interval_ms, max_batch_invocations,
                    input_elements, output_elements, mutating, max_batch_elements):
    """Choose ``K`` once per case; ``(calibration, None)`` or ``(None, error)``.

    ``K = ceil(target / median oracle single-call interval)``, capped by
    ``max_batch_invocations`` and then reduced until the batch's live input
    copies and retained outputs fit ``max_batch_elements``. ``K = 1`` is always
    allowed (the case itself already fit the input limit). The single-call
    interval includes fixed host overhead, so ``K`` is conservative: the
    achieved interval may fall below the target. Both are recorded.
    """
    samples = list(single_call_samples_ms)
    if len(samples) < 1 or any(type(v) not in {int, float} or not math.isfinite(v) or v <= 0 for v in samples):
        return None, "calibration needs finite positive single-call samples"
    for name, value in (("max_batch_invocations", max_batch_invocations), ("input_elements", input_elements),
                        ("output_elements", output_elements), ("max_batch_elements", max_batch_elements)):
        if type(value) is not int or value < 0 or (name in {"max_batch_invocations", "max_batch_elements"}
                                                   and value < 1):
            return None, f"{name} must be a nonnegative integer (positive for limits)"
    if type(target_interval_ms) not in {int, float} or not math.isfinite(target_interval_ms) or target_interval_ms <= 0:
        return None, "target_interval_ms must be finite and positive"
    single = statistics.median(samples)
    k_target = max(1, min(max_batch_invocations, math.ceil(target_interval_ms / single)))
    k_memory = 1
    while (k_memory < k_target
           and batch_elements(k_memory + 1, input_elements, output_elements, mutating) <= max_batch_elements):
        k_memory += 1
    batch = min(k_target, k_memory)
    return {"oracle_single_call_samples_ms": samples, "oracle_single_call_median_ms": single,
            "target_interval_ms": float(target_interval_ms), "max_batch_invocations": max_batch_invocations,
            "k_target": k_target, "k_memory_limit": k_memory, "batch_invocations": batch,
            "k_reduced_for_memory": batch < k_target, "mutating_inputs": bool(mutating),
            "input_elements": input_elements, "output_elements": output_elements,
            "batch_elements": batch_elements(batch, input_elements, output_elements, mutating),
            "max_batch_elements": max_batch_elements}, None


def summarize_batches(interval_samples_ms, batch_invocations, max_relative_iqr):
    """Per-invocation latency summary of raw batch intervals; ``(summary, None)`` or ``(None, error)``.

    The diagnostic summary rule (median, interpolated quartiles, relative IQR
    against the same ``max_relative_iqr``) is reused unchanged.
    """
    if type(batch_invocations) is not int or batch_invocations < 1:
        return None, "batch_invocations must be a positive integer"
    intervals = list(interval_samples_ms)
    try:
        summary = scoring.summarize_samples([value / batch_invocations if type(value) in {int, float} else value
                                             for value in intervals], max_relative_iqr)
    except (ValueError, TypeError) as exc:
        return None, str(exc)
    return {"batch_invocations": batch_invocations, "interval_samples_ms": intervals, **summary}, None


def _empty_work(*, unknown=False):
    return {key: None if unknown else 0 for key in COUNT_FIELDS} | {
        key: None if unknown else 0.0 for key in GPU_MS_FIELDS}


def source_fingerprints():
    return {**scoring.source_fingerprints(),
            "matched_scorer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def _base_result(status, *, work=None, cases=None, candidate_correctness=None):
    return {"status": status, "qualified": False, "scored_submission": False,
            "candidate_correctness": candidate_correctness, METRIC_NAME: None,
            "timing_status": "not_measured", "triton_eligibility": "not_checked",
            "qualification_status": "not_run", "sentinel_status": "not_run",
            "cases": [] if cases is None else cases,
            "work": _empty_work() if work is None else work}


def _elements(value):
    return sum(tensor.numel() for _, tensor in core._leaves(value))


def _timed_batch(fn, args, kwargs, expected, task, *, role, phase, work, batch, mutating,
                 execution_state, events=None, gpu_field=None):
    """``batch`` back-to-back invocations; identical code path for candidate and oracle.

    Input copies are made and synchronized before the start event. No runtime
    guard, profiler, or comparison runs inside the interval; the only per-call
    instrumentation is the shared counter, for both roles alike.
    """
    scoring._assert_execution_state(execution_state, role, phase)
    if mutating:
        inputs = [core.clone_args(args) for _ in range(batch)]
    else:
        shared = core.clone_args(args)
        inputs = [shared] * batch
    call_kwargs = [copy.deepcopy(kwargs) for _ in range(batch)]
    outputs = [None] * batch
    counter = f"{phase}_{role}_calls"
    invocation_error = []
    torch.cuda.synchronize()
    try:
        with torch.no_grad():
            if events is not None:
                events[0].record()
                events[0].synchronize()
            for index in range(batch):
                work[counter] += 1
                try:
                    outputs[index] = fn(*inputs[index], **call_kwargs[index])
                except Exception as exc:
                    invocation_error.append(type(exc).__name__)
                    raise
            if events is not None:
                torch.cuda.synchronize()
                events[1].record()
        torch.cuda.synchronize()
    except Exception as exc:
        if invocation_error:
            raise scoring._InvocationFailure(role, phase, error_type=invocation_error[-1]) from exc
        raise
    elapsed = None
    if events is not None:
        elapsed = float(events[0].elapsed_time(events[1]))
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("CUDA event duration must be finite and positive")
        work[gpu_field] += elapsed
    scoring._assert_execution_state(execution_state, role, phase)
    for index in range(batch):
        work[f"{role}_output_checks"] += 1
        errors = scoring._mismatches(outputs[index], inputs[index], args, expected, task)
        if errors:
            raise scoring._InvocationFailure(role, phase, mismatches=errors)
    return elapsed


def _qualify_case(task, prepared, functions, settings, work, row, execution_state):
    """The diagnostic scorer's guarded checks, untimed. Raises the scorer's failure types."""
    candidate = functions["candidate"]
    args, kwargs, expected = prepared
    for role, fn in functions.items():
        scoring._checked_call(fn, args, kwargs, expected, task, role=role, phase="correctness", work=work,
                              execution_state=execution_state)
    fresh = core.clone_args(args)
    invocation_error = []

    def observed_candidate(*call_args, **call_kwargs):
        work["eligibility_candidate_calls"] += 1
        try:
            with torch.no_grad():
                return candidate(*call_args, **call_kwargs)
        except Exception as exc:
            invocation_error.append(type(exc).__name__)
            raise

    try:
        actual, evidence = eligibility.observe_call(observed_candidate, fresh, copy.deepcopy(kwargs), device="cuda")
    except Exception as exc:
        if invocation_error:
            raise scoring._InvocationFailure("candidate", "eligibility", error_type=invocation_error[-1]) from exc
        raise
    row["eligibility"] = evidence
    if evidence.get("eligible") is not True:
        raise scoring._EligibilityFailure("eligibility", evidence)
    scoring._assert_execution_state(execution_state, "candidate", "eligibility")
    torch.cuda.synchronize()
    work["candidate_output_checks"] += 1
    errors = scoring._mismatches(actual, fresh, args, expected, task)
    if errors:
        raise scoring._InvocationFailure("candidate", "eligibility", mismatches=errors)
    for _ in range(settings["warmup_iterations"]):
        for role, fn in functions.items():
            scoring._checked_call(fn, args, kwargs, expected, task, role=role, phase="warmup", work=work,
                                  guarded=role == "candidate", evidence_rows=row["guarded_invocations"],
                                  execution_state=execution_state)


def _time_case(task, prepared, functions, settings, max_input_elements, work, row, execution_state, events):
    args, kwargs, expected = prepared
    mutating = bool(task.get("observe_args"))
    common = {"work": work, "mutating": mutating, "execution_state": execution_state}
    single = [_timed_batch(functions["oracle"], args, kwargs, expected, task, role="oracle", phase="calibration",
                           batch=1, events=events, gpu_field="calibration_gpu_ms", **common)
              for _ in range(settings["calibration_iterations"])]
    calibration, error = calibrate_batch(
        single, target_interval_ms=settings["target_interval_ms"],
        max_batch_invocations=settings["max_batch_invocations"],
        input_elements=sum(tensor.numel() for tensor in args), output_elements=_elements(expected["return"]),
        mutating=mutating, max_batch_elements=settings["replay_memory_factor"] * max_input_elements)
    if error:
        raise ValueError(error)
    row["calibration"] = calibration
    batch = calibration["batch_invocations"]
    for _ in range(settings["replay_warmup_batches"]):
        for role in ("candidate", "oracle"):
            _timed_batch(functions[role], args, kwargs, expected, task, role=role, phase="replay_warmup",
                         batch=batch, **common)
    positions = set(sentinel_positions(settings["measured_iterations"], settings["sentinel_interval"]))
    intervals = {"candidate": [], "oracle": []}
    orders = []
    for sample in range(settings["measured_iterations"]):
        if sample in positions:
            sentinel = {"before_sample": sample, "status": "failed"}
            row["sentinels"].append(sentinel)
            scoring._checked_call(functions["candidate"], args, kwargs, expected, task, role="candidate",
                                  phase="sentinel", work=work, guarded=True,
                                  evidence_rows=row["guarded_invocations"], execution_state=execution_state)
            sentinel["status"] = "passed"
        order = ("candidate", "oracle") if sample % 2 == 0 else ("oracle", "candidate")
        orders.append(list(order))
        for role in order:
            intervals[role].append(_timed_batch(functions[role], args, kwargs, expected, task, role=role,
                                                phase="replay", batch=batch, events=events,
                                                gpu_field="sampled_gpu_ms", **common))
    for role, fn in functions.items():
        scoring._checked_call(fn, args, kwargs, expected, task, role=role, phase="correctness", work=work,
                              guarded=role == "candidate", evidence_rows=row["guarded_invocations"],
                              execution_state=execution_state)
    row["sample_orders"] = orders
    return intervals, batch


def _prepare_case(task, case, counted_reference, max_input_elements, row):
    """Inputs and expected observables, or ``None`` after recording a reference failure."""
    try:
        prepared = core._reference_case(task, case, counted_reference, "cuda", max_input_elements)
        torch.cuda.synchronize()
    except Exception as exc:
        row.update(status="reference_error", error_type=type(exc).__name__)
        return None
    return prepared


def _failure_status(exc, row, result):
    """Map the scorer's failure exceptions to the diagnostic status vocabulary."""
    if isinstance(exc, scoring._InvocationFailure):
        status = "oracle_error" if exc.role == "oracle" else (
            "candidate_incorrect" if exc.mismatches is not None else "candidate_error")
        row.update(status=status, failed_phase=exc.phase)
        if exc.mismatches is not None:
            row["mismatches"] = exc.mismatches
        if exc.error_type is not None:
            row["error_type"] = exc.error_type
        return result | {"status": status, "candidate_correctness": False if exc.role == "candidate" else None}
    if isinstance(exc, scoring._EligibilityFailure):
        observed = exc.evidence.get("status", "inconclusive")
        status = "ineligible" if observed == "ineligible" else "eligibility_error"
        row.update(status=status, failed_phase=exc.phase)
        return result | {"status": status, "triton_eligibility": observed}
    if isinstance(exc, scoring._ExecutionStateChanged):
        status = "ineligible" if exc.role == "candidate" else "oracle_error"
        row.update(status=status, failed_phase=exc.phase, error_type="ExecutionPolicyChanged")
        return result | {"status": status,
                         "triton_eligibility": "ineligible" if exc.role == "candidate" else "not_checked"}
    return None


def _profile_inline(task, code, oracle_code, settings, max_input_elements):
    work, rows = _empty_work(), []
    result = _base_result("worker_error", work=work, cases=rows)
    execution_state = scoring._execution_state()
    try:
        reference = core.load_reference(task)
        scoring._assert_execution_state(execution_state, "reference", "import")
    except Exception as exc:
        return result | {"status": "reference_error", "error_type": type(exc).__name__}
    with tempfile.TemporaryDirectory(prefix="tritongym-matched-") as directory:
        directory = Path(directory)
        try:
            candidate = scoring._load_callable(code, directory / "candidate.py", task["entry_point"],
                                               "_matched_candidate")
            scoring._assert_execution_state(execution_state, "candidate", "import")
        except scoring._ExecutionStateChanged:
            return result | {"status": "ineligible", "triton_eligibility": "ineligible",
                             "error_type": "ExecutionPolicyChanged", "failed_phase": "candidate_import"}
        except Exception as exc:
            return result | {"status": "candidate_error", "candidate_correctness": False,
                             "error_type": type(exc).__name__}
        try:
            oracle = scoring._load_callable(oracle_code, directory / "oracle.py", task["entry_point"],
                                            "_matched_oracle")
            scoring._assert_execution_state(execution_state, "oracle", "import")
        except Exception as exc:
            return result | {"status": "oracle_error", "error_type": type(exc).__name__}
        functions = {"candidate": candidate, "oracle": oracle}

        def counted_reference(*args, **kwargs):
            scoring._assert_execution_state(execution_state, "reference", "reference")
            work["reference_calls"] += 1
            output = reference(*args, **kwargs)
            scoring._assert_execution_state(execution_state, "reference", "reference")
            return output

        # Phase 1: every case passes the guarded diagnostic checks before any timing.
        for case in task["cases"]:
            row = {"case_id": case["id"], "status": "not_profiled", "candidate_correctness": None,
                   METRIC_NAME: None, "candidate_timing": None, "oracle_timing": None,
                   "qualification": "not_run", "calibration": None, "sentinels": [],
                   "guarded_invocations": []}
            rows.append(row)
            prepared = _prepare_case(task, case, counted_reference, max_input_elements, row)
            if prepared is None:
                return result | {"status": "reference_error", "qualification_status": "failed"}
            try:
                _qualify_case(task, prepared, functions, settings, work, row, execution_state)
                row["qualification"] = "passed"
            except Exception as exc:
                failed = _failure_status(exc, row, result)
                if failed is not None:
                    row["qualification"] = "failed"
                    return failed | {"qualification_status": "failed"}
                row.update(status="timing_error", error_type=type(exc).__name__)
                return result | {"status": "timing_error", "qualification_status": "failed"}
        result["qualification_status"] = "passed"
        # Phase 2: matched replay timing with interleaved guarded sentinels.
        events = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for case, row in zip(task["cases"], rows):
            prepared = _prepare_case(task, case, counted_reference, max_input_elements, row)
            if prepared is None:
                return result | {"status": "reference_error"}
            try:
                intervals, batch = _time_case(task, prepared, functions, settings, max_input_elements, work, row,
                                              execution_state, events)
            except Exception as exc:
                failed = _failure_status(exc, row, result)
                if failed is not None:
                    if row.get("failed_phase") == "sentinel":
                        failed["sentinel_status"] = "failed"
                    return failed
                row.update(status="timing_error", error_type=type(exc).__name__)
                return result | {"status": "timing_error"}
            row["candidate_correctness"] = True
            for role in ("candidate", "oracle"):
                summary, error = summarize_batches(intervals[role], batch, settings["max_relative_iqr"])
                if error:
                    row.update(status="timing_error", error_type="InvalidSamples")
                    return result | {"status": "timing_error"}
                row[role + "_timing"] = summary
            stable = row["candidate_timing"]["stable"] and row["oracle_timing"]["stable"]
            row["status"] = "profiled" if stable else "timing_unstable"
            if stable:
                row[METRIC_NAME] = row["oracle_timing"]["median_ms"] / row["candidate_timing"]["median_ms"]
    stable = all(row["status"] == "profiled" for row in rows)
    result.update(status="profiled" if stable else "timing_unstable", qualified=stable,
                  candidate_correctness=True, timing_status="measured" if stable else "unstable",
                  sentinel_status="clean", triton_eligibility="eligible_under_runtime_policy_v1")
    if stable:
        result[METRIC_NAME] = math.exp(statistics.mean(math.log(row[METRIC_NAME]) for row in rows))
    return result


def _worker(connection, task, code, oracle_code, settings, max_input_elements, redact_env):
    try:
        core._redact_worker_environment(redact_env)
        torch.set_num_threads(1)
        torch.cuda.set_device(0)
        if torch.get_default_dtype() != torch.float32:
            torch.set_default_dtype(torch.float32)
        if str(torch.get_default_device()) != "cpu":
            torch.set_default_device("cpu")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        props = torch.cuda.get_device_properties(0)
        result = _profile_inline(task, code, oracle_code, settings, max_input_elements)
        result["gpu"] = {"name": props.name, "compute_capability": [props.major, props.minor],
                         "memory_bytes": props.total_memory}
        result["precision"] = scoring._precision()
        result["execution_defaults"] = scoring._execution_defaults()
        connection.send(result)
    except BaseException as exc:
        connection.send(_base_result("worker_error", work=_empty_work(unknown=True)) | {
            "error_type": type(exc).__name__})
    finally:
        connection.close()


def report_metadata(task, code, oracle_code, *, protocol_version, settings, timeout, max_input_elements,
                    redact_env):
    """Identity and protocol fields every matched report carries."""
    reservation, error = work_reservation(len(task["cases"]), settings)
    if error:
        raise core.PackError(error)
    return {"schema_version": 1, "scoring_protocol_version": MATCHED_PROTOCOL_VERSION, **PROTOCOL_FLAGS,
            "task_id": task["id"], "protocol_version": protocol_version,
            "candidate_sha256": core.code_sha256(code), "oracle_sha256": core.code_sha256(oracle_code),
            "case_count": len(task["cases"]), "device": "cuda", "settings": settings,
            "sentinel_positions": sentinel_positions(settings["measured_iterations"], settings["sentinel_interval"]),
            "timeout": timeout, "max_input_elements": max_input_elements,
            "max_batch_elements": settings["replay_memory_factor"] * max_input_elements,
            "redact_env": list(redact_env), "runtime": scoring._runtime(),
            "private_evaluation": "not_run", "leaderboard_ready": False,
            "work_reserved": reservation, **core.task_fingerprints(task), **source_fingerprints()}


def profile_candidate_matched(task, code, oracle_code, *, protocol_version, device="cuda", settings=None,
                              timeout=120, max_input_elements=8_388_608, redact_env=()):
    """Matched replay profile of public cases in a fresh process, under a wall deadline.

    Invalid configuration raises ``core.PackError`` before any work (the same
    contract as ``scoring.profile_candidate``). Without CUDA, nothing executes
    and the result is ``blocked_no_cuda``.
    """
    started = time.monotonic()
    settings, error = normalize_settings(settings)
    if error:
        raise core.PackError(error)
    redact_env = core.normalize_redact_env(redact_env)
    if device != "cuda":
        raise core.PackError("profiling requires device='cuda'; there is no CPU timing fallback")
    if type(timeout) not in {int, float} or not math.isfinite(timeout) or not 0 < timeout <= 3600:
        raise core.PackError("profile timeout must be finite and in (0, 3600]")
    if type(max_input_elements) is not int or max_input_elements < 1:
        raise core.PackError("max_input_elements must be a positive integer")
    if not isinstance(protocol_version, str) or not protocol_version:
        raise core.PackError("protocol_version must be a nonempty string")
    if any(not isinstance(source, str) or not source.strip() for source in (code, oracle_code)):
        raise core.PackError("candidate and oracle source must be nonempty strings")
    task = json.loads(json.dumps(task, allow_nan=False))
    scoring._validate_task(task)
    metadata = report_metadata(task, code, oracle_code, protocol_version=protocol_version, settings=settings,
                               timeout=timeout, max_input_elements=max_input_elements, redact_env=redact_env)
    if not torch.cuda.is_available():
        return _base_result("blocked_no_cuda") | metadata | {"wall_seconds": time.monotonic() - started}
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(send, task, code, oracle_code, settings,
                                                  max_input_elements, redact_env))
    process.start()
    send.close()
    try:
        remaining = max(0, timeout - (time.monotonic() - started))
        if receive.poll(remaining):
            try:
                result = receive.recv()
            except EOFError:
                result = _base_result("worker_error", work=_empty_work(unknown=True))
        else:
            result = _base_result("timeout", work=_empty_work(unknown=True))
    finally:
        receive.close()
        process.join(timeout=0.2)
        if process.is_alive():
            process.terminate()
            process.join(timeout=1)
        if process.is_alive():
            process.kill()
            process.join()
    after = {**core.task_fingerprints(task), **source_fingerprints()}
    if any(metadata[key] != value for key, value in after.items()):
        result = _base_result("sources_changed", work=result.get("work", _empty_work(unknown=True)))
    return result | metadata | {"wall_seconds": time.monotonic() - started}
