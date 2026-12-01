"""Bounded, public-only CUDA profiling with strict per-invocation correctness.

This is an opt-in diagnostic protocol. It does not replace the legacy score,
create a leaderboard submission, or provide a sandbox for hostile candidates.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import multiprocessing
from pathlib import Path
import platform
import statistics
import tempfile
import time

import torch

from benchmark.taskpacks import core, eligibility


SCORING_PROTOCOL_VERSION = "tritongym.public-profile.v1"
DEFAULT_SETTINGS = {"warmup_iterations": 5, "measured_iterations": 20,
                    "max_relative_iqr": 0.25}
COUNT_FIELDS = (
    "reference_calls", "correctness_candidate_calls", "correctness_oracle_calls",
    "eligibility_candidate_calls", "warmup_candidate_calls", "warmup_oracle_calls",
    "measured_candidate_calls", "measured_oracle_calls", "candidate_output_checks",
    "oracle_output_checks",
)


def normalize_settings(settings=None):
    """Return a complete finite protocol configuration; reject unknown knobs."""
    if settings is None:
        settings = {}
    if not isinstance(settings, dict) or set(settings) - set(DEFAULT_SETTINGS):
        raise core.PackError("unknown profiling settings")
    result = {**DEFAULT_SETTINGS, **settings}
    for name, lower, upper in (("warmup_iterations", 1, 100), ("measured_iterations", 5, 200)):
        value = result[name]
        if type(value) is not int or not lower <= value <= upper:
            raise core.PackError(f"{name} must be an integer in [{lower}, {upper}]")
    value = result["max_relative_iqr"]
    if type(value) not in {int, float} or not math.isfinite(value) or not 0 <= value <= 1:
        raise core.PackError("max_relative_iqr must be finite and in [0, 1]")
    result["max_relative_iqr"] = float(value)
    return result


def work_reservation(case_count, settings=None):
    """Maximum invocation/check counts, reserved before one profiling attempt.

    A timeout may make actual counts unknown. The reservation is still spent.
    CUDA-event sample milliseconds are separate from these invocation counts;
    the outer process deadline bounds wall time, not a claim of GPU-active time.
    """
    if type(case_count) is not int or case_count < 1:
        raise core.PackError("case_count must be a positive integer")
    settings = normalize_settings(settings)
    warmup, measured = settings["warmup_iterations"], settings["measured_iterations"]
    return {"reference_calls": 2 * case_count,
            "correctness_candidate_calls": 2 * case_count,
            "correctness_oracle_calls": 2 * case_count,
            "eligibility_candidate_calls": case_count,
            "warmup_candidate_calls": warmup * case_count,
            "warmup_oracle_calls": warmup * case_count,
            "measured_candidate_calls": measured * case_count,
            "measured_oracle_calls": measured * case_count,
            "candidate_output_checks": (3 + warmup + measured) * case_count,
            "oracle_output_checks": (2 + warmup + measured) * case_count}


def _empty_work(*, unknown=False):
    return {key: None if unknown else 0 for key in COUNT_FIELDS} | {
        "sampled_gpu_ms": None if unknown else 0.0}


def _file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_fingerprints():
    return {"scorer_sha256": _file_hash(__file__),
            "eligibility_sha256": _file_hash(eligibility.__file__),
            "checker_sha256": _file_hash(core.__file__)}


def _validate_task(task):
    if not isinstance(task, dict) or not isinstance(task.get("id"), str) or not task["id"].isidentifier():
        raise core.PackError("invalid task id")
    if not isinstance(task.get("entry_point"), str) or not task["entry_point"].isidentifier():
        raise core.PackError("invalid entry point")
    reference = task.get("reference", {})
    if not isinstance(reference, dict) or not isinstance(reference.get("path"), str) \
            or not isinstance(reference.get("symbol"), str):
        raise core.PackError("invalid reference")
    path = (core.REPO_ROOT / reference["path"]).resolve()
    if not path.is_relative_to(core.REPO_ROOT) or not path.is_file():
        raise core.PackError("reference must be a repository file")
    for name in ("atol", "rtol"):
        value = task.get(name)
        if type(value) not in {int, float} or not math.isfinite(value) or value < 0:
            raise core.PackError("tolerances must be finite and nonnegative")
    cases = task.get("cases")
    if not isinstance(cases, list) or not cases:
        raise core.PackError("profiling requires public cases")
    ids = set()
    for case in cases:
        core.validate_case(case)
        if case["id"] in ids:
            raise core.PackError("duplicate public case id")
        ids.add(case["id"])
    observed = task.get("observe_args", [])
    if not isinstance(observed, list) or any(type(i) is not int for i in observed) \
            or len(observed) != len(set(observed)):
        raise core.PackError("invalid observed arguments")
    if any(i < 0 or any(i >= len(case["args"]) for case in cases) for i in observed):
        raise core.PackError("observed argument index out of range")


def _runtime():
    result = {"python": platform.python_version(), "torch": str(torch.__version__),
              "cuda_runtime": torch.version.cuda}
    try:
        result["triton"] = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        result["triton"] = None
    return result


def _precision():
    return {"float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32}


def _execution_state():
    return {"precision": _precision(),
            "defaults": _execution_defaults(),
            "cuda_device": torch.cuda.current_device() if torch.cuda.is_available() else None}


def _execution_defaults():
    return {"dtype": str(torch.get_default_dtype()), "device": str(torch.get_default_device())}


class _ExecutionStateChanged(RuntimeError):
    def __init__(self, role, phase):
        self.role, self.phase = role, phase


def _assert_execution_state(expected, role, phase):
    if _execution_state() != expected:
        raise _ExecutionStateChanged(role, phase)


def _load_callable(code, path, entry_point, name):
    path.write_text(code, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise TypeError("could not load source")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, entry_point)
    if not callable(fn) or isinstance(fn, type):
        raise TypeError("entry point must be a function")
    return fn


def _mismatches(result, candidate_args, original_args, expected, task):
    errors = core.compare_tree(core._observables(result, candidate_args, task), expected,
                               atol=task["atol"], rtol=task["rtol"])
    for index, original in enumerate(original_args):
        if index not in task.get("observe_args", []) and not torch.equal(candidate_args[index], original):
            errors.append({"path": f"args[{index}]", "reason": "modified_readonly_input"})
    return errors


class _InvocationFailure(Exception):
    def __init__(self, role, phase, *, error_type=None, mismatches=None):
        self.role, self.phase = role, phase
        self.error_type, self.mismatches = error_type, mismatches


class _EligibilityFailure(Exception):
    def __init__(self, phase, evidence):
        self.phase, self.evidence = phase, evidence


def _checked_call(fn, args, kwargs, expected, task, *, role, phase, work, events=None,
                  guarded=False, evidence_rows=None, execution_state=None):
    """One fresh-input invocation, with all comparisons outside event timing."""
    fresh = core.clone_args(args)
    call_kwargs = copy.deepcopy(kwargs)
    _assert_execution_state(execution_state, role, phase)
    torch.cuda.synchronize()
    invocation_error = []
    def counted_fn(*call_args, **call_kwargs):
        work[f"{phase}_{role}_calls"] += 1
        try:
            return fn(*call_args, **call_kwargs)
        except Exception as exc:
            invocation_error.append(type(exc).__name__)
            raise

    guard_evidence = None
    try:
        with torch.no_grad():
            if events is not None:
                events[0].record()
                # Recording a marker on one stream does not order another
                # stream's launch after it. Complete the start marker before
                # invoking source code that may choose a different stream.
                events[0].synchronize()
            if guarded:
                result, guard_evidence = eligibility.guarded_call(counted_fn, fresh, call_kwargs, device="cuda")
            else:
                result = counted_fn(*fresh, **call_kwargs)
            if events is not None:
                # Completion on *all* streams precedes the end event. Merely
                # synchronizing after recording it could undercount side-stream
                # work. The included host synchronization gap is intentional;
                # this is synchronized invocation latency, not kernel-only time.
                torch.cuda.synchronize()
                events[1].record()
        torch.cuda.synchronize()
    except Exception as exc:
        if invocation_error:
            raise _InvocationFailure(role, phase, error_type=invocation_error[-1]) from exc
        raise
    elapsed = None
    if events is not None:
        elapsed = float(events[0].elapsed_time(events[1]))
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("CUDA event duration must be finite and positive")
        work["sampled_gpu_ms"] += elapsed
    if guarded:
        evidence_rows.append({"phase": phase, "invocation_index": len(evidence_rows), "evidence": guard_evidence})
        if guard_evidence.get("eligible") is not True:
            raise _EligibilityFailure(phase, guard_evidence)
    _assert_execution_state(execution_state, role, phase)
    # Keep output alive until the end event completes. Input reset and output
    # validation are outside timing; the completion-barrier gap is inside it.
    work[f"{role}_output_checks"] += 1
    errors = _mismatches(result, fresh, args, expected, task)
    if errors:
        raise _InvocationFailure(role, phase, mismatches=errors)
    return elapsed


def _quantile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def summarize_samples(samples, max_relative_iqr):
    """Median and linearly interpolated quartiles; invalid samples never vanish."""
    if not isinstance(samples, list) or len(samples) < 5 or any(
        type(value) not in {int, float} or not math.isfinite(value) or value <= 0 for value in samples
    ):
        raise ValueError("timing needs at least five finite positive samples")
    median = statistics.median(samples)
    q1, q3 = _quantile(samples, 0.25), _quantile(samples, 0.75)
    relative_iqr = (q3 - q1) / median
    return {"samples_ms": samples, "median_ms": median, "q1_ms": q1, "q3_ms": q3,
            "relative_iqr": relative_iqr, "stable": relative_iqr <= max_relative_iqr}


def _base_result(status, *, work=None, cases=None, candidate_correctness=None):
    return {"status": status, "qualified": False, "scored_submission": False,
            "candidate_correctness": candidate_correctness, "speedup_vs_oracle": None,
            "timing_status": "not_measured", "triton_eligibility": "not_checked",
            "cases": [] if cases is None else cases,
            "work": _empty_work() if work is None else work}


def _profile_inline(task, code, oracle_code, settings, max_input_elements):
    work, rows = _empty_work(), []
    result = _base_result("worker_error", work=work, cases=rows)
    execution_state = _execution_state()
    try:
        reference = core.load_reference(task)
        _assert_execution_state(execution_state, "reference", "import")
    except Exception as exc:
        return result | {"status": "reference_error", "error_type": type(exc).__name__}
    with tempfile.TemporaryDirectory(prefix="tritongym-profile-") as directory:
        directory = Path(directory)
        try:
            candidate = _load_callable(code, directory / "candidate.py", task["entry_point"], "_profile_candidate")
            _assert_execution_state(execution_state, "candidate", "import")
        except _ExecutionStateChanged:
            return result | {"status": "ineligible", "triton_eligibility": "ineligible",
                             "error_type": "ExecutionPolicyChanged", "failed_phase": "candidate_import"}
        except Exception as exc:
            return result | {"status": "candidate_error", "candidate_correctness": False,
                             "error_type": type(exc).__name__}
        try:
            oracle = _load_callable(oracle_code, directory / "oracle.py", task["entry_point"], "_profile_oracle")
            _assert_execution_state(execution_state, "oracle", "import")
        except Exception as exc:
            return result | {"status": "oracle_error", "error_type": type(exc).__name__}
        functions = {"candidate": candidate, "oracle": oracle}
        events = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        def counted_reference(*args, **kwargs):
            _assert_execution_state(execution_state, "reference", "reference")
            work["reference_calls"] += 1
            output = reference(*args, **kwargs)
            _assert_execution_state(execution_state, "reference", "reference")
            return output

        for case in task["cases"]:
            row = {"case_id": case["id"], "status": "not_profiled", "candidate_correctness": None,
                   "speedup_vs_oracle": None, "candidate_timing": None, "oracle_timing": None,
                   "guarded_invocations": []}
            rows.append(row)
            try:
                args, kwargs, expected = core._reference_case(task, case, counted_reference, "cuda", max_input_elements)
                torch.cuda.synchronize()
            except Exception as exc:
                row.update(status="reference_error", error_type=type(exc).__name__)
                return result | {"status": "reference_error"}
            try:
                for role, fn in functions.items():
                    _checked_call(fn, args, kwargs, expected, task, role=role, phase="correctness", work=work,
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
                        raise _InvocationFailure("candidate", "eligibility", error_type=invocation_error[-1]) from exc
                    raise
                row["eligibility"] = evidence
                if evidence.get("eligible") is not True:
                    observed_status = evidence.get("status", "inconclusive")
                    status = "ineligible" if observed_status == "ineligible" else "eligibility_error"
                    row["status"] = status
                    return result | {"status": status, "triton_eligibility": observed_status}
                _assert_execution_state(execution_state, "candidate", "eligibility")
                torch.cuda.synchronize()
                work["candidate_output_checks"] += 1
                errors = _mismatches(actual, fresh, args, expected, task)
                if errors:
                    raise _InvocationFailure("candidate", "eligibility", mismatches=errors)
                for _ in range(settings["warmup_iterations"]):
                    for role, fn in functions.items():
                        _checked_call(fn, args, kwargs, expected, task, role=role, phase="warmup", work=work,
                                      guarded=role == "candidate", evidence_rows=row["guarded_invocations"], execution_state=execution_state)
                samples = {"candidate": [], "oracle": []}
                for sample in range(settings["measured_iterations"]):
                    # Alternate pair order, rather than time all candidate calls
                    # first and all oracle calls during a different thermal state.
                    order = ("candidate", "oracle") if sample % 2 == 0 else ("oracle", "candidate")
                    for role in order:
                        samples[role].append(_checked_call(functions[role], args, kwargs, expected, task,
                                                          role=role, phase="measured", work=work, events=events,
                                                          guarded=role == "candidate", evidence_rows=row["guarded_invocations"], execution_state=execution_state))
                for role, fn in functions.items():
                    _checked_call(fn, args, kwargs, expected, task, role=role, phase="correctness", work=work,
                                  guarded=role == "candidate", evidence_rows=row["guarded_invocations"], execution_state=execution_state)
                row["candidate_correctness"] = True
                for role in functions:
                    row[role + "_timing"] = summarize_samples(samples[role], settings["max_relative_iqr"])
                stable = row["candidate_timing"]["stable"] and row["oracle_timing"]["stable"]
                row["status"] = "profiled" if stable else "timing_unstable"
                if stable:
                    row["speedup_vs_oracle"] = row["oracle_timing"]["median_ms"] / row["candidate_timing"]["median_ms"]
            except _InvocationFailure as exc:
                status = "oracle_error" if exc.role == "oracle" else (
                    "candidate_incorrect" if exc.mismatches is not None else "candidate_error")
                row.update(status=status, failed_phase=exc.phase)
                if exc.mismatches is not None:
                    row["mismatches"] = exc.mismatches
                if exc.error_type is not None:
                    row["error_type"] = exc.error_type
                return result | {"status": status, "candidate_correctness": False if exc.role == "candidate" else None}
            except _EligibilityFailure as exc:
                observed_status = exc.evidence.get("status", "inconclusive")
                status = "ineligible" if observed_status == "ineligible" else "eligibility_error"
                row.update(status=status, failed_phase=exc.phase)
                return result | {"status": status, "triton_eligibility": observed_status}
            except _ExecutionStateChanged as exc:
                status = "ineligible" if exc.role == "candidate" else "oracle_error"
                row.update(status=status, failed_phase=exc.phase, error_type="ExecutionPolicyChanged")
                return result | {"status": status, "triton_eligibility": "ineligible" if exc.role == "candidate" else "not_checked"}
            except Exception as exc:
                row.update(status="timing_error", error_type=type(exc).__name__)
                return result | {"status": "timing_error"}
    stable = all(row["status"] == "profiled" for row in rows)
    result.update(status="profiled" if stable else "timing_unstable", qualified=stable,
                  candidate_correctness=True, timing_status="measured" if stable else "unstable",
                  triton_eligibility="eligible_under_runtime_policy_v1")
    if stable:
        result["speedup_vs_oracle"] = math.exp(statistics.mean(math.log(row["speedup_vs_oracle"]) for row in rows))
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
        # Pin the reference's FP32 matmul policy; record the effective settings.
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        props = torch.cuda.get_device_properties(0)
        result = _profile_inline(task, code, oracle_code, settings, max_input_elements)
        result["gpu"] = {"name": props.name, "compute_capability": [props.major, props.minor],
                         "memory_bytes": props.total_memory}
        result["precision"] = _precision()
        result["execution_defaults"] = _execution_defaults()
        connection.send(result)
    except BaseException as exc:
        connection.send(_base_result("worker_error", work=_empty_work(unknown=True)) | {
            "error_type": type(exc).__name__})
    finally:
        connection.close()


def profile_candidate(task, code, oracle_code, *, protocol_version, device="cuda", settings=None,
                      timeout=120, max_input_elements=8_388_608, redact_env=()):
    """Profile public cases in a fresh process, under a finite wall deadline.

    The oracle is an explicitly supplied callable with the task entry point. Its
    hash is recorded; this function does not assume that it is a Triton oracle.
    Invalid configuration raises PackError before work. An unavailable CUDA
    device produces a structured unqualified result, never CPU timing.
    """
    started = time.monotonic()
    settings = normalize_settings(settings)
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
    _validate_task(task)
    metadata = {"schema_version": 1, "scoring_protocol_version": SCORING_PROTOCOL_VERSION,
                "task_id": task["id"], "protocol_version": protocol_version,
                "candidate_sha256": core.code_sha256(code), "oracle_sha256": core.code_sha256(oracle_code),
                "case_count": len(task["cases"]), "device": device, "settings": settings,
                "timeout": timeout, "max_input_elements": max_input_elements,
                "redact_env": list(redact_env), "runtime": _runtime(),
                "private_evaluation": "not_run", "leaderboard_ready": False,
                "timing_protocol": "cuda_events_device_completion_fresh_inputs_checked_every_invocation",
                "latency_metric": "synchronized_invocation_latency",
                "host_completion_gap_in_timing": True,
                "start_event_synchronized_before_invocation": True,
                "candidate_runtime_guard_in_timing": True,
                "oracle_runtime_guard_in_timing": False,
                "sample_order": "alternating_candidate_oracle_pairs",
                "oracle_kind": "supplied_callable", "input_reset_in_timing": False,
                "initial_compilation_in_timing": False,
                "later_recompilation_policy": "included_if_triggered_by_timed_invocation",
                "timed_output_validation": "every_invocation_after_end_event",
                "work_reserved": work_reservation(len(task["cases"]), settings),
                **core.task_fingerprints(task), **source_fingerprints()}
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
