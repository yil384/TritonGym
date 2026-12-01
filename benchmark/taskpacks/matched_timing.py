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
   barrier before the end event, latency ``interval / K``. Every invocation
   gets its own fresh input copy (read-only tasks included), so no two timed
   invocations ever see the same input objects or storage. ``K`` is calibrated
   once per case, before any candidate replay, from the oracle alone: an
   initial guess from the median single-call interval, then up to
   ``calibration_refine_rounds`` measured oracle batches that rescale ``K``
   until the batch interval reaches ``target_interval_ms`` (or the cap or the
   memory budget binds). The same ``K`` is used for both sides. Pairs
   alternate order. Every timed output, all declared mutated state, and all
   read-only inputs are checked after the end event, and a batch whose outputs
   share storage with another invocation's output or input, or reuse a
   still-live tensor the same role returned earlier in the attempt, is rejected.
3. **Sentinels.** Before predeclared samples, an untimed *guarded* candidate
   invocation must pass the runtime policy and correctness; a failure
   invalidates the whole attempt. A final guarded candidate and oracle
   correctness call follows the samples.

Limitations (by design, documented): timed replays are unguarded. A candidate
that detects the guard (or timing) could behave differently in unguarded
replays; sentinels and per-invocation output checks reduce, but do not remove,
that possibility. Fresh per-invocation inputs and the aliasing checks defeat
memoization keyed on input identity that returns the cached tensor, but not a
candidate that recognizes repeated input *values* (or reused allocator
addresses) and writes a copy of a cached answer into fresh storage. This is
not a sandbox.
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
import weakref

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
    "calibration_refine_rounds": 4,
}
INTEGER_RANGES = {"warmup_iterations": (1, 100), "measured_iterations": (5, 200),
                  "max_batch_invocations": (1, 1024), "calibration_iterations": (3, 50),
                  "replay_warmup_batches": (1, 20), "sentinel_interval": (1, 200),
                  "replay_memory_factor": (1, 64), "calibration_refine_rounds": (0, 10)}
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
    "batch_size_calibration": ("ceil(target_interval_ms / oracle_single_call_median_ms), then up to "
                               "calibration_refine_rounds measured oracle batches rescale K by "
                               "ceil(K * target_interval_ms / batch_interval_ms); capped by max_batch_invocations "
                               "and the memory budget; once per case before any candidate replay"),
    "achieved_interval_recorded": True,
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
    "replay_input_policy": "fresh_copy_per_invocation_for_every_task",
    "timed_output_aliasing_check": ("reject outputs sharing storage with another invocation's output or input "
                                    "in the batch, or reusing a still-live tensor the same role returned earlier in the "
                                    "attempt (timed or guarded)"),
    "initial_compilation_in_timing": False,
    "later_recompilation_policy": "included_if_triggered_by_timed_invocation",
    "timed_output_validation": "every_invocation_after_end_event",
    "sentinel_policy": "untimed_guarded_candidate_invocation_before_each_predeclared_sample",
    "sentinel_limitation": ("A candidate that detects the runtime guard can behave differently in unguarded "
                            "timed replays; sentinels and output checks do not prevent that. A candidate that "
                            "memoizes on repeated input values or allocator addresses and copies a cached "
                            "answer into fresh storage is not detected either."),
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
    refine = settings["calibration_refine_rounds"] * cap
    return {"reference_calls": 4 * n,
            "correctness_candidate_calls": 2 * n, "correctness_oracle_calls": 2 * n,
            "eligibility_candidate_calls": n,
            "warmup_candidate_calls": warmup * n, "warmup_oracle_calls": warmup * n,
            "calibration_oracle_calls": (calibration + refine) * n,
            "replay_warmup_candidate_calls": replay_warmup * cap * n,
            "replay_warmup_oracle_calls": replay_warmup * cap * n,
            "replay_candidate_calls": measured * cap * n, "replay_oracle_calls": measured * cap * n,
            "sentinel_candidate_calls": sentinels * n,
            "candidate_output_checks": (3 + warmup + sentinels) * n + replay_checks,
            "oracle_output_checks": (2 + warmup + calibration + refine) * n + replay_checks}, None


def expected_case_work(settings, batch_invocations, refinement_calls=0):
    """Exact counts one fully completed case charges, given its calibrated ``K``.

    ``refinement_calls`` is the sum of ``K`` over the measured oracle
    calibration batches (``calibration["refinement"]``).
    """
    warmup, measured = settings["warmup_iterations"], settings["measured_iterations"]
    calibration, replay_warmup = settings["calibration_iterations"], settings["replay_warmup_batches"]
    sentinels = len(sentinel_positions(measured, settings["sentinel_interval"]))
    replay = (replay_warmup + measured) * batch_invocations
    return {"reference_calls": 4, "correctness_candidate_calls": 2, "correctness_oracle_calls": 2,
            "eligibility_candidate_calls": 1, "warmup_candidate_calls": warmup, "warmup_oracle_calls": warmup,
            "calibration_oracle_calls": calibration + refinement_calls,
            "replay_warmup_candidate_calls": replay_warmup * batch_invocations,
            "replay_warmup_oracle_calls": replay_warmup * batch_invocations,
            "replay_candidate_calls": measured * batch_invocations,
            "replay_oracle_calls": measured * batch_invocations,
            "sentinel_candidate_calls": sentinels,
            "candidate_output_checks": 3 + warmup + sentinels + replay,
            "oracle_output_checks": 2 + warmup + calibration + refinement_calls + replay}


def batch_elements(batch_invocations, input_elements, output_elements, mutating):
    """Elements live during one timed batch: one input copy and one retained output per invocation.

    ``mutating`` is kept for the record only: every task, read-only or not, gets
    a fresh input copy per invocation, so input identity never repeats in a batch.
    """
    return batch_invocations * (input_elements + output_elements)


def calibrate_batch(single_call_samples_ms, *, target_interval_ms, max_batch_invocations,
                    input_elements, output_elements, mutating, max_batch_elements):
    """Choose ``K`` once per case; ``(calibration, None)`` or ``(None, error)``.

    ``K = ceil(target / median oracle single-call interval)``, capped by
    ``max_batch_invocations`` and then reduced until the batch's live input
    copies and retained outputs fit ``max_batch_elements``. ``K = 1`` is always
    allowed (the case itself already fit the input limit). The single-call
    interval includes fixed host overhead, so this initial ``K`` undershoots
    the target; ``refine_batch`` then corrects it from measured oracle batches.
    ``k_memory_limit`` is the largest ``K`` up to the cap that fits the budget.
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
    while (k_memory < max_batch_invocations
           and batch_elements(k_memory + 1, input_elements, output_elements, mutating) <= max_batch_elements):
        k_memory += 1
    batch = min(k_target, k_memory)
    return {"oracle_single_call_samples_ms": samples, "oracle_single_call_median_ms": single,
            "target_interval_ms": float(target_interval_ms), "max_batch_invocations": max_batch_invocations,
            "k_target": k_target, "k_memory_limit": k_memory, "k_initial": batch, "batch_invocations": batch,
            "k_reduced_for_memory": batch < k_target, "mutating_inputs": bool(mutating),
            "input_elements": input_elements, "output_elements": output_elements,
            "batch_elements": batch_elements(batch, input_elements, output_elements, mutating),
            "max_batch_elements": max_batch_elements}, None


def next_batch_size(batch_invocations, interval_ms, *, target_interval_ms, max_batch_invocations):
    """Unclamped-by-memory ``K`` for the next calibration round, or ``None`` when the target is reached.

    Rescales proportionally, ``min(cap, ceil(K * target / interval))``. Fixed
    host overhead makes each step undershoot slightly, so rounds converge to
    the target from below.
    """
    if interval_ms >= target_interval_ms:
        return None
    return min(max_batch_invocations, math.ceil(batch_invocations * target_interval_ms / interval_ms))


def refine_batch(calibration, measure, *, rounds):
    """Refine ``calibration`` with measured oracle batches; ``(calibration, None)`` or ``(None, error)``.

    ``measure(K)`` returns one oracle batch interval in ms (the worker times
    it; the report validator replays the recorded intervals). Apart from
    ``measure`` this is pure, so the recorded ``refinement`` fully determines
    the final ``K``. Rounds stop when the target is reached, ``K`` cannot grow
    (cap or memory budget), or ``rounds`` batches were measured. Exceptions
    raised by ``measure`` propagate.
    """
    if type(rounds) is not int or rounds < 0:
        return None, "rounds must be a nonnegative integer"
    result = dict(calibration)
    cap, memory = result["max_batch_invocations"], result["k_memory_limit"]
    upper = min(cap, memory)
    batch, steps, wanted = result["k_initial"], [], result["k_target"]
    while len(steps) < rounds and batch < upper:
        interval = measure(batch)
        if type(interval) not in {int, float} or not math.isfinite(interval) or interval <= 0:
            return None, "calibration batch interval must be finite and positive"
        steps.append({"batch_invocations": batch, "interval_ms": float(interval)})
        proposed = next_batch_size(batch, interval, target_interval_ms=result["target_interval_ms"],
                                   max_batch_invocations=cap)
        if proposed is None or min(proposed, upper) <= batch:
            if proposed is not None:
                wanted = max(wanted, proposed)
            break
        wanted = max(wanted, proposed)
        batch = min(proposed, upper)
    result.update(refinement=steps, batch_invocations=batch, k_reduced_for_memory=wanted > memory,
                  batch_elements=batch_elements(batch, result["input_elements"], result["output_elements"],
                                                result["mutating_inputs"]))
    return result, None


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


def _storages(value):
    """Storage base addresses of every nonempty tensor leaf (non-tensor leaves are ignored)."""
    pointers, stack = set(), [value]
    while stack:
        item = stack.pop()
        if torch.is_tensor(item):
            if item.untyped_storage().nbytes() > 0:
                pointers.add(item.untyped_storage().data_ptr())
        elif isinstance(item, (tuple, list)):
            stack.extend(item)
        elif isinstance(item, dict):
            stack.extend(item.values())
    return pointers


def _tensor_leaves(value):
    stack, leaves = [value], []
    while stack:
        item = stack.pop()
        if torch.is_tensor(item):
            leaves.append(item)
        elif isinstance(item, (tuple, list)):
            stack.extend(item)
        elif isinstance(item, dict):
            stack.extend(item.values())
    return leaves


def _aliasing_errors(outputs, inputs, history):
    """Mismatch rows for timed outputs that reuse storage instead of being computed per invocation.

    An output may alias its *own* invocation's inputs (an in-place update), but
    never another invocation's output or input, and never a still-live output
    returned earlier in the attempt by the same role, timed or guarded
    (``history`` holds weak references, so legitimately freed outputs do not
    count: an allocator cannot hand out storage that is still alive).
    """
    errors = []
    input_storages = [_storages(item) for item in inputs]
    output_storages = [_storages(item) for item in outputs]
    live = [ref() for ref in history]
    live = [tensor for tensor in live if tensor is not None]
    live_ids = {id(tensor) for tensor in live}
    live_storages = _storages(live)
    for index, storages in enumerate(output_storages):
        for other in range(len(outputs)):
            if other != index and (storages & output_storages[other] or storages & input_storages[other]):
                errors.append({"path": f"invocation[{index}]", "reason": "output_aliases_other_invocation"})
                break
        if any(id(leaf) in live_ids for leaf in _tensor_leaves(outputs[index])) or storages & live_storages:
            errors.append({"path": f"invocation[{index}]", "reason": "output_reuses_earlier_batch_output"})
    return errors


def _timed_batch(fn, args, kwargs, expected, task, *, role, phase, work, batch, mutating,
                 execution_state, events=None, gpu_field=None, history=None):
    """``batch`` back-to-back invocations; identical code path for candidate and oracle.

    Every invocation gets its own fresh input copy (``mutating`` or not), made
    and synchronized before the start event, so a candidate cannot memoize on
    input identity within a batch. No runtime guard, profiler, or comparison
    runs inside the interval; the only per-call instrumentation is the shared
    counter, for both roles alike. After the end event every output and input
    is checked, then output storage aliasing (``_aliasing_errors``).
    ``history`` (a list per role and attempt) holds weak references to every
    earlier output of that role and collects this batch's outputs.
    """
    scoring._assert_execution_state(execution_state, role, phase)
    inputs = [core.clone_args(args) for _ in range(batch)]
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
    history = [] if history is None else history
    errors = _aliasing_errors(outputs, inputs, history)
    if errors:
        raise scoring._InvocationFailure(role, phase, mismatches=errors)
    for output in outputs:
        _remember(history, output)
    return elapsed


def _remember(history, output):
    """Add weak references to ``output``'s tensors, dropping references to freed tensors."""
    history[:] = [ref for ref in history if ref() is not None]
    history.extend(weakref.ref(leaf) for leaf in _tensor_leaves(output))


def _recording(fn, history):
    """``fn`` for untimed guarded/qualification calls: its outputs join ``history``.

    Only bookkeeping after the call returns; the guarded checks themselves are
    the diagnostic scorer's, unchanged. This lets a timed batch detect a
    candidate returning a tensor it cached during a guarded call.
    """
    def recorded(*args, **kwargs):
        output = fn(*args, **kwargs)
        _remember(history, output)
        return output
    return recorded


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


def _time_case(task, prepared, functions, settings, max_input_elements, work, row, execution_state, events, *,
               recorded, histories):
    """Time one case. ``functions`` run in timed batches; ``recorded`` wraps them for untimed guarded calls."""
    args, kwargs, expected = prepared
    mutating = bool(task.get("observe_args"))
    common = {"work": work, "mutating": mutating, "execution_state": execution_state}

    def oracle_batch(size):
        return _timed_batch(functions["oracle"], args, kwargs, expected, task, role="oracle", phase="calibration",
                            batch=size, events=events, gpu_field="calibration_gpu_ms",
                            history=histories["oracle"], **common)

    single = [oracle_batch(1) for _ in range(settings["calibration_iterations"])]
    calibration, error = calibrate_batch(
        single, target_interval_ms=settings["target_interval_ms"],
        max_batch_invocations=settings["max_batch_invocations"],
        input_elements=sum(tensor.numel() for tensor in args), output_elements=_elements(expected["return"]),
        mutating=mutating, max_batch_elements=settings["replay_memory_factor"] * max_input_elements)
    if error:
        raise ValueError(error)
    calibration, error = refine_batch(calibration, oracle_batch, rounds=settings["calibration_refine_rounds"])
    if error:
        raise ValueError(error)
    row["calibration"] = calibration
    batch = calibration["batch_invocations"]
    for _ in range(settings["replay_warmup_batches"]):
        for role in ("candidate", "oracle"):
            _timed_batch(functions[role], args, kwargs, expected, task, role=role, phase="replay_warmup",
                         batch=batch, history=histories[role], **common)
    positions = set(sentinel_positions(settings["measured_iterations"], settings["sentinel_interval"]))
    intervals = {"candidate": [], "oracle": []}
    orders = []
    for sample in range(settings["measured_iterations"]):
        if sample in positions:
            sentinel = {"before_sample": sample, "status": "failed"}
            row["sentinels"].append(sentinel)
            scoring._checked_call(recorded["candidate"], args, kwargs, expected, task, role="candidate",
                                  phase="sentinel", work=work, guarded=True,
                                  evidence_rows=row["guarded_invocations"], execution_state=execution_state)
            sentinel["status"] = "passed"
        order = ("candidate", "oracle") if sample % 2 == 0 else ("oracle", "candidate")
        orders.append(list(order))
        for role in order:
            intervals[role].append(_timed_batch(functions[role], args, kwargs, expected, task, role=role,
                                                phase="replay", batch=batch, events=events,
                                                gpu_field="sampled_gpu_ms", history=histories[role],
                                                **common))
    for role, fn in recorded.items():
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
        histories = {"candidate": [], "oracle": []}
        recorded = {role: _recording(fn, histories[role]) for role, fn in functions.items()}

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
                _qualify_case(task, prepared, recorded, settings, work, row, execution_state)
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
                                              execution_state, events, recorded=recorded, histories=histories)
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
            achieved = statistics.median(row["oracle_timing"]["interval_samples_ms"])
            row["calibration"].update(achieved_oracle_median_interval_ms=achieved,
                                      target_interval_reached=achieved >= settings["target_interval_ms"])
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
