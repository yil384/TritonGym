"""Evidence for a limited, fail-closed Triton runtime policy.

The observed invocation may use PyTorch only for uninitialized allocation and
tensor views. A successful non-warmup Triton JIT invocation must be matched to
an actual CUDA profiler event by the compiled kernel's name. Unknown activity,
missing CUPTI evidence, and unsupported runtime APIs do not qualify.

This is an observation of one invocation, not a security sandbox or a proof
that Triton performed all semantically necessary work. In particular, this does
not protect against hostile Python/native code that tampers with instrumentation
or caches answers across invocations. Timing is performed separately, without
profiler overhead. Run this helper only in the scorer's isolated worker, after
compilation, on fresh inputs; the caller owns correctness and the deadline.

Primary API references (checked 2026-11-30):
https://docs.pytorch.org/docs/stable/profiler.html
https://github.com/pytorch/pytorch/blob/main/torch/utils/_python_dispatch.py
https://github.com/triton-lang/triton/blob/main/python/triton/runtime/jit.py
https://github.com/triton-lang/triton/blob/main/python/triton/compiler/compiler.py
"""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, contextmanager
import functools
import hashlib
import importlib.metadata
import inspect
import math
from pathlib import Path
import threading

import torch
from torch.autograd import DeviceType
from torch.utils._python_dispatch import TorchDispatchMode


POLICY_VERSION = "triton-runtime-observation-v1"
_POLICY_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
MAX_EVENTS = 4096
MAX_LAUNCHES = 1024
# Deliberately omit clone/copy/contiguous, zeros/ones/full, fill_, casts,
# reductions, indexing that materializes values, and all tensor arithmetic.
# reshape is also omitted: a reshape can copy a noncontiguous tensor. A reshape
# that PyTorch lowers to a view is covered by aten.view instead.
ALLOWED_OPS = frozenset({
    "aten.empty.memory_format", "aten.empty_like.default", "aten.empty_strided.default",
    "aten.new_empty.default", "aten.new_empty_strided.default",
    "aten.alias.default", "aten.detach.default", "aten.view.default", "aten._unsafe_view.default",
    "aten.as_strided.default", "aten.transpose.int", "aten.t.default", "aten.permute.default",
    "aten.squeeze.default", "aten.squeeze.dim", "aten.squeeze.dims", "aten.unsqueeze.default",
    "aten.expand.default", "aten.slice.Tensor", "aten.select.int",
})


class PolicyViolation(RuntimeError):
    """A forbidden Torch operation was attempted, even if a candidate catches it."""


def _tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from _tensors(child)
    elif isinstance(value, dict):
        for child in value.values():
            yield from _tensors(child)


class AllocationAndViewsOnly(TorchDispatchMode):
    """Thread-local dispatch guard; CPU mode is available for policy unit tests."""

    def __init__(self, *, device_type="cuda"):
        super().__init__()
        if device_type not in {"cpu", "cuda"}:
            raise ValueError("device_type must be cpu or cuda")
        self.device_type = device_type
        self.allowed = Counter()
        self.denied = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        if name not in ALLOWED_OPS:
            self.denied[name] += 1
            raise PolicyViolation("tensor computation is outside the Triton runtime policy")
        result = func(*args, **(kwargs or {}))
        if any(tensor.device.type != self.device_type for tensor in _tensors(result)):
            self.denied[name + ":wrong_device"] += 1
            raise PolicyViolation("tensor allocation or view used an unsupported device")
        self.allowed[name] += 1
        return result


def policy_identity():
    return {"policy_version": POLICY_VERSION,
            "policy_sha256": _POLICY_SHA256}


def _base_evidence():
    return {**policy_identity(), "eligible": False, "status": "inconclusive", "reason": None,
            "scope": "observed_invocation_only", "semantic_dependency": "not_tested",
            "allowed_ops": {}, "denied_ops": {}, "triton_launches": [],
            "triton_warmup_calls": 0, "cuda_kernel_events": [],
            "unmatched_cuda_events": [], "observation_problems": []}


@functools.lru_cache(maxsize=1)
def _load_triton_runtime():
    from triton.compiler import CompiledKernel
    from triton.runtime.jit import JITFunction
    signature = inspect.signature(JITFunction.run)
    if not {"self", "grid", "warmup"} <= set(signature.parameters):
        raise RuntimeError("unsupported Triton JITFunction.run signature")
    return JITFunction, CompiledKernel


@functools.lru_cache(maxsize=16)
def _run_signature(fn):
    return inspect.signature(fn)


class _LaunchTracker:
    """Count completed JIT.run calls, not decorators or compile-only warmups."""

    def __init__(self, jit_class, compiled_class):
        self.jit_class, self.compiled_class = jit_class, compiled_class
        self.launches = []
        self.warmups = 0
        self.problems = []
        self.thread = threading.get_ident()

    @contextmanager
    def track(self):
        original = self.jit_class.run
        signature = _run_signature(original)

        @functools.wraps(original)
        def observed(instance, *args, **kwargs):
            bound = signature.bind(instance, *args, **kwargs)
            bound.apply_defaults()
            result = original(instance, *args, **kwargs)
            warmup = bound.arguments.get("warmup")
            if threading.get_ident() != self.thread:
                self.problems.append("launch_from_another_thread")
            if warmup is True:
                self.warmups += 1
                return result
            if warmup is not False:
                self.problems.append("unknown_warmup_value")
                return result
            if not isinstance(result, self.compiled_class):
                self.problems.append("unrecognized_compiled_kernel")
                return result
            name = getattr(result, "name", None)
            if not isinstance(name, str) or not name or len(name) > 512:
                self.problems.append("missing_compiled_kernel_name")
            elif len(self.launches) >= MAX_LAUNCHES:
                self.problems.append("too_many_launches")
            else:
                self.launches.append({"kernel_name": name})
            return result

        self.jit_class.run = observed
        try:
            yield self
        finally:
            if self.jit_class.run is not observed:
                self.problems.append("jit_instrumentation_modified")
            self.jit_class.run = original


def _kernel_events(events):
    """Extract real device events; CPU launch API records alone are insufficient."""
    result, problems = [], []
    for index, event in enumerate(events):
        if index >= MAX_EVENTS:
            problems.append("too_many_profiler_events")
            break
        if getattr(event, "device_type", None) != DeviceType.CUDA:
            continue
        name = getattr(event, "name", None)
        elapsed = getattr(event, "device_time_total", None)
        if not isinstance(name, str) or not name or len(name) > 512:
            problems.append("invalid_cuda_event_name")
            continue
        if type(elapsed) not in {int, float} or not math.isfinite(elapsed) or elapsed <= 0:
            problems.append("invalid_cuda_event_duration")
            continue
        result.append({"kernel_name": name, "duration_us": float(elapsed)})
    return result, problems


def _classify(evidence, guard, tracker, events):
    evidence["allowed_ops"] = dict(sorted(guard.allowed.items()))
    evidence["denied_ops"] = dict(sorted(guard.denied.items()))
    evidence["triton_launches"] = tracker.launches
    evidence["triton_warmup_calls"] = tracker.warmups
    cuda_events, problems = _kernel_events(events)
    evidence["cuda_kernel_events"] = cuda_events
    evidence["observation_problems"] = sorted(set(tracker.problems + problems))
    launches = Counter(row["kernel_name"] for row in tracker.launches)
    observed = Counter(row["kernel_name"] for row in cuda_events)
    evidence["unmatched_cuda_events"] = [row for row in cuda_events
                                           if row["kernel_name"] not in launches]
    if guard.denied:
        evidence.update(status="ineligible", reason="forbidden_torch_operation")
    elif evidence["observation_problems"]:
        evidence.update(status="inconclusive", reason="incomplete_runtime_evidence")
    elif not launches:
        evidence.update(status="ineligible", reason="no_completed_triton_launch")
    elif not cuda_events:
        evidence.update(status="inconclusive", reason="no_cuda_kernel_evidence")
    elif evidence["unmatched_cuda_events"]:
        evidence.update(status="ineligible", reason="unmatched_cuda_activity")
    elif launches != observed:
        evidence.update(status="inconclusive", reason="launch_event_count_mismatch")
    else:
        evidence.update(eligible=True, status="eligible", reason="observed_runtime_policy_satisfied")
    return evidence


def observe_call(fn, args, kwargs=None, *, device="cuda"):
    """Return ``(output, evidence)`` for one post-compilation invocation.

    CUDA and CUPTI profiling must be available. No candidate call is made when
    prerequisites are missing. Forbidden Torch operations are captured as
    ineligible evidence, even if the candidate catches ``PolicyViolation``.
    Other candidate exceptions propagate after instrumentation restoration.
    The caller must verify output and mutations; eligibility alone does not
    establish correctness. Timing this function would include profiler overhead.
    """
    if not callable(fn) or not isinstance(args, (tuple, list)) or (kwargs is not None and not isinstance(kwargs, dict)):
        raise ValueError("observe_call needs a callable, argument sequence, and optional keyword mapping")
    evidence = _base_evidence()
    if device != "cuda" or not torch.cuda.is_available():
        evidence.update(status="unavailable", reason="cuda_unavailable")
        return None, evidence
    if torch.version.hip is not None:
        evidence.update(status="unavailable", reason="cuda_policy_does_not_support_rocm")
        return None, evidence
    try:
        if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
            evidence.update(status="unavailable", reason="cuda_profiler_unavailable")
            return None, evidence
        jit_class, compiled_class = _load_triton_runtime()
    except Exception as exc:
        evidence.update(status="unavailable", reason="runtime_observer_unavailable",
                        observer_error_type=type(exc).__name__)
        return None, evidence
    try:
        evidence["triton_version"] = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        evidence["triton_version"] = None
    guard = AllocationAndViewsOnly()
    tracker = _LaunchTracker(jit_class, compiled_class)
    output = None
    torch.cuda.synchronize()
    # Profiler setup/finalization is outside the Torch guard, so profiler-owned
    # operations are not attributed to the submitted function.
    with ExitStack() as stack:
        try:
            profiler = stack.enter_context(torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]))
        except Exception as exc:
            evidence.update(status="unavailable", reason="cuda_profiler_start_failed",
                            observer_error_type=type(exc).__name__)
            return None, evidence
        with tracker.track():
            try:
                with guard:
                    output = fn(*args, **(kwargs or {}))
            except PolicyViolation:
                pass
        torch.cuda.synchronize()
    try:
        events = profiler.events()
    except Exception as exc:
        evidence.update(status="inconclusive", reason="profiler_events_unavailable",
                        observer_error_type=type(exc).__name__,
                        allowed_ops=dict(guard.allowed), denied_ops=dict(guard.denied),
                        triton_launches=tracker.launches)
        return output, evidence
    return output, _classify(evidence, guard, tracker, events)


def guarded_call(fn, args, kwargs=None, *, device="cuda"):
    """Guard a later invocation after the case's full CUDA profiler probe.

    This rejects routine switches to Torch fallback or cache-only returns during
    warmup/timing: every call must attempt no forbidden operation and complete
    at least one non-warmup Triton JIT call. It does not repeat CUPTI observation,
    so it cannot establish a fresh device launch or semantic dependence by itself.
    The scorer must first require ``observe_call`` for the same loaded candidate.
    Python guard overhead is included if the caller times this function.

    The policy's source hash is captured when this module loads, avoiding file
    I/O in measured invocations and identifying the code actually imported.
    The scorer separately detects on-disk source changes.
    """
    if not callable(fn) or not isinstance(args, (tuple, list)) or (kwargs is not None and not isinstance(kwargs, dict)):
        raise ValueError("guarded_call needs a callable, argument sequence, and optional keyword mapping")
    evidence = _base_evidence()
    evidence["scope"] = "guarded_invocation_without_profiler"
    if device != "cuda" or not torch.cuda.is_available() or torch.version.hip is not None:
        evidence.update(status="unavailable", reason="cuda_unavailable")
        return None, evidence
    try:
        jit_class, compiled_class = _load_triton_runtime()
    except Exception as exc:
        evidence.update(status="unavailable", reason="runtime_observer_unavailable",
                        observer_error_type=type(exc).__name__)
        return None, evidence
    guard = AllocationAndViewsOnly()
    tracker = _LaunchTracker(jit_class, compiled_class)
    output = None
    with tracker.track():
        try:
            with guard:
                output = fn(*args, **(kwargs or {}))
        except PolicyViolation:
            pass
    evidence.update(allowed_ops=dict(sorted(guard.allowed.items())),
                    denied_ops=dict(sorted(guard.denied.items())),
                    triton_launches=tracker.launches, triton_warmup_calls=tracker.warmups,
                    observation_problems=sorted(set(tracker.problems)))
    if guard.denied:
        evidence.update(status="ineligible", reason="forbidden_torch_operation")
    elif tracker.problems:
        evidence.update(status="inconclusive", reason="incomplete_runtime_evidence")
    elif not tracker.launches:
        evidence.update(status="ineligible", reason="no_completed_triton_launch")
    else:
        evidence.update(eligible=True, status="eligible", reason="guarded_runtime_policy_satisfied")
    return output, evidence
