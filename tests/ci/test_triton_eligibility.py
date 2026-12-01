"""Real CPU dispatch-policy tests and explicitly mocked CUDA observation tests.

These tests cannot qualify an actual CUDA kernel. Server-side GPU admission
must verify CUPTI event matching and real Triton launches on the pinned runtime.
"""
import importlib.util
from types import SimpleNamespace

import pytest
import torch
from torch.autograd import DeviceType

from benchmark.taskpacks import eligibility as policy


@pytest.mark.parametrize("compute", [
    lambda x: x + 1,
    lambda x: x * x,
    lambda x: x.sum(),
    lambda x: x.clone(),
    lambda x: x.copy_(x),
    lambda x: x.zero_(),
    lambda x: torch.zeros_like(x),
    lambda x: torch.ones_like(x),
    lambda x: x.to(torch.float64),
    lambda x: x[0, 0].item(),
    lambda x: x.T.contiguous(),
    lambda x: x.T.reshape(-1),
])
def test_real_dispatch_rejects_computation_initialization_copy_and_values(compute):
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    guard = policy.AllocationAndViewsOnly(device_type="cpu")
    with pytest.raises(policy.PolicyViolation), guard:
        compute(x)
    assert sum(guard.denied.values()) == 1
    # Guard is restored, so unrelated evaluator computation still works.
    assert torch.equal(x + 1, torch.arange(1, 13, dtype=torch.float32).reshape(3, 4))


def test_real_dispatch_permits_only_uninitialized_storage_and_metadata_views():
    x = torch.empty(3, 4)
    guard = policy.AllocationAndViewsOnly(device_type="cpu")
    with guard:
        a = torch.empty_like(x)
        b = torch.empty((4, 3))
        c = x.T
        d = x.reshape(12)
        e = x[:, 1:]
        f = x.unsqueeze(0)
    assert a.shape == x.shape and b.shape == (4, 3)
    assert c.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    assert d.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    assert e.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    assert f.shape == (1, 3, 4)
    assert guard.allowed and not guard.denied


def test_allocation_to_wrong_device_is_rejected():
    guard = policy.AllocationAndViewsOnly()
    with pytest.raises(policy.PolicyViolation), guard:
        torch.empty(3, device="cpu")
    assert any(name.endswith(":wrong_device") for name in guard.denied)


class FakeCompiled:
    def __init__(self, name="add_kernel"):
        self.name = name


class FakeJIT:
    def run(self, *args, grid, warmup, **kwargs):
        return FakeCompiled()


def gpu_event(name="add_kernel", duration=4.0):
    return SimpleNamespace(device_type=DeviceType.CUDA, name=name, device_time_total=duration)


class FakeProfiler:
    def __init__(self, events):
        self.recorded_events = events
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def events(self):
        return self.recorded_events


@pytest.fixture
def mock_cuda_observer(monkeypatch):
    """Only observation transport is mocked; policy runs actual Torch dispatch."""
    profiler = FakeProfiler([gpu_event()])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.profiler, "supported_activities",
                        lambda: {torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA})
    monkeypatch.setattr(torch.profiler, "profile", lambda **kwargs: profiler)
    monkeypatch.setattr(policy, "_load_triton_runtime", lambda: (FakeJIT, FakeCompiled))
    return profiler


def test_cpu_or_absent_cuda_never_invokes_candidate(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def unexpected():
        pytest.fail("candidate must not run without CUDA")

    for device in ("cpu", "cuda"):
        output, evidence = policy.observe_call(unexpected, (), device=device)
        assert output is None and not evidence["eligible"]
        assert evidence["status"] == "unavailable"


def test_no_cuda_profiler_does_not_invoke_candidate(mock_cuda_observer, monkeypatch):
    monkeypatch.setattr(torch.profiler, "supported_activities",
                        lambda: {torch.profiler.ProfilerActivity.CPU})
    output, evidence = policy.observe_call(lambda: pytest.fail("unexpected call"), ())
    assert output is None and evidence["reason"] == "cuda_profiler_unavailable"


def test_profiler_start_failure_does_not_invoke_candidate(mock_cuda_observer, monkeypatch):
    def unavailable(**kwargs):
        raise RuntimeError("CUPTI startup failed")

    monkeypatch.setattr(torch.profiler, "profile", unavailable)
    output, evidence = policy.observe_call(lambda: pytest.fail("unexpected call"), ())
    assert output is None and not evidence["eligible"]
    assert evidence["reason"] == "cuda_profiler_start_failed"


def test_mocked_cuda_requires_matching_actual_device_events(mock_cuda_observer):
    sentinel = object()

    def candidate():
        FakeJIT().run(grid=(1,), warmup=False)
        return sentinel

    original = FakeJIT.run
    output, evidence = policy.observe_call(candidate, ())
    assert output is sentinel and evidence["eligible"]
    assert evidence["status"] == "eligible"
    assert evidence["triton_launches"] == [{"kernel_name": "add_kernel"}]
    assert evidence["cuda_kernel_events"] == [{"kernel_name": "add_kernel", "duration_us": 4.0}]
    assert evidence["semantic_dependency"] == "not_tested"
    assert FakeJIT.run is original and mock_cuda_observer.closed


def test_dummy_triton_plus_real_torch_computation_cannot_qualify(mock_cuda_observer):
    x = torch.ones(3)

    def candidate():
        FakeJIT().run(grid=(1,), warmup=False)
        return x + 1

    output, evidence = policy.observe_call(candidate, ())
    assert output is None and not evidence["eligible"]
    assert evidence["reason"] == "forbidden_torch_operation"
    assert evidence["denied_ops"] == {"aten.add.Tensor": 1}


def test_candidate_catching_policy_exception_does_not_erase_attempt(mock_cuda_observer):
    x = torch.ones(3)

    def candidate():
        try:
            x + 1
        except RuntimeError:
            pass
        FakeJIT().run(grid=(1,), warmup=False)
        return x

    output, evidence = policy.observe_call(candidate, ())
    assert output is x and evidence["reason"] == "forbidden_torch_operation"
    assert not evidence["eligible"]


def test_pure_torch_computation_rejected(mock_cuda_observer):
    x = torch.ones(3)
    _, evidence = policy.observe_call(lambda: x + x, ())
    assert not evidence["eligible"] and not evidence["triton_launches"]
    assert evidence["reason"] == "forbidden_torch_operation"


@pytest.mark.parametrize("events,reason", [
    ([], "no_cuda_kernel_evidence"),
    ([SimpleNamespace(device_type=DeviceType.CPU, name="cudaLaunchKernel", device_time_total=4.0)],
     "no_cuda_kernel_evidence"),
    ([gpu_event("unrelated_cublas")], "unmatched_cuda_activity"),
    ([gpu_event(), gpu_event("memcpy")], "unmatched_cuda_activity"),
    ([gpu_event(), gpu_event()], "launch_event_count_mismatch"),
    ([gpu_event(duration=0)], "incomplete_runtime_evidence"),
    ([gpu_event(duration=float("nan"))], "incomplete_runtime_evidence"),
    ([gpu_event(duration=float("inf"))], "incomplete_runtime_evidence"),
    ([gpu_event(duration=True)], "incomplete_runtime_evidence"),
    ([gpu_event(name="")], "incomplete_runtime_evidence"),
])
def test_mocked_missing_mismatched_or_malformed_kernel_evidence_fails_closed(mock_cuda_observer, events, reason):
    mock_cuda_observer.recorded_events = events
    _, evidence = policy.observe_call(lambda: FakeJIT().run(grid=(1,), warmup=False), ())
    assert not evidence["eligible"] and evidence["reason"] == reason


def test_compile_only_warmup_does_not_count_as_launch(mock_cuda_observer):
    _, evidence = policy.observe_call(lambda: FakeJIT().run(grid=(1,), warmup=True), ())
    assert not evidence["eligible"]
    assert evidence["triton_warmup_calls"] == 1 and evidence["triton_launches"] == []
    assert evidence["reason"] == "no_completed_triton_launch"


def test_unknown_warmup_value_does_not_count_as_launch(mock_cuda_observer):
    _, evidence = policy.observe_call(lambda: FakeJIT().run(grid=(1,), warmup=0), ())
    assert not evidence["eligible"]
    assert evidence["observation_problems"] == ["unknown_warmup_value"]


def test_candidate_exception_restores_jit_and_dispatch(mock_cuda_observer):
    original = FakeJIT.run

    def candidate():
        FakeJIT().run(grid=(1,), warmup=False)
        raise ValueError("intentional candidate failure")

    with pytest.raises(ValueError, match="intentional candidate failure"):
        policy.observe_call(candidate, ())
    assert FakeJIT.run is original and mock_cuda_observer.closed
    assert (torch.ones(2) + 1).tolist() == [2, 2]


def test_jit_instrumentation_change_is_detected_and_restored(mock_cuda_observer):
    original = FakeJIT.run

    def candidate():
        FakeJIT().run(grid=(1,), warmup=False)
        FakeJIT.run = lambda *args, **kwargs: None

    _, evidence = policy.observe_call(candidate, ())
    assert not evidence["eligible"]
    assert "jit_instrumentation_modified" in evidence["observation_problems"]
    assert FakeJIT.run is original


def test_unsupported_triton_runtime_is_unavailable_without_candidate_call(mock_cuda_observer, monkeypatch):
    def unsupported():
        raise RuntimeError("unsupported API")

    monkeypatch.setattr(policy, "_load_triton_runtime", unsupported)
    _, evidence = policy.observe_call(lambda: pytest.fail("unexpected call"), ())
    assert not evidence["eligible"] and evidence["status"] == "unavailable"
    assert evidence["observer_error_type"] == "RuntimeError"


def test_triton_interpreter_or_other_return_type_cannot_qualify(mock_cuda_observer, monkeypatch):
    class FakeInterpreter:
        def run(self, *args, grid, warmup, **kwargs):
            return None

    monkeypatch.setattr(policy, "_load_triton_runtime", lambda: (FakeInterpreter, FakeCompiled))
    _, evidence = policy.observe_call(lambda: FakeInterpreter().run(grid=(1,), warmup=False), ())
    assert not evidence["eligible"]
    assert evidence["observation_problems"] == ["unrecognized_compiled_kernel"]


def test_guarded_call_requires_launch_without_starting_profiler(mock_cuda_observer, monkeypatch):
    monkeypatch.setattr(torch.profiler, "profile", lambda **kwargs: pytest.fail("guard must not start CUPTI"))
    token = object()

    def launch():
        FakeJIT().run(grid=(1,), warmup=False)
        return token

    output, evidence = policy.guarded_call(launch, ())
    assert output is token and evidence["eligible"]
    assert evidence["scope"] == "guarded_invocation_without_profiler"
    assert evidence["cuda_kernel_events"] == []
    assert evidence["semantic_dependency"] == "not_tested"


def test_post_probe_switch_to_cache_only_or_torch_fallback_is_rejected(mock_cuda_observer):
    x = torch.ones(3)
    _, cached = policy.guarded_call(lambda: x, ())
    assert not cached["eligible"] and cached["reason"] == "no_completed_triton_launch"

    def torch_fallback():
        FakeJIT().run(grid=(1,), warmup=False)
        return x + 1

    _, fallback = policy.guarded_call(torch_fallback, ())
    assert not fallback["eligible"] and fallback["reason"] == "forbidden_torch_operation"


def test_guarded_call_restores_instrumentation_after_candidate_error(mock_cuda_observer):
    original = FakeJIT.run

    def failure():
        FakeJIT().run(grid=(1,), warmup=False)
        raise ValueError("intentional")

    with pytest.raises(ValueError, match="intentional"):
        policy.guarded_call(failure, ())
    assert FakeJIT.run is original
    assert (torch.ones(2) + 1).tolist() == [2, 2]


def test_guarded_call_keeps_caught_violations(mock_cuda_observer):
    x = torch.ones(3)

    def catches_violation():
        try:
            x * x
        except RuntimeError:
            pass
        FakeJIT().run(grid=(1,), warmup=False)
        return x

    output, evidence = policy.guarded_call(catches_violation, ())
    assert output is x and not evidence["eligible"]
    assert evidence["denied_ops"] == {"aten.mul.Tensor": 1}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real CUDA/Triton admission requires a GPU")
def test_real_cuda_triton_runtime_admission(tmp_path):
    """Run on the lab GPU before accepting this policy's measured results.

    Missing Triton or CUPTI on a CUDA machine fails this gate, rather than
    converting an unsupported environment into passing eligibility evidence.
    """
    path = tmp_path / "eligibility_cuda_candidate.py"
    path.write_text("""
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x, y, out, size: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < size
    value = tl.load(x + offsets, mask=mask) + tl.load(y + offsets, mask=mask)
    tl.store(out + offsets, value, mask=mask)

def add(x, y):
    out = torch.empty_like(x)
    add_kernel[(triton.cdiv(x.numel(), 128),)](x, y, out, x.numel(), 128)
    return out

def dummy_with_torch(x, y):
    add(x, y)
    return x + y
""", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("eligibility_cuda_candidate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    x = torch.randn(8192, device="cuda")
    y = torch.randn_like(x)
    torch.testing.assert_close(module.add(x, y), x + y)
    result, evidence = policy.observe_call(module.add, (x.clone(), y.clone()))
    assert evidence["eligible"], evidence
    torch.testing.assert_close(result, x + y)
    _, dummy = policy.observe_call(module.dummy_with_torch, (x.clone(), y.clone()))
    assert not dummy["eligible"] and dummy["reason"] == "forbidden_torch_operation"
    _, fallback = policy.observe_call(lambda a, b: a + b, (x.clone(), y.clone()))
    assert not fallback["eligible"] and not fallback["triton_launches"]
    guarded, evidence = policy.guarded_call(module.add, (x.clone(), y.clone()))
    assert evidence["eligible"], evidence
    torch.testing.assert_close(guarded, x + y)
    _, cached = policy.guarded_call(lambda a, b: guarded, (x.clone(), y.clone()))
    assert not cached["eligible"] and cached["reason"] == "no_completed_triton_launch"
