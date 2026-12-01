"""Scorer control-flow tests use CPU tensors and explicit fake CUDA events.

These tests do not qualify CUDA timing, CUPTI integration, or any Triton kernel.
"""
import copy
import math

import pytest
import torch

from benchmark.taskpacks import core, scoring


GOOD_ADD = "def triton_add(a, b):\n    return a + b\n"
SMALL_SETTINGS = {"warmup_iterations": 1, "measured_iterations": 5, "max_relative_iqr": 0.25}


@pytest.fixture
def task():
    task = core.load_task(core.load_pack(), "add")
    task["cases"] = task["cases"][:1]
    return task


@pytest.fixture
def fake_cuda(monkeypatch):
    state = {"samples": iter([1.0] * 10000), "synchronizations": 0, "records": 0,
             "event_order": [], "event_count": 0}

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing is True
            self.index = state["event_count"]
            state["event_count"] += 1

        def record(self):
            state["records"] += 1
            state["event_order"].append(f"event_{self.index}_record")

        def synchronize(self):
            state["event_order"].append(f"event_{self.index}_synchronize")

        def elapsed_time(self, other):
            return next(state["samples"])

    def synchronize():
        state["synchronizations"] += 1
        state["event_order"].append("device_synchronize")

    original_reference_case = core._reference_case
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(core, "_reference_case", lambda t, c, ref, device, limit:
                        original_reference_case(t, c, ref, "cpu", limit))
    monkeypatch.setattr(scoring.eligibility, "observe_call", lambda fn, args, kwargs, **unused:
                        (fn(*args, **kwargs), {"eligible": True, "status": "eligible", "scope": "mock_only"}))
    monkeypatch.setattr(scoring.eligibility, "guarded_call", lambda fn, args, kwargs, **unused:
                        (fn(*args, **kwargs), {"eligible": True, "status": "eligible", "scope": "mock_only"}), raising=False)
    return state


def run_inline(task, candidate=GOOD_ADD, oracle=GOOD_ADD, settings=SMALL_SETTINGS):
    return scoring._profile_inline(task, candidate, oracle, scoring.normalize_settings(settings), 8_388_608)


@pytest.mark.parametrize("settings", [
    {"warmup_iterations": 0}, {"warmup_iterations": True}, {"warmup_iterations": 101},
    {"measured_iterations": 4}, {"measured_iterations": 201}, {"measured_iterations": 5.0},
    {"max_relative_iqr": math.nan}, {"max_relative_iqr": math.inf},
    {"max_relative_iqr": -1}, {"max_relative_iqr": True}, {"max_relative_iqr": 1.1},
    {"rep": 100}, [],
])
def test_invalid_or_unbounded_settings_rejected(settings):
    with pytest.raises(core.PackError):
        scoring.normalize_settings(settings)


def test_settings_are_copied_and_work_is_reserved_before_attempt():
    settings = scoring.normalize_settings(SMALL_SETTINGS)
    settings["warmup_iterations"] = 10
    assert SMALL_SETTINGS["warmup_iterations"] == 1
    reservation = scoring.work_reservation(4, SMALL_SETTINGS)
    assert reservation["reference_calls"] == 8
    assert reservation["correctness_candidate_calls"] == 8
    assert reservation["eligibility_candidate_calls"] == 4
    assert reservation["measured_candidate_calls"] == 20
    assert reservation["candidate_output_checks"] == 36
    assert reservation["oracle_output_checks"] == 32


def test_no_cuda_returns_unqualified_metadata_without_invoking_source(task, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    source = "raise AssertionError('must not execute source')\n"
    result = scoring.profile_candidate(task, source, source, protocol_version="test-v1", settings=SMALL_SETTINGS)
    assert result["status"] == "blocked_no_cuda"
    assert result["candidate_correctness"] is None
    assert result["qualified"] is False and result["speedup_vs_oracle"] is None
    assert result["leaderboard_ready"] is False and result["scored_submission"] is False
    assert result["candidate_sha256"] == core.code_sha256(source)
    assert result["oracle_sha256"] == core.code_sha256(source)
    assert result["case_count"] == 1 and result["cases"] == []
    assert all(value == 0 for value in result["work"].values())
    assert result["scorer_sha256"] == scoring.source_fingerprints()["scorer_sha256"]


@pytest.mark.parametrize("kwargs", [
    {"device": "cpu"}, {"timeout": 0}, {"timeout": float("nan")},
    {"timeout": 3601}, {"timeout": True}, {"max_input_elements": 0},
    {"max_input_elements": True}, {"redact_env": "TOKEN"},
])
def test_invalid_configuration_is_not_silently_coerced(task, kwargs):
    with pytest.raises(core.PackError):
        scoring.profile_candidate(task, GOOD_ADD, GOOD_ADD, protocol_version="test-v1", **kwargs)


def test_finite_sample_summaries_keep_raw_values_and_detect_noise():
    stable = scoring.summarize_samples([1, 1.1, 1.05, 0.95, 1], 0.25)
    assert stable["median_ms"] == 1
    assert stable["stable"] is True
    unstable = scoring.summarize_samples([1, 1, 1, 4, 8], 0.25)
    assert unstable["stable"] is False and unstable["relative_iqr"] == 3
    for samples in ([1] * 4, [1, 1, 0, 1, 1], [1, 1, math.nan, 1, 1]):
        with pytest.raises(ValueError):
            scoring.summarize_samples(samples, 0.25)


def test_all_calls_checked_order_paired_and_work_exact(task, fake_cuda):
    # Candidate is always 1 ms and oracle 2 ms; odd pairs reverse execution order.
    fake_cuda["samples"] = iter([1, 2, 2, 1, 1, 2, 2, 1, 1, 2])
    result = run_inline(task)
    assert result["status"] == "profiled", result
    assert result["qualified"] is True
    assert result["candidate_correctness"] is True
    assert result["speedup_vs_oracle"] == 2
    assert result["scored_submission"] is False
    assert result["cases"][0]["candidate_timing"]["samples_ms"] == [1] * 5
    assert result["cases"][0]["oracle_timing"]["samples_ms"] == [2] * 5
    assert {key: result["work"][key] for key in scoring.COUNT_FIELDS} == scoring.work_reservation(1, SMALL_SETTINGS)
    assert result["work"]["sampled_gpu_ms"] == 15
    guarded = result["cases"][0]["guarded_invocations"]
    assert [row["phase"] for row in guarded] == ["warmup"] + ["measured"] * 5 + ["correctness"]
    assert [row["invocation_index"] for row in guarded] == list(range(7))


def test_start_marker_completes_before_source_can_launch_another_stream(task, fake_cuda):
    args, kwargs = core.materialize_case(task["cases"][0], "cpu")
    expected = core._observables(args[0] + args[1], args, task)
    def source(a, b):
        fake_cuda["event_order"].append("source_invocation")
        return a + b
    events = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    scoring._checked_call(source, args, kwargs, expected, task, role="oracle", phase="measured",
                          work=scoring._empty_work(), events=events,
                          execution_state=scoring._execution_state())
    assert fake_cuda["event_order"] == [
        "device_synchronize", "event_0_record", "event_0_synchronize",
        "source_invocation", "device_synchronize", "event_1_record", "device_synchronize",
    ]


def test_candidate_wrong_only_during_timed_call_is_rejected(task, fake_cuda):
    code = """
import torch
calls = 0
def triton_add(a, b):
    global calls
    calls += 1
    return torch.zeros_like(a) if calls == 4 else a + b
"""
    result = run_inline(task, candidate=code)
    assert result["status"] == "candidate_incorrect"
    assert result["candidate_correctness"] is False
    assert result["speedup_vs_oracle"] is None
    assert result["cases"][0]["failed_phase"] == "measured"
    assert result["work"]["measured_candidate_calls"] == 1
    assert result["work"]["sampled_gpu_ms"] == 1


def test_wrong_oracle_never_creates_speedup(task, fake_cuda):
    result = run_inline(task, oracle="def triton_add(a,b):\n    return a\n")
    assert result["status"] == "oracle_error"
    assert result["candidate_correctness"] is None
    assert result["qualified"] is False and result["speedup_vs_oracle"] is None
    assert result["work"]["measured_candidate_calls"] == 0


def test_readonly_mutation_is_checked_for_timed_calls(task, fake_cuda):
    code = """
calls = 0
def triton_add(a, b):
    global calls
    calls += 1
    out = a + b
    if calls == 4:
        a.zero_()
    return out
"""
    result = run_inline(task, candidate=code)
    assert result["status"] == "candidate_incorrect"
    assert result["cases"][0]["mismatches"][0]["reason"] == "modified_readonly_input"


def test_every_inplace_invocation_gets_fresh_inputs(fake_cuda):
    task = core.load_task(core.load_pack(), "adam_update")
    task["cases"] = task["cases"][:1]
    source = "from benchmark.taskpacks.references import torch_adam_update as triton_adam_update\n"
    result = run_inline(task, candidate=source, oracle=source)
    assert result["status"] == "profiled", result
    assert result["candidate_correctness"] is True
    assert result["work"]["candidate_output_checks"] == 9


def test_ineligible_candidate_stops_before_warmup(task, fake_cuda, monkeypatch):
    def reject(fn, args, kwargs, **unused):
        return fn(*args, **kwargs), {"eligible": False, "status": "ineligible", "reason": "no_triton"}
    monkeypatch.setattr(scoring.eligibility, "observe_call", reject)
    result = run_inline(task)
    assert result["status"] == "ineligible" and result["qualified"] is False
    assert result["candidate_correctness"] is None
    assert result["work"]["eligibility_candidate_calls"] == 1
    assert result["work"]["warmup_candidate_calls"] == 0


def test_unavailable_profiler_does_not_claim_a_candidate_call(task, fake_cuda, monkeypatch):
    monkeypatch.setattr(scoring.eligibility, "observe_call", lambda *a, **k:
                        (None, {"eligible": False, "status": "unavailable"}))
    result = run_inline(task)
    assert result["qualified"] is False
    assert result["status"] == "eligibility_error"
    assert result["work"]["eligibility_candidate_calls"] == 0


def test_candidate_failure_inside_eligibility_is_explicit(task, fake_cuda):
    code = """
calls = 0
def triton_add(a, b):
    global calls
    calls += 1
    if calls == 2:
        raise RuntimeError('error detail not logged')
    return a+b
"""
    result = run_inline(task, candidate=code)
    assert result["status"] == "candidate_error", result
    assert result["candidate_correctness"] is False
    assert result["cases"][0]["error_type"] == "RuntimeError"
    assert "error detail" not in str(result)


def test_post_probe_runtime_violation_does_not_receive_a_timing_score(task, fake_cuda, monkeypatch):
    guarded = []
    def changing_policy(fn, args, kwargs, **unused):
        output = fn(*args, **kwargs)
        guarded.append(True)
        if len(guarded) == 2:
            return output, {"eligible": False, "status": "ineligible", "reason": "forbidden_torch_operation"}
        return output, {"eligible": True, "status": "eligible"}
    monkeypatch.setattr(scoring.eligibility, "guarded_call", changing_policy)
    result = run_inline(task)
    assert result["status"] == "ineligible"
    assert result["qualified"] is False and result["speedup_vs_oracle"] is None
    assert result["cases"][0]["failed_phase"] == "measured"
    assert result["cases"][0]["guarded_invocations"][-1]["evidence"]["reason"] == "forbidden_torch_operation"


def test_post_probe_infrastructure_failure_is_not_candidate_ineligibility(task, fake_cuda, monkeypatch):
    monkeypatch.setattr(scoring.eligibility, "guarded_call", lambda *a, **k:
                        (None, {"eligible": False, "status": "unavailable", "reason": "runtime_missing"}))
    result = run_inline(task)
    assert result["status"] == "eligibility_error"
    assert result["candidate_correctness"] is None
    assert result["work"]["warmup_candidate_calls"] == 0


def test_timing_noise_has_no_aggregate_or_case_score(task, fake_cuda):
    # Alternating pairs preserve candidate sample order 1,1,1,4,8.
    fake_cuda["samples"] = iter([1, 1, 1, 1, 1, 1, 1, 4, 8, 1])
    result = run_inline(task)
    assert result["status"] == "timing_unstable", result
    assert result["candidate_correctness"] is True
    assert result["qualified"] is False and result["speedup_vs_oracle"] is None
    assert result["cases"][0]["speedup_vs_oracle"] is None


@pytest.mark.parametrize("elapsed", [0, -1, math.inf, math.nan])
def test_invalid_elapsed_time_never_counts_as_zero_cost(task, fake_cuda, elapsed):
    fake_cuda["samples"] = iter([elapsed])
    result = run_inline(task)
    assert result["status"] == "timing_error"
    assert result["qualified"] is False and result["speedup_vs_oracle"] is None


def test_bad_reference_is_evaluator_failure_and_actual_calls_are_counted(task, fake_cuda, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("broken reference")
    monkeypatch.setattr(core, "load_reference", lambda task: broken)
    result = run_inline(task)
    assert result["status"] == "reference_error"
    assert result["candidate_correctness"] is None
    assert result["work"]["reference_calls"] == 1
    assert result["work"]["correctness_candidate_calls"] == 0


def test_later_case_failure_suppresses_previously_measured_score(task, fake_cuda):
    task["cases"].append(copy.deepcopy(task["cases"][0]))
    task["cases"][1]["id"] = "second"
    code = """
calls = 0
def triton_add(a,b):
    global calls
    calls += 1
    return a if calls > 9 else a+b
"""
    result = run_inline(task, candidate=code)
    assert result["cases"][0]["status"] == "profiled"
    assert result["status"] == "candidate_incorrect"
    assert result["qualified"] is False and result["speedup_vs_oracle"] is None


@pytest.mark.parametrize("role,phase", [("candidate", "import"), ("candidate", "runtime"), ("oracle", "import")])
def test_source_precision_changes_cannot_contaminate_reference_or_later_calls(task, fake_cuda, role, phase):
    before = scoring._precision()
    other = "medium" if before["float32_matmul_precision"] == "highest" else "highest"
    change = f"torch.set_float32_matmul_precision({other!r})"
    if phase == "import":
        bad = f"import torch\n{change}\ndef triton_add(a,b):\n    return a+b\n"
    else:
        bad = f"import torch\ndef triton_add(a,b):\n    {change}\n    return a+b\n"
    try:
        report = run_inline(task, candidate=bad if role == "candidate" else GOOD_ADD,
                            oracle=bad if role == "oracle" else GOOD_ADD)
    finally:
        torch.set_float32_matmul_precision(before["float32_matmul_precision"])
        torch.backends.cuda.matmul.allow_tf32 = before["cuda_matmul_allow_tf32"]
        torch.backends.cudnn.allow_tf32 = before["cudnn_allow_tf32"]
    assert report["status"] == ("ineligible" if role == "candidate" else "oracle_error")
    assert report["qualified"] is False and report["speedup_vs_oracle"] is None
    assert report["candidate_correctness"] is None
    if phase == "import":
        assert report["work"]["reference_calls"] == 0
    else:
        assert report["work"]["correctness_candidate_calls"] == 1
        assert report["work"]["correctness_oracle_calls"] == 0


@pytest.mark.parametrize("phase", ["import", "runtime"])
def test_candidate_cannot_move_profiling_to_an_unreported_cuda_device(task, fake_cuda, monkeypatch, phase):
    current = {"device": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current["device"])
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: current.update(device=device))
    if phase == "import":
        source = "import torch\ntorch.cuda.set_device(1)\ndef triton_add(a,b):\n    return a+b\n"
    else:
        source = "import torch\ndef triton_add(a,b):\n    torch.cuda.set_device(1)\n    return a+b\n"
    result = run_inline(task, candidate=source)
    assert result["status"] == "ineligible"
    assert result["candidate_correctness"] is None
    assert result["qualified"] is False
    assert result["work"]["correctness_oracle_calls"] == 0


def test_candidate_default_dtype_change_is_rejected_before_input_generation(task, fake_cuda):
    previous = torch.get_default_dtype()
    other = "float64" if previous != torch.float64 else "float32"
    source = f"import torch\ntorch.set_default_dtype(torch.{other})\ndef triton_add(a,b):\n    return a+b\n"
    try:
        result = run_inline(task, candidate=source)
    finally:
        torch.set_default_dtype(previous)
    assert result["status"] == "ineligible"
    assert result["candidate_correctness"] is None
    assert result["work"]["reference_calls"] == 0


def test_candidate_default_device_change_is_rejected_before_input_generation(task, fake_cuda, monkeypatch):
    current = {"device": "cpu"}
    monkeypatch.setattr(torch, "get_default_device", lambda: torch.device(current["device"]))
    monkeypatch.setattr(torch, "set_default_device", lambda device: current.update(device=device))
    source = "import torch\ntorch.set_default_device('cuda')\ndef triton_add(a,b):\n    return a+b\n"
    result = run_inline(task, candidate=source)
    assert result["status"] == "ineligible"
    assert result["candidate_correctness"] is None
    assert result["work"]["reference_calls"] == 0


def test_worker_deadline_returns_unknown_counts_and_terminates(task, monkeypatch):
    calls = []
    class Connection:
        def poll(self, timeout):
            assert 0 <= timeout <= 120
            return False
        def close(self):
            calls.append("close")
    class Process:
        def __init__(self, **kwargs):
            self.running = True
        def start(self):
            calls.append("start")
        def join(self, timeout=None):
            calls.append("join")
        def is_alive(self):
            return self.running
        def terminate(self):
            calls.append("terminate")
        def kill(self):
            self.running = False
            calls.append("kill")
    class Context:
        def Pipe(self, duplex):
            assert duplex is False
            return Connection(), Connection()
    Context.Process = Process
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(scoring.multiprocessing, "get_context", lambda method: Context())
    result = scoring.profile_candidate(task, GOOD_ADD, GOOD_ADD, protocol_version="test-v1")
    assert result["status"] == "timeout"
    assert all(value is None for value in result["work"].values())
    assert result["candidate_correctness"] is None
    assert "terminate" in calls and "kill" in calls


_ADMISSION_ADD_SOURCE = """
import torch
import triton
import triton.language as tl

@triton.jit
def _profile_add_kernel(A, B, OUT, N: tl.constexpr, BLOCK: tl.constexpr):
    indices = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(A + indices, indices < N, other=0) + tl.load(B + indices, indices < N, other=0)
    tl.store(OUT + indices, values, indices < N)

def triton_add(a, b):
    out = torch.empty_like(a)
    _profile_add_kernel[(triton.cdiv(a.numel(), 256),)](a, b, out, a.numel(), 256)
    return out
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real CUDA scorer admission requires a GPU")
def test_real_cuda_profile_admission(task):
    # Real runtime/CUPTI admission, not a substitute for large-shape experiments.
    # Once CUDA is present, missing Triton/CUPTI or mismatched launch evidence
    # must fail this test rather than silently skip it.
    source = _ADMISSION_ADD_SOURCE
    report = scoring.profile_candidate(task, source, source, protocol_version="cuda-admission-v1",
                                       settings={"max_relative_iqr": 1.0}, timeout=120)
    # Timing stability is gated separately (test_real_cuda_profile_timing_qualification):
    # on a CPU-saturated shared host the synchronized interval includes host
    # scheduling gaps. Correctness, eligibility, and finite samples stay required,
    # and an unstable result must withhold every speedup.
    assert report["status"] in {"profiled", "timing_unstable"}, report
    assert report["candidate_correctness"] is True
    assert report["triton_eligibility"] == "eligible_under_runtime_policy_v1"
    row = report["cases"][0]
    for role in ("candidate", "oracle"):
        samples = row[role + "_timing"]["samples_ms"]
        assert len(samples) == report["settings"]["measured_iterations"]
        assert all(math.isfinite(value) and value > 0 for value in samples)
    if report["status"] == "profiled":
        assert report["qualified"] is True and report["speedup_vs_oracle"] > 0
    else:
        assert report["qualified"] is False and report["speedup_vs_oracle"] is None
        assert row["speedup_vs_oracle"] is None
    assert report["cases"][0]["eligibility"]["eligible"] is True
    assert report["cases"][0]["eligibility"]["cuda_kernel_events"]
    assert report["host_completion_gap_in_timing"] is True
    assert report["start_event_synchronized_before_invocation"] is True
    assert report["gpu"]["name"]
    assert report["execution_defaults"] == {"dtype": "torch.float32", "device": "cpu"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real CUDA timing gate requires a GPU")
def test_real_cuda_profile_timing_qualification(task):
    """Stable timing under the permissive smoke threshold on a controlled host.

    Fails (never skips) on a CUDA host whose synchronized timing is unstable;
    record that as environment evidence instead of loosening the threshold.
    """
    source = _ADMISSION_ADD_SOURCE
    report = scoring.profile_candidate(task, source, source, protocol_version="cuda-admission-v1",
                                       settings={"max_relative_iqr": 1.0}, timeout=120)
    assert report["status"] == "profiled" and report["qualified"] is True, report
    assert report["speedup_vs_oracle"] > 0
