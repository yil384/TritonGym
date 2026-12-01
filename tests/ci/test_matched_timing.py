"""matched_replay_v1 control-flow tests on CPU tensors with explicit fake CUDA events.

These tests do not qualify CUDA timing or any Triton kernel. The real-CUDA tests
at the end skip only without CUDA; the self-vs-self test is the protocol's key
validity check and must be run on the lab GPU before any matched claim.
"""
import copy
import json
import math
import shutil

import pytest
import torch

from benchmark.diagnostics import matched_self, timing_bias
from benchmark.experiments import profiling, report, runner
from benchmark.taskpacks import core, matched_timing, scoring
from scripts.plan_harness_experiments import build_plan
from tests.ci.test_experiment_profiling import Backend, GOOD, RUNTIME, good_report, make_session
from tests.ci.test_experiment_profiling import setup  # noqa: F401  (pytest fixture)


SMALL = {"warmup_iterations": 1, "measured_iterations": 6, "max_relative_iqr": 0.25,
         "target_interval_ms": 1.0, "max_batch_invocations": 8, "calibration_iterations": 3,
         "replay_warmup_batches": 1, "sentinel_interval": 3, "replay_memory_factor": 8,
         "calibration_refine_rounds": 0}


@pytest.fixture
def task():
    task = core.load_task(core.load_pack(), "add")
    task["cases"] = task["cases"][:1]
    return task


@pytest.fixture
def fake_cuda(monkeypatch):
    state = {"samples": iter([1.0] * 100000), "event_order": [], "event_count": 0, "guarded": 0}

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing is True
            self.index = state["event_count"]
            state["event_count"] += 1

        def record(self):
            state["event_order"].append(f"event_{self.index}_record")

        def synchronize(self):
            state["event_order"].append(f"event_{self.index}_synchronize")

        def elapsed_time(self, other):
            return next(state["samples"])

    def guarded(fn, args, kwargs, **unused):
        state["guarded"] += 1
        return fn(*args, **kwargs), {"eligible": True, "status": "eligible", "scope": "mock_only"}

    original_reference_case = core._reference_case
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: state["event_order"].append("device_synchronize"))
    monkeypatch.setattr(core, "_reference_case", lambda t, c, ref, device, limit:
                        original_reference_case(t, c, ref, "cpu", limit))
    monkeypatch.setattr(scoring.eligibility, "observe_call", lambda fn, args, kwargs, **unused:
                        (fn(*args, **kwargs), {"eligible": True, "status": "eligible", "scope": "mock_only"}))
    monkeypatch.setattr(scoring.eligibility, "guarded_call", guarded)
    return state


def settings(**changes):
    value, error = matched_timing.normalize_settings({**SMALL, **changes})
    assert error is None, error
    return value


def run_inline(task, candidate=GOOD, oracle=GOOD, config=None, max_input_elements=8_388_608):
    return matched_timing._profile_inline(task, candidate, oracle, config or settings(), max_input_elements)


def paired(candidate_ms, oracle_ms, count):
    """Interval stream in execution order: alternating candidate/oracle pair order."""
    values = []
    for sample in range(count):
        values += [candidate_ms, oracle_ms] if sample % 2 == 0 else [oracle_ms, candidate_ms]
    return values


# ---------------------------------------------------------------------------- settings and calibration


@pytest.mark.parametrize("change", [
    {"target_interval_ms": 0}, {"target_interval_ms": math.nan}, {"max_batch_invocations": 0},
    {"max_batch_invocations": 2000}, {"calibration_iterations": 2}, {"replay_warmup_batches": 0},
    {"sentinel_interval": 0}, {"replay_memory_factor": 0}, {"measured_iterations": 4},
    {"max_relative_iqr": 1.5}, {"warmup_iterations": True}, {"unknown": 1},
])
def test_invalid_matched_settings_rejected(change):
    value, error = matched_timing.normalize_settings({**SMALL, **change})
    assert value is None and isinstance(error, str)


def test_k_calibrated_from_oracle_single_call_and_capped():
    calibration, error = matched_timing.calibrate_batch(
        [0.3, 0.25, 0.2], target_interval_ms=1.0, max_batch_invocations=256, input_elements=10,
        output_elements=5, mutating=False, max_batch_elements=10_000)
    assert error is None
    assert calibration["oracle_single_call_median_ms"] == 0.25
    assert calibration["k_target"] == calibration["batch_invocations"] == 4
    assert calibration["k_reduced_for_memory"] is False
    capped, _ = matched_timing.calibrate_batch([0.001] * 3, target_interval_ms=1.0, max_batch_invocations=16,
                                               input_elements=1, output_elements=1, mutating=False,
                                               max_batch_elements=10_000)
    assert capped["batch_invocations"] == 16
    slow, _ = matched_timing.calibrate_batch([5.0] * 3, target_interval_ms=1.0, max_batch_invocations=16,
                                             input_elements=1, output_elements=1, mutating=False,
                                             max_batch_elements=10_000)
    assert slow["batch_invocations"] == 1
    for bad in ([], [0.0], [math.inf]):
        value, error = matched_timing.calibrate_batch(bad, target_interval_ms=1.0, max_batch_invocations=4,
                                                      input_elements=1, output_elements=1, mutating=False,
                                                      max_batch_elements=10)
        assert value is None and error


def test_memory_cap_reduces_k_and_is_recorded():
    # Mutating: each invocation needs its own input copy (100) plus its output (10).
    calibration, error = matched_timing.calibrate_batch(
        [0.1] * 3, target_interval_ms=1.0, max_batch_invocations=64, input_elements=100,
        output_elements=10, mutating=True, max_batch_elements=350)
    assert error is None
    assert calibration["k_target"] == 10 and calibration["k_memory_limit"] == 3
    assert calibration["batch_invocations"] == 3 and calibration["k_reduced_for_memory"] is True
    assert calibration["batch_elements"] == 330
    # Read-only tasks also get one fresh input copy per invocation, so the same budget binds.
    read_only, _ = matched_timing.calibrate_batch(
        [0.1] * 3, target_interval_ms=1.0, max_batch_invocations=64, input_elements=100,
        output_elements=10, mutating=False, max_batch_elements=350)
    assert read_only["batch_invocations"] == 3 and read_only["k_reduced_for_memory"] is True
    assert read_only["batch_elements"] == 330
    # Nothing fits beyond one invocation: K = 1 is still allowed.
    single, _ = matched_timing.calibrate_batch(
        [0.1] * 3, target_interval_ms=1.0, max_batch_invocations=64, input_elements=100,
        output_elements=10, mutating=True, max_batch_elements=1)
    assert single["batch_invocations"] == 1 and single["k_reduced_for_memory"] is True


def test_batch_summary_is_interval_over_k_with_same_stability_rule():
    summary, error = matched_timing.summarize_batches([4, 4.4, 4.2, 3.8, 4], 4, 0.25)
    assert error is None
    assert summary["interval_samples_ms"] == [4, 4.4, 4.2, 3.8, 4]
    assert summary["samples_ms"] == [1, 1.1, 1.05, 0.95, 1]
    assert summary["median_ms"] == 1 and summary["stable"] is True
    noisy, _ = matched_timing.summarize_batches([4, 4, 4, 16, 32], 4, 0.25)
    assert noisy["stable"] is False and noisy["relative_iqr"] == 3
    for samples in ([4] * 4, [4, 4, 0, 4, 4], [4, 4, math.nan, 4, 4]):
        value, error = matched_timing.summarize_batches(samples, 4, 0.25)
        assert value is None and error


# ---------------------------------------------------------------------------- the inline protocol


def test_equal_k_both_sides_metric_naming_and_exact_work(task, fake_cuda):
    # Oracle single call 0.25 ms -> K = 4. Candidate batch 2 ms, oracle batch 4 ms.
    fake_cuda["samples"] = iter([0.25] * 3 + paired(2.0, 4.0, 6))
    config = settings()
    result = run_inline(task, config=config)
    assert result["status"] == "profiled", result
    assert result["qualified"] is True and result["candidate_correctness"] is True
    assert result["sentinel_status"] == "clean" and result["qualification_status"] == "passed"
    assert "speedup_vs_oracle" not in result
    assert result[matched_timing.METRIC_NAME] == 2
    row = result["cases"][0]
    assert "speedup_vs_oracle" not in row
    assert row["calibration"]["batch_invocations"] == 4
    assert row["candidate_timing"]["batch_invocations"] == row["oracle_timing"]["batch_invocations"] == 4
    assert row["candidate_timing"]["interval_samples_ms"] == [2.0] * 6
    assert row["candidate_timing"]["samples_ms"] == [0.5] * 6
    assert row["oracle_timing"]["median_ms"] == 1.0
    assert row["sample_orders"][:2] == [["candidate", "oracle"], ["oracle", "candidate"]]
    expected = matched_timing.expected_case_work(config, 4)
    assert {key: result["work"][key] for key in matched_timing.COUNT_FIELDS} == expected
    assert result["work"]["replay_candidate_calls"] == result["work"]["replay_oracle_calls"] == 24
    assert result["work"]["sampled_gpu_ms"] == 36 and result["work"]["calibration_gpu_ms"] == 0.75
    reserved, error = matched_timing.work_reservation(1, config)
    assert error is None and all(expected[key] <= reserved[key] for key in expected)
    assert [entry["phase"] for entry in row["guarded_invocations"]] == (
        ["warmup"] + ["sentinel"] * 2 + ["correctness"])
    assert row["sentinels"] == [{"before_sample": 0, "status": "passed"}, {"before_sample": 3, "status": "passed"}]


def test_timed_batch_instrumentation_is_identical_for_both_roles(task, fake_cuda):
    args, kwargs = core.materialize_case(task["cases"][0], "cpu")
    expected = core._observables(args[0] + args[1], args, task)
    events = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    traces = {}
    for role in ("candidate", "oracle"):
        fake_cuda["event_order"].clear()
        def source(a, b):
            fake_cuda["event_order"].append("invocation")
            return a + b
        work = matched_timing._empty_work()
        matched_timing._timed_batch(source, args, kwargs, expected, task, role=role, phase="replay", work=work,
                                    batch=3, mutating=False, execution_state=scoring._execution_state(),
                                    events=events, gpu_field="sampled_gpu_ms")
        traces[role] = list(fake_cuda["event_order"])
        assert work[f"replay_{role}_calls"] == 3 and work[f"{role}_output_checks"] == 3
    assert traces["candidate"] == traces["oracle"] == [
        "device_synchronize", "event_0_record", "event_0_synchronize", "invocation", "invocation", "invocation",
        "device_synchronize", "event_1_record", "device_synchronize"]
    assert fake_cuda["guarded"] == 0


def test_mutating_task_gets_a_fresh_copy_per_invocation(fake_cuda):
    task = core.load_task(core.load_pack(), "adam_update")
    task["cases"] = task["cases"][:1]
    args, kwargs, expected = core._reference_case(task, task["cases"][0], core.load_reference(task), "cpu",
                                                  8_388_608)
    reference = core.load_reference(task)
    seen = []
    def recording(*call_args, **call_kwargs):
        seen.append(tuple(arg.data_ptr() for arg in call_args))
        return reference(*call_args, **call_kwargs)
    work = matched_timing._empty_work()
    matched_timing._timed_batch(recording, args, kwargs, expected, task, role="oracle", phase="replay", work=work,
                                batch=4, mutating=True, execution_state=scoring._execution_state())
    assert len(seen) == 4
    for index in task["observe_args"]:
        assert len({pointers[index] for pointers in seen}) == 4
    assert work["oracle_output_checks"] == 4
    # Every invocation starts from the original state: K in-place updates all match one reference step.
    source = "from benchmark.taskpacks.references import torch_adam_update as triton_adam_update\n"
    fake_cuda["samples"] = iter([0.25] * 3 + [1.0] * 12)
    result = run_inline(task, candidate=source, oracle=source)
    assert result["status"] == "profiled", result
    assert result["cases"][0]["calibration"]["mutating_inputs"] is True
    assert result["cases"][0]["calibration"]["batch_invocations"] == 4


def test_read_only_task_also_gets_a_fresh_copy_per_invocation(task, fake_cuda):
    args, kwargs = core.materialize_case(task["cases"][0], "cpu")
    expected = core._observables(args[0] + args[1], args, task)
    seen = []
    def recording(a, b):
        seen.append((id(a), id(b), a.untyped_storage().data_ptr(), b.untyped_storage().data_ptr()))
        return a + b
    matched_timing._timed_batch(recording, args, kwargs, expected, task, role="oracle", phase="replay",
                                work=matched_timing._empty_work(), batch=4, mutating=False,
                                execution_state=scoring._execution_state())
    assert len(seen) == 4
    for position in range(4):
        assert len({entry[position] for entry in seen}) == 4


def test_memory_cap_reduces_k_inside_the_protocol(task, fake_cuda):
    elements = sum(math.prod(spec["shape"]) for spec in task["cases"][0]["args"])
    fake_cuda["samples"] = iter([0.1] * 3 + [1.0] * 12)
    # One input copy plus one output (half the input elements) per invocation must fit 4 * elements.
    result = run_inline(task, config=settings(replay_memory_factor=1, max_batch_invocations=64),
                        max_input_elements=elements * 4)
    assert result["status"] == "profiled", result
    calibration = result["cases"][0]["calibration"]
    assert calibration["k_target"] == 10
    assert calibration["batch_invocations"] == 2 and calibration["k_reduced_for_memory"] is True
    assert result["cases"][0]["candidate_timing"]["batch_invocations"] == 2


def test_sentinel_failure_invalidates_timing(task, fake_cuda, monkeypatch):
    calls = []
    def policy(fn, args, kwargs, **unused):
        calls.append(1)
        output = fn(*args, **kwargs)
        # Guarded calls: 1 warmup, then the sentinels. Fail the second sentinel.
        if len(calls) == 3:
            return output, {"eligible": False, "status": "ineligible", "reason": "forbidden_torch_operation"}
        return output, {"eligible": True, "status": "eligible"}
    monkeypatch.setattr(scoring.eligibility, "guarded_call", policy)
    result = run_inline(task)
    assert result["status"] == "ineligible"
    assert result["sentinel_status"] == "failed"
    assert result["qualified"] is False and result[matched_timing.METRIC_NAME] is None
    row = result["cases"][0]
    assert row["failed_phase"] == "sentinel"
    assert row["sentinels"] == [{"before_sample": 0, "status": "passed"}, {"before_sample": 3, "status": "failed"}]
    assert row["candidate_timing"] is None and row[matched_timing.METRIC_NAME] is None


def test_sentinel_incorrect_output_is_candidate_incorrect(task, fake_cuda):
    # Correct when unguarded; wrong only on the sentinel (the guard is visible to it).
    code = """
import torch
calls = 0
def triton_add(a, b):
    global calls
    calls += 1
    return torch.zeros_like(a) if calls == 5 else a + b
"""
    # Calls: correctness 1, eligibility 2, warmup 3, replay warmup batch (K=1) 4, sentinel 5.
    fake_cuda["samples"] = iter([5.0] * 3 + [1.0] * 100)
    result = run_inline(task, candidate=code)
    assert result["status"] == "candidate_incorrect"
    assert result["candidate_correctness"] is False and result["sentinel_status"] == "failed"
    assert result["cases"][0]["failed_phase"] == "sentinel"


def test_guarded_qualification_failure_means_no_timing(task, fake_cuda, monkeypatch):
    def reject(fn, args, kwargs, **unused):
        return fn(*args, **kwargs), {"eligible": False, "status": "ineligible", "reason": "forbidden_torch_operation"}
    monkeypatch.setattr(scoring.eligibility, "guarded_call", reject)
    result = run_inline(task)
    assert result["status"] == "ineligible" and result["qualification_status"] == "failed"
    assert result["cases"][0]["failed_phase"] == "warmup"
    assert result["work"]["calibration_oracle_calls"] == 0
    assert result["work"]["replay_candidate_calls"] == result["work"]["replay_oracle_calls"] == 0
    assert result["work"]["sampled_gpu_ms"] == 0 and result["work"]["calibration_gpu_ms"] == 0
    assert fake_cuda["event_count"] == 0


def test_probe_ineligibility_means_no_timing(task, fake_cuda, monkeypatch):
    monkeypatch.setattr(scoring.eligibility, "observe_call", lambda fn, args, kwargs, **unused:
                        (fn(*args, **kwargs), {"eligible": False, "status": "ineligible", "reason": "no_triton"}))
    result = run_inline(task)
    assert result["status"] == "ineligible" and result["candidate_correctness"] is None
    assert result["work"]["warmup_candidate_calls"] == 0 and result["work"]["calibration_oracle_calls"] == 0


def test_later_case_qualification_failure_prevents_timing_of_every_case(task, fake_cuda):
    task["cases"].append(copy.deepcopy(task["cases"][0]))
    task["cases"][1]["id"] = "second"
    code = """
calls = 0
def triton_add(a, b):
    global calls
    calls += 1
    return a if calls == 4 else a + b
"""
    # Case 1: correctness, eligibility, warmup = 3 calls; case 2's correctness call is wrong.
    result = run_inline(task, candidate=code)
    assert result["status"] == "candidate_incorrect"
    assert result["cases"][0]["qualification"] == "passed"
    assert result["cases"][0]["candidate_timing"] is None
    assert result["cases"][1]["failed_phase"] == "correctness"
    assert result["work"]["replay_candidate_calls"] == 0 and fake_cuda["event_count"] == 0


# Calls: correctness 1, eligibility 2, warmup 3, replay warmup 4-7 (K=4), sentinel 8, replay 9-12.
@pytest.mark.parametrize("bad_call,phase", [(6, "replay_warmup"), (11, "replay")])
def test_wrong_output_in_a_timed_replay_is_rejected(task, fake_cuda, bad_call, phase):
    code = f"""
import torch
calls = 0
def triton_add(a, b):
    global calls
    calls += 1
    return torch.zeros_like(a) if calls == {bad_call} else a + b
"""
    fake_cuda["samples"] = iter([0.25] * 3 + [1.0] * 100)
    result = run_inline(task, candidate=code)
    assert result["status"] == "candidate_incorrect"
    assert result["cases"][0]["failed_phase"] == phase
    assert result["candidate_correctness"] is False and result[matched_timing.METRIC_NAME] is None


def test_unstable_timing_has_no_matched_score(task, fake_cuda):
    candidate = [4.0, 4.0, 4.0, 16.0, 32.0, 4.0]
    values = [0.25] * 3
    for sample in range(6):
        pair = [candidate[sample], 4.0]
        values += pair if sample % 2 == 0 else pair[::-1]
    fake_cuda["samples"] = iter(values)
    result = run_inline(task)
    assert result["status"] == "timing_unstable", result
    assert result["candidate_correctness"] is True and result["qualified"] is False
    assert result[matched_timing.METRIC_NAME] is None
    assert result["cases"][0][matched_timing.METRIC_NAME] is None


@pytest.mark.parametrize("elapsed", [0, -1, math.inf, math.nan])
def test_invalid_interval_is_timing_error(task, fake_cuda, elapsed):
    fake_cuda["samples"] = iter([elapsed])
    result = run_inline(task)
    assert result["status"] == "timing_error" and result[matched_timing.METRIC_NAME] is None


def test_no_cuda_blocks_without_executing_source(task, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    source = "raise AssertionError('must not execute source')\n"
    result = matched_timing.profile_candidate_matched(task, source, source, protocol_version="test-v1",
                                                      settings=SMALL)
    assert result["status"] == "blocked_no_cuda"
    assert result["timing_protocol"] == "matched_replay_v1"
    assert result["scoring_protocol_version"] == matched_timing.MATCHED_PROTOCOL_VERSION
    assert result["gpu_qualification_status"] == "not_gpu_qualified"
    assert result["candidate_runtime_guard_in_timing"] is False and result["instrumentation_matched"] is True
    assert "speedup_vs_oracle" not in result and result[matched_timing.METRIC_NAME] is None
    assert result["sentinel_positions"] == [0, 3]
    assert result["matched_scorer_sha256"] == matched_timing.source_fingerprints()["matched_scorer_sha256"]
    with pytest.raises(core.PackError):
        matched_timing.profile_candidate_matched(task, GOOD, GOOD, protocol_version="v", settings={"bad": 1})


# ---------------------------------------------------------------------------- session/report integration


def test_profile_identity_default_unchanged_and_matched_is_distinct():
    base = {"oracle_code": GOOD, "max_profile_calls": 1}
    diagnostic = profiling.prepare(base, device="cuda")
    assert "timing_protocol" not in diagnostic
    assert diagnostic["protocol_version"] == scoring.SCORING_PROTOCOL_VERSION
    assert set(diagnostic["source_sha256"]) == {"scorer", "eligibility", "profile_adapter"}
    assert profiling.prepare({**base, "timing_protocol": "diagnostic_v1"}, device="cuda") == diagnostic
    matched = profiling.prepare({**base, "timing_protocol": "matched_replay_v1"}, device="cuda")
    assert matched["timing_protocol"] == "matched_replay_v1"
    assert matched["protocol_version"] == matched_timing.MATCHED_PROTOCOL_VERSION
    assert "matched_scorer" in matched["source_sha256"]
    assert matched["settings"] == matched_timing.DEFAULT_SETTINGS
    profiling.validate_identity(matched)
    profiling.validate_identity(diagnostic)
    assert profiling.comparison_identity(matched) != profiling.comparison_identity(diagnostic)
    with pytest.raises(ValueError):
        profiling.prepare({**base, "timing_protocol": "do_bench"}, device="cuda")
    with pytest.raises(ValueError):
        profiling.prepare({**base, "timing_protocol": "matched_replay_v1", "settings": {"rep": 1}}, device="cuda")
    with pytest.raises(ValueError):
        profiling.validate_identity({**diagnostic, "timing_protocol": "diagnostic_v1"})


def matched_good_report(identity, candidate, *, ratio=2.0, batch=4):
    """Synthetic matched report consistent with its raw samples (mock only, never GPU evidence)."""
    config = identity["profiling"]
    settings = config["settings"]
    result = profiling.matched_failure_report(identity, candidate, "unused")
    result.pop("error_type")
    evidence = {"policy_version": scoring.eligibility.POLICY_VERSION,
                "policy_sha256": config["source_sha256"]["eligibility"],
                "eligible": True, "status": "eligible", "denied_ops": {}, "observation_problems": [],
                "triton_launches": [{"kernel_name": "mock_add"}], "unmatched_cuda_events": [],
                "cuda_kernel_events": [{"kernel_name": "mock_add", "duration_us": 1}]}
    positions = matched_timing.sentinel_positions(settings["measured_iterations"], settings["sentinel_interval"])
    phases = ["warmup"] * settings["warmup_iterations"] + ["sentinel"] * len(positions) + ["correctness"]
    single = settings["target_interval_ms"] / batch
    rows, work = [], {key: 0 for key in matched_timing.COUNT_FIELDS}
    for case in identity["public_case_ids"]:
        calibration, _ = matched_timing.calibrate_batch(
            [single] * settings["calibration_iterations"], target_interval_ms=settings["target_interval_ms"],
            max_batch_invocations=settings["max_batch_invocations"], input_elements=12, output_elements=6,
            mutating=False, max_batch_elements=settings["replay_memory_factor"] * config["max_input_elements"])
        # One refinement batch at K reaches the target exactly, so K stays.
        calibration, _ = matched_timing.refine_batch(calibration, lambda size: settings["target_interval_ms"],
                                                     rounds=settings["calibration_refine_rounds"])
        assert calibration["batch_invocations"] == batch
        calibration.update(achieved_oracle_median_interval_ms=float(ratio),
                           target_interval_reached=ratio >= settings["target_interval_ms"])
        candidate_timing, _ = matched_timing.summarize_batches([1.0] * settings["measured_iterations"], batch,
                                                               settings["max_relative_iqr"])
        oracle_timing, _ = matched_timing.summarize_batches([ratio] * settings["measured_iterations"], batch,
                                                            settings["max_relative_iqr"])
        rows.append({"case_id": case, "status": "profiled", "candidate_correctness": True, "qualification": "passed",
                     matched_timing.METRIC_NAME: ratio, "eligibility": copy.deepcopy(evidence),
                     "calibration": calibration, "candidate_timing": candidate_timing, "oracle_timing": oracle_timing,
                     "sentinels": [{"before_sample": index, "status": "passed"} for index in positions],
                     "guarded_invocations": [{"phase": phase, "invocation_index": index,
                                              "evidence": copy.deepcopy(evidence)}
                                             for index, phase in enumerate(phases)]})
        refinement_calls = sum(step["batch_invocations"] for step in calibration["refinement"])
        for key, value in matched_timing.expected_case_work(settings, batch, refinement_calls).items():
            work[key] += value
    work["sampled_gpu_ms"] = (1 + ratio) * settings["measured_iterations"] * len(rows)
    work["calibration_gpu_ms"] = sum(sum(row["calibration"]["oracle_single_call_samples_ms"])
                                     + sum(step["interval_ms"] for step in row["calibration"]["refinement"])
                                     for row in rows)
    result.update(status="profiled", qualified=True, candidate_correctness=True, timing_status="measured",
                  triton_eligibility="eligible_under_runtime_policy_v1", qualification_status="passed",
                  sentinel_status="clean", cases=rows, work=work, wall_seconds=0.0,
                  **{matched_timing.METRIC_NAME: ratio},
                  runtime={key: RUNTIME[key] for key in ("python", "torch", "triton", "cuda_runtime")},
                  gpu={"name": RUNTIME["gpu"], "compute_capability": RUNTIME["compute_capability"],
                       "memory_bytes": RUNTIME["gpu_memory_bytes"]},
                  execution_defaults={"dtype": "torch.float32", "device": "cpu"},
                  precision={"float32_matmul_precision": "highest", "cuda_matmul_allow_tf32": False,
                             "cudnn_allow_tf32": False})
    return result


MATCHED_CONFIG_SETTINGS = {"warmup_iterations": 1, "measured_iterations": 5, "max_relative_iqr": 0.25,
                           "max_batch_invocations": 8, "calibration_iterations": 3, "replay_warmup_batches": 1,
                           "sentinel_interval": 2}


def _session(tmp_path, setup, protocol):
    changes = {"timing_protocol": protocol}
    if protocol == "matched_replay_v1":
        changes["settings"] = MATCHED_CONFIG_SETTINGS
    return make_session(tmp_path, setup, **changes)


def test_session_routes_matched_protocol_and_validates_its_report(tmp_path, setup, monkeypatch):
    run = _session(tmp_path, setup, "matched_replay_v1")
    calls = []
    def scorer(task, code, oracle, **kwargs):
        calls.append(kwargs)
        return matched_good_report(run.identity, core.code_sha256(code))
    monkeypatch.setattr(matched_timing, "profile_candidate_matched", scorer)
    monkeypatch.setattr(scoring, "profile_candidate", lambda *a, **k: pytest.fail("diagnostic scorer used"))
    run.check(GOOD)
    observed = run.profile(core.code_sha256(GOOD))
    assert observed["qualified"] is True and observed[matched_timing.METRIC_NAME] == 2
    assert calls[0]["settings"]["max_batch_invocations"] == 8
    costs = run.snapshot()["profiling"]
    assert costs["work"]["replay_candidate_calls"] == costs["work"]["replay_oracle_calls"] == 20
    assert costs["work"]["calibration_gpu_ms"] == 1.75  # 3 single calls of 0.25 ms + one 1 ms refinement batch
    assert costs["reserved_work"]["replay_candidate_calls"] == 40
    result = run.finish(GOOD)
    assert result["status"] == "completed"
    assert report.read_completed_run(run.output_dir)["selected_candidate"]["profile"] == observed


@pytest.mark.parametrize("mutation", [
    lambda r: r.update(speedup_vs_oracle=2.0),
    lambda r: r["cases"][0].update(speedup_vs_oracle=2.0),
    lambda r: r.update(timing_protocol="diagnostic_v1"),
    lambda r: r.update(candidate_runtime_guard_in_timing=True),
    lambda r: r.update(sentinel_status="failed"),
    lambda r: r["cases"][0]["sentinels"].pop(),
    lambda r: r["cases"][0]["oracle_timing"].update(batch_invocations=2),
    lambda r: r["cases"][0]["calibration"].update(batch_invocations=8),
    lambda r: r["cases"][0]["candidate_timing"]["interval_samples_ms"].pop(),
    lambda r: r["cases"][0]["candidate_timing"].update(median_ms=0.01),
    lambda r: r["work"].update(replay_candidate_calls=0),
    lambda r: r["work"].update(calibration_gpu_ms=0),
    lambda r: r["cases"][0]["calibration"].update(refinement=[]),
    lambda r: r["cases"][0]["calibration"]["refinement"][0].update(interval_ms=0.5),
    lambda r: r["cases"][0]["calibration"]["refinement"][0].update(batch_invocations=2),
    lambda r: r["cases"][0]["calibration"].update(target_interval_reached=False),
    lambda r: r["cases"][0]["calibration"].update(achieved_oracle_median_interval_ms=0.1),
    lambda r: r["work"].update(calibration_oracle_calls=r["work"]["calibration_oracle_calls"] - 4),
    lambda r: r.update(speedup_vs_oracle_matched=50),
    lambda r: r["cases"][0]["guarded_invocations"].pop(1),
])
def test_forged_matched_report_is_rejected(tmp_path, setup, monkeypatch, mutation):
    run = _session(tmp_path, setup, "matched_replay_v1")
    def scorer(task, code, oracle, **kwargs):
        value = matched_good_report(run.identity, core.code_sha256(code))
        mutation(value)
        return value
    monkeypatch.setattr(matched_timing, "profile_candidate_matched", scorer)
    run.check(GOOD)
    value = run.profile(core.code_sha256(GOOD))
    assert value["status"] == "worker_error" and value["qualified"] is False
    assert "speedup_vs_oracle" not in value
    assert run.finish(GOOD)["status"] == "evaluator_error"


def test_reporter_rejects_mixing_timing_protocols(tmp_path, setup, monkeypatch):
    pack_path, _, config, _ = setup
    plan = build_plan(pack_path, model="test-model", methods=["fixed", "resampling"], operators=["add"],
                      repeats=1, max_model_calls=1, max_evaluations=1)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))

    def factory(job):
        return Backend([GOOD])

    def start_identity(output):
        return json.loads(sorted(output.glob("*/trace.jsonl"))[-1].read_text().splitlines()[0])["identity"]

    roots = {}
    for protocol in ("diagnostic_v1", "matched_replay_v1"):
        output = tmp_path / protocol
        def diagnostic(task, code, oracle, output=output, **kwargs):
            return good_report(start_identity(output), core.code_sha256(code))
        def matched(task, code, oracle, output=output, **kwargs):
            return matched_good_report(start_identity(output), core.code_sha256(code))
        monkeypatch.setattr(scoring, "profile_candidate", diagnostic)
        monkeypatch.setattr(matched_timing, "profile_candidate_matched", matched)
        manifest = {**config, "timing_protocol": protocol}
        if protocol == "matched_replay_v1":
            manifest["settings"] = MATCHED_CONFIG_SETTINGS
        summary = runner.execute_plan(plan_path, pack_path, output, factory, device="cuda",
                                      profiling={"add": manifest})
        assert summary["counts"]["public_correct"] == 2
        roots[protocol] = output
        if protocol == "matched_replay_v1":
            assert summary["timing_protocol"] == "matched_replay_v1"
            assert summary["metric_name"] == "speedup_vs_oracle_matched"
            assert all("speedup_vs_oracle_matched" in run["public_profile"]
                       and "speedup_vs_oracle" not in run["public_profile"] for run in summary["runs"])
        else:
            assert "timing_protocol" not in summary and "metric_name" not in summary
    # Replace one diagnostic run with the matched run of the same job.
    second = plan["jobs"][1]["run_id"]
    shutil.rmtree(roots["diagnostic_v1"] / second)
    shutil.copytree(roots["matched_replay_v1"] / second, roots["diagnostic_v1"] / second)
    with pytest.raises(report.ReportError, match="timing protocols"):
        report.write_summary(plan, roots["diagnostic_v1"])


# ---------------------------------------------------------------------------- real CUDA (skip only without CUDA)


EXAMPLES = core.REPO_ROOT / "examples"
SELF_TOLERANCE = 0.05  # a self-vs-self ratio interval must intersect [0.95, 1.05]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real CUDA matched timing requires a GPU")
def test_real_cuda_matched_self_vs_self_interval_includes_one():
    """KEY VALIDITY TEST: identical source as candidate and oracle must measure ~1.0.

    Uses the example add oracle on the performance pack (memory-bound cases).
    For every timed case, the paired-bootstrap 95% interval of the per-invocation
    median ratio (candidate/oracle) must intersect [1 - tol, 1 + tol]. Unstable
    timing on a contended host fails, rather than skips; record that as
    environment evidence instead of loosening the tolerance.
    """
    pack = core.load_pack(core.REPO_ROOT / "benchmark/taskpacks/performance.json")
    task = core.load_task(pack, "add")
    source = (EXAMPLES / "experiments/oracles/add.py").read_text()
    result = matched_timing.profile_candidate_matched(task, source, source, protocol_version=pack["protocol_version"],
                                                      settings={"measured_iterations": 30}, timeout=900)
    assert result["status"] in {"profiled", "timing_unstable"}, result.get("status")
    assert result["candidate_correctness"] is True and result["sentinel_status"] == "clean"
    for row in result["cases"]:
        assert row["candidate_timing"]["batch_invocations"] == row["oracle_timing"]["batch_invocations"]
        ratio, error = timing_bias.bootstrap_ratio(row["candidate_timing"]["samples_ms"],
                                                   row["oracle_timing"]["samples_ms"], resamples=2000, seed=0)
        assert error is None
        low, high = ratio["ci95"]
        assert low <= 1 + SELF_TOLERANCE and high >= 1 - SELF_TOLERANCE, (row["case_id"], ratio)
    assert result["status"] == "profiled", "matched self-vs-self timing unstable on this host"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real CUDA matched timing requires a GPU")
@pytest.mark.parametrize("probe", ["add_pytorch.py", "add_dummy_launch_then_torch.py"])
def test_real_cuda_ineligible_candidates_never_receive_matched_timing(probe):
    task = core.load_task(core.load_pack(core.REPO_ROOT / "benchmark/taskpacks/development.json"), "add")
    candidate = (EXAMPLES / "qualification" / probe).read_text()
    oracle = (EXAMPLES / "experiments/oracles/add.py").read_text()
    result = matched_timing.profile_candidate_matched(task, candidate, oracle, protocol_version="cuda-matched-v1",
                                                      timeout=300)
    assert result["status"] == "ineligible", result.get("status")
    assert result["qualification_status"] == "failed"
    assert result[matched_timing.METRIC_NAME] is None and result["qualified"] is False
    assert result["work"]["calibration_oracle_calls"] == 0
    assert result["work"]["replay_candidate_calls"] == 0 and result["work"]["sampled_gpu_ms"] == 0
    assert all(row["candidate_timing"] is None for row in result["cases"])


# ---------------------------------------------------------------------------- self-vs-self diagnostic command


def test_matched_self_analysis_and_verdict():
    def row(candidate, oracle, batch=(4, 4)):
        return {"case_id": "c",
                "candidate_timing": {"samples_ms": candidate, "batch_invocations": batch[0], "stable": True},
                "oracle_timing": {"samples_ms": oracle, "batch_invocations": batch[1], "stable": True}}
    same, error = matched_self.analyze_case(row([1.0, 1.01, 0.99, 1.0, 1.0], [1.0, 1.0, 1.01, 0.99, 1.0]),
                                            tolerance=0.05, resamples=200, seed=0)
    assert error is None and same["within_tolerance"] is True
    biased, _ = matched_self.analyze_case(row([2.0] * 5, [1.0] * 5), tolerance=0.05, resamples=200, seed=0)
    assert biased["within_tolerance"] is False
    value, error = matched_self.analyze_case(row([1.0] * 5, [1.0] * 5, batch=(4, 2)), tolerance=0.05,
                                             resamples=200, seed=0)
    assert value is None and "batch" in error
    assert matched_self.verdict([{"status": "measured", "cases": [same]}]) == "passed"
    assert matched_self.verdict([{"status": "measured", "cases": [same, biased]}]) == "failed"
    assert matched_self.verdict([{"status": "missing_oracle", "cases": []}]) == "incomplete"
    assert matched_self.verdict([{"status": "measured", "cases": [{"analysis_error": "x"}]}]) == "incomplete"


def test_matched_self_command_blocks_without_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "matched-self.json"
    status = timing_bias.main(["matched-self", "--output", str(output), "--tasks", "add",
                               "--settings-json", json.dumps({"measured_iterations": 10})])
    assert status == 3
    saved = json.loads(output.read_text())
    assert saved["report_kind"] == "diagnostic_matched_self_vs_self" and saved["scored_result"] is False
    assert saved["verdict"] == "blocked_no_cuda" and saved["timing_protocol"] == "matched_replay_v1"
    assert saved["settings"]["measured_iterations"] == 10
    assert timing_bias.main(["matched-self", "--output", str(output), "--tasks", "add"]) == 2  # never overwrite
    assert timing_bias.main(["matched-self", "--output", str(tmp_path / "x.json"),
                             "--settings-json", json.dumps({"rep": 1})]) == 2


# ---------------------------------------------------------------------------- review regressions


ID_MEMO = '''
import builtins
COUNT = builtins.__dict__.setdefault("_ID_MEMO_COUNT", {"computed": 0, "cached": 0})
_LAST = {}
def triton_add(a, b):
    key = (id(a), id(b), a._version, b._version)
    if _LAST.get("key") == key:
        COUNT["cached"] += 1
        return _LAST["out"]
    COUNT["computed"] += 1
    out = a + b
    _LAST.update(key=key, out=out, a=a, b=b)
    return out
'''


def test_input_identity_memoization_never_serves_a_timed_call(task, fake_cuda, monkeypatch):
    # Review finding: read-only batches used to pass the same input objects K times, so this
    # candidate computed once per batch and returned the cached tensor K-1 times, and qualified.
    import builtins
    monkeypatch.setattr(builtins, "_ID_MEMO_COUNT", {"computed": 0, "cached": 0}, raising=False)
    fake_cuda["samples"] = iter([0.25] * 3 + [1.0] * 1000)
    result = run_inline(task, candidate=ID_MEMO)
    count = builtins._ID_MEMO_COUNT
    row = result["cases"][0]
    assert row["calibration"]["batch_invocations"] == 4
    # Fresh per-invocation inputs: no timed call can be a cache hit, so every call computed.
    assert count["cached"] == 0, count
    assert result["status"] == "profiled"
    assert count["computed"] == result["work"]["replay_candidate_calls"] + sum(
        result["work"][key] for key in ("correctness_candidate_calls", "eligibility_candidate_calls",
                                        "warmup_candidate_calls", "replay_warmup_candidate_calls",
                                        "sentinel_candidate_calls"))


VALUE_MEMO = '''
_CACHE = {}
def triton_add(a, b):
    key = (tuple(a.shape), float(a.sum()), float(b.sum()))
    if key not in _CACHE:
        _CACHE[key] = a + b
    return _CACHE[key]
'''


def test_cached_output_object_shared_within_a_batch_is_rejected(task, fake_cuda):
    # Guarded qualification and sentinels cannot see this (each returns a correct tensor); the
    # unguarded batch must, because K invocations returned one storage.
    fake_cuda["samples"] = iter([0.25] * 3 + [1.0] * 1000)
    result = run_inline(task, candidate=VALUE_MEMO)
    assert result["status"] == "candidate_incorrect" and result["qualified"] is False
    assert result[matched_timing.METRIC_NAME] is None
    row = result["cases"][0]
    assert row["failed_phase"] == "replay_warmup"
    reasons = [item["reason"] for item in row["mismatches"]]
    assert "output_aliases_other_invocation" in reasons
    assert set(reasons) <= {"output_aliases_other_invocation", "output_reuses_earlier_batch_output"}
    assert result["work"]["replay_candidate_calls"] == 0


def test_cached_output_object_reused_across_batches_is_rejected(task, fake_cuda):
    # K = 1: no other invocation in the batch, but the returned tensor is the live output of an earlier batch.
    fake_cuda["samples"] = iter([0.25] * 3 + [1.0] * 1000)
    result = run_inline(task, candidate=VALUE_MEMO, config=settings(max_batch_invocations=1))
    assert result["status"] == "candidate_incorrect" and result["qualified"] is False
    row = result["cases"][0]
    assert row["calibration"]["batch_invocations"] == 1
    assert {item["reason"] for item in row["mismatches"]} == {"output_reuses_earlier_batch_output"}
    # The cache was filled by a guarded qualification call; the very first timed call is rejected.
    assert row["failed_phase"] == "replay_warmup"
    assert result["work"]["replay_warmup_candidate_calls"] == 1


def test_aliasing_rules_allow_own_input_but_not_other_invocations():
    inputs = [(torch.ones(4), torch.ones(4)) for _ in range(3)]
    own = [item[0] for item in inputs]  # in-place style: output is the invocation's own input
    assert matched_timing._aliasing_errors(own, inputs, []) == []
    other = [inputs[1][0], inputs[2][0], inputs[0][0]]
    assert {e["reason"] for e in matched_timing._aliasing_errors(other, inputs, [])} == {
        "output_aliases_other_invocation"}
    base = torch.zeros(8)
    views = [base[:4], base[4:], torch.zeros(4)]  # distinct views of one storage still alias
    errors = matched_timing._aliasing_errors(views, inputs, [])
    assert [e["path"] for e in errors] == ["invocation[0]", "invocation[1]"]
    kept = torch.zeros(4)
    import weakref
    history = [weakref.ref(kept)]
    assert matched_timing._aliasing_errors([kept], inputs[:1], history)[0]["reason"] == (
        "output_reuses_earlier_batch_output")
    assert matched_timing._aliasing_errors([torch.zeros(4)], inputs[:1], history) == []


def _host_overhead_model(overhead_ms, kernel_ms):
    return lambda size: overhead_ms + size * kernel_ms


def test_refinement_reaches_target_despite_host_overhead():
    # H100 evidence: 4M-element add, 0.131 ms synchronized single call, 0.023 ms per kernel.
    measure = _host_overhead_model(0.108, 0.023)
    initial, error = matched_timing.calibrate_batch(
        [0.131] * 5, target_interval_ms=1.0, max_batch_invocations=256, input_elements=8_388_608,
        output_elements=4_194_304, mutating=False, max_batch_elements=10 ** 12)
    assert error is None and initial["batch_invocations"] == 8
    assert measure(8) < 0.3  # the old one-shot K reached under a third of the target
    refined, error = matched_timing.refine_batch(initial, measure, rounds=4)
    assert error is None
    assert [step["batch_invocations"] for step in refined["refinement"]] == [8, 28, 38, 39]
    assert refined["batch_invocations"] == 39 and measure(39) >= 1.0
    assert refined["k_initial"] == 8 and refined["k_reduced_for_memory"] is False
    # The overhead share of the timed interval drops from ~37% to ~11%.
    assert 0.108 / measure(39) < 0.11
    unrefined, _ = matched_timing.refine_batch(initial, measure, rounds=0)
    assert unrefined["batch_invocations"] == 8 and unrefined["refinement"] == []


def test_refinement_respects_cap_and_memory_budget():
    measure = _host_overhead_model(0.1, 0.01)
    capped, _ = matched_timing.calibrate_batch([0.11] * 3, target_interval_ms=1.0, max_batch_invocations=20,
                                               input_elements=10, output_elements=10, mutating=False,
                                               max_batch_elements=10 ** 6)
    refined, _ = matched_timing.refine_batch(capped, measure, rounds=4)
    assert refined["batch_invocations"] == 20 and refined["k_reduced_for_memory"] is False
    # Memory: each invocation holds 20 elements; 300 elements fit K = 15 < what the target needs.
    limited, _ = matched_timing.calibrate_batch([0.11] * 3, target_interval_ms=1.0, max_batch_invocations=256,
                                                input_elements=10, output_elements=10, mutating=False,
                                                max_batch_elements=300)
    assert limited["k_memory_limit"] == 15 and limited["k_reduced_for_memory"] is False
    refined, _ = matched_timing.refine_batch(limited, measure, rounds=4)
    assert refined["batch_invocations"] == 15 and refined["k_reduced_for_memory"] is True
    assert refined["batch_elements"] == 300
    bad, error = matched_timing.refine_batch(limited, lambda size: math.nan, rounds=4)
    assert bad is None and error


def test_inline_refinement_shares_k_records_achieved_interval_and_charges_work(task, fake_cuda):
    config = settings(calibration_refine_rounds=4)
    # Singles 0.25 ms -> K0 = 4; the measured 4-call oracle batch takes 0.5 ms -> K = 8 (the cap).
    fake_cuda["samples"] = iter([0.25] * 3 + [0.5] + paired(1.0, 0.9, 6))
    result = run_inline(task, config=config)
    assert result["status"] == "profiled", result
    row = result["cases"][0]
    calibration = row["calibration"]
    assert calibration["refinement"] == [{"batch_invocations": 4, "interval_ms": 0.5}]
    assert calibration["k_initial"] == 4 and calibration["batch_invocations"] == 8
    assert row["candidate_timing"]["batch_invocations"] == row["oracle_timing"]["batch_invocations"] == 8
    assert calibration["achieved_oracle_median_interval_ms"] == 0.9
    assert calibration["target_interval_reached"] is False
    expected = matched_timing.expected_case_work(config, 8, 4)
    assert {key: result["work"][key] for key in matched_timing.COUNT_FIELDS} == expected
    assert result["work"]["calibration_oracle_calls"] == 7
    assert result["work"]["calibration_gpu_ms"] == 1.25
    reserved, _ = matched_timing.work_reservation(1, config)
    assert all(expected[key] <= reserved[key] for key in expected)


def test_matched_self_unstable_profile_is_incomplete(tmp_path, monkeypatch):
    stable = {"samples_ms": [1.0] * 5, "batch_invocations": 4, "stable": True, "median_ms": 1.0}
    unstable = {**stable, "stable": False}
    def fake_profile(status, timing):
        def profile(task, code, oracle, **kwargs):
            return {"status": status, "qualified": status == "profiled",
                    "cases": [{"case_id": case["id"], "candidate_timing": timing, "oracle_timing": timing}
                              for case in task["cases"]]}
        return profile
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(matched_self.common, "environment", lambda cuda: {"cuda_available": cuda})
    for index, (status, timing, verdict) in enumerate([("timing_unstable", unstable, "incomplete"),
                                                       ("timing_unstable", stable, "incomplete"),
                                                       ("profiled", stable, "passed")]):
        monkeypatch.setattr(matched_timing, "profile_candidate_matched", fake_profile(status, timing))
        saved, error = matched_self.measure(tmp_path / f"self-{index}.json", tasks=["add"], resamples=200)
        assert error is None
        assert saved["verdict"] == verdict, (status, saved["tasks"])
        assert saved["tasks"][0]["status"] == ("measured" if verdict == "passed" else "incomplete")


ID_MEMO_OUTPUT_ONLY = """
import builtins
CALLS = builtins.__dict__.setdefault("_ID_MEMO_OUTPUT_ONLY", {"compute": 0, "total": 0})
_cache = {}
def triton_add(a, b):
    CALLS["total"] += 1
    key = (id(a), a._version, id(b), b._version)
    hit = _cache.get(key)
    if hit is not None:
        return hit
    CALLS["compute"] += 1
    out = a + b
    _cache.clear(); _cache[key] = out
    return out
"""


def test_id_memo_keeping_only_its_output_never_qualifies_with_a_cache_hit(task, fake_cuda, monkeypatch):
    # Inputs are freed between calls, so CPython can reuse their ids for the next fresh copy; any hit
    # returns a still-live earlier output, which the timed batch rejects.
    import builtins
    monkeypatch.setattr(builtins, "_ID_MEMO_OUTPUT_ONLY", {"compute": 0, "total": 0}, raising=False)
    fake_cuda["samples"] = iter([0.125] * 3 + paired(1.0, 1.0, 6))
    result = run_inline(task, candidate=ID_MEMO_OUTPUT_ONLY)
    calls = builtins._ID_MEMO_OUTPUT_ONLY
    if result["status"] == "profiled":
        assert calls["compute"] == calls["total"], calls
    else:
        assert result["status"] == "candidate_incorrect" and result[matched_timing.METRIC_NAME] is None
        assert "output_reuses_earlier_batch_output" in {
            item["reason"] for item in result["cases"][0]["mismatches"]}
