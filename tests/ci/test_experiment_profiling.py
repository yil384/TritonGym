"""Public profiling accounting and evidence tests; CUDA transport is mocked.

These tests do not establish a GPU speedup. The real CUDA admission tests live
with the scorer and runtime eligibility implementation.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from benchmark.experiments import policies, profiling, report, runner, session as session_module
from benchmark.experiments.models import ModelReply
from benchmark.experiments.session import BudgetExceeded, EvaluationError, ExperimentSession, IdentityChanged, SessionError
from benchmark.taskpacks import core, eligibility, scoring
from scripts.plan_harness_experiments import build_plan


GOOD = "def triton_add(a, b):\n    return a + b\n"
SECOND = "def triton_add(a, b):\n    return b + a\n"
SETTINGS = {"warmup_iterations": 1, "measured_iterations": 5, "max_relative_iqr": 0.25}
RUNTIME = {"device": "cuda", "python": "test-python", "torch": "test-torch", "triton": "test-triton",
           "cuda_runtime": "test-cuda", "gpu": "MOCK ONLY", "compute_capability": [9, 0],
           "gpu_memory_bytes": 1024}


class Backend:
    def __init__(self, responses=(), *, model="test-model"):
        self.responses = list(responses)
        self.calls = 0
        self.model_name = model

    def identity(self):
        return {"provider": "mock", "model": self.model_name}

    def complete(self, system, prompt):
        self.calls += 1
        return ModelReply(self.responses.pop(0), {"input_tokens": 1, "output_tokens": 1}, model=self.model_name)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    pack = core.load_pack()
    task = core.load_task(pack, "add")
    task["cases"] = task["cases"][:1]
    for spec in task["cases"][0]["args"]:
        spec["shape"] = [2, 3]
    pack["tasks"] = [task]
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(pack))
    monkeypatch.setattr(session_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(session_module, "_runtime", lambda device: {**RUNTIME, "device": device})
    def checker(task, code, *, protocol_version, device, **kwargs):
        return {"status": "correct", "all_correct": True, "task_id": task["id"],
                "candidate_sha256": core.code_sha256(code), "protocol_version": protocol_version,
                "device": device, "case_count": len(task["cases"]), **core.task_fingerprints(task),
                "cases": [{"case_id": case["id"], "status": "correct"} for case in task["cases"]]}
    monkeypatch.setattr(core, "check_candidate", checker)
    config = {"oracle_code": GOOD, "max_profile_calls": 2, "settings": SETTINGS}
    limits = {"max_model_calls": 3, "max_evaluation_batches": 2, "max_individual_case_checks": 2}
    return path, task, config, limits


def make_session(tmp_path, setup, *, name="run", backend=None, **changes):
    path, _, config, limits = setup
    return ExperimentSession(path, "add", backend or Backend(), limits, tmp_path / name, name,
                             device="cuda", profiling={**config, **changes})


def good_report(identity, candidate, *, ratio=2):
    # One millisecond versus two is deliberately synthetic and labeled above.
    result = profiling.failure_report(identity, candidate, "unused")
    result.pop("error_type")
    settings = identity["profiling"]["settings"]
    evidence = {"policy_version": eligibility.POLICY_VERSION,
                "policy_sha256": identity["profiling"]["source_sha256"]["eligibility"],
                "eligible": True, "status": "eligible", "denied_ops": {}, "observation_problems": [],
                "triton_launches": [{"kernel_name": "mock_add"}], "unmatched_cuda_events": [],
                "cuda_kernel_events": [{"kernel_name": "mock_add", "duration_us": 1}]}
    phases = ["warmup"] * settings["warmup_iterations"] + ["measured"] * settings["measured_iterations"] + ["correctness"]
    rows = []
    for case in identity["public_case_ids"]:
        rows.append({"case_id": case, "status": "profiled", "candidate_correctness": True,
                     "speedup_vs_oracle": ratio, "eligibility": copy.deepcopy(evidence),
                     "candidate_timing": {"samples_ms": [1] * settings["measured_iterations"], "median_ms": 1,
                                          "q1_ms": 1, "q3_ms": 1, "relative_iqr": 0, "stable": True},
                     "oracle_timing": {"samples_ms": [ratio] * settings["measured_iterations"], "median_ms": ratio,
                                       "q1_ms": ratio, "q3_ms": ratio, "relative_iqr": 0, "stable": True},
                     "guarded_invocations": [{"phase": phase, "invocation_index": index,
                                              "evidence": copy.deepcopy(evidence)} for index, phase in enumerate(phases)]})
    work = profiling.reservation(identity["profiling"], len(rows))
    work["sampled_gpu_ms"] = (1 + ratio) * settings["measured_iterations"] * len(rows)
    result.update(status="profiled", qualified=True, candidate_correctness=True, speedup_vs_oracle=ratio,
                  timing_status="measured", triton_eligibility="eligible_under_runtime_policy_v1",
                  cases=rows, work=work, wall_seconds=0.0,
                  runtime={key: RUNTIME[key] for key in ("python", "torch", "triton", "cuda_runtime")},
                  gpu={"name": RUNTIME["gpu"], "compute_capability": RUNTIME["compute_capability"],
                       "memory_bytes": RUNTIME["gpu_memory_bytes"]},
                  execution_defaults={"dtype": "torch.float32", "device": "cpu"},
                  precision={"float32_matmul_precision": "highest", "cuda_matmul_allow_tf32": False,
                             "cudnn_allow_tf32": False})
    return result


def install_profiler(monkeypatch, session, transform=None):
    calls = []
    def run(task, code, oracle, **kwargs):
        calls.append((task, code, oracle, kwargs))
        result = good_report(session.identity, core.code_sha256(code))
        if transform:
            transform(result)
        return result
    monkeypatch.setattr(scoring, "profile_candidate", run)
    return calls


def test_profile_is_opt_in_cuda_only_before_artifacts(tmp_path, setup):
    path, _, config, limits = setup
    with pytest.raises(ValueError, match="requires CUDA"):
        ExperimentSession(path, "add", Backend(), limits, tmp_path / "cpu", "cpu", device="cpu", profiling=config)
    assert not (tmp_path / "cpu").exists()


def test_profile_costs_are_separate_and_roundtrip_through_evidence(tmp_path, setup, monkeypatch):
    run = make_session(tmp_path, setup)
    calls = install_profiler(monkeypatch, run)
    run.check(GOOD)
    observed = run.profile(core.code_sha256(GOOD))
    assert observed["qualified"]
    costs = run.snapshot()
    assert costs["evaluation_batches"] == costs["individual_case_checks"] == 1
    assert costs["profiling"]["profile_calls"] == 1
    assert costs["profiling"]["work"]["measured_candidate_calls"] == 5
    assert costs["profiling"]["reserved_work"]["candidate_output_checks"] == 9
    assert calls[0][3]["redact_env"] == []
    result = run.finish(GOOD)
    assert result["selected_candidate"]["profile"] == observed
    assert result["scored_submission"] is False and result["private_evaluation"] == "not_run"
    assert result == report.read_completed_run(run.output_dir)


def test_invalid_selection_consumes_profile_cap_without_running_gpu(tmp_path, setup, monkeypatch):
    run = make_session(tmp_path, setup, max_profile_calls=1)
    monkeypatch.setattr(scoring, "profile_candidate", lambda *a, **k: pytest.fail("unexpected profiler"))
    run.check(GOOD)
    with pytest.raises(SessionError, match="publicly correct"):
        run.profile("f" * 64)
    with pytest.raises(BudgetExceeded) as exc:
        run.profile(core.code_sha256(GOOD))
    assert exc.value.resource == "profile_calls"
    result = run.finish(GOOD)
    assert result["usage"]["profiling"]["profile_calls"] == 1
    assert result["usage"]["profiling"]["work"]["measured_candidate_calls"] == 0
    report.read_completed_run(run.output_dir)


def test_failing_profile_invalidates_prior_public_pass(tmp_path, setup, monkeypatch):
    run = make_session(tmp_path, setup)
    def fail(result):
        result.update(status="candidate_incorrect", qualified=False, candidate_correctness=False,
                      speedup_vs_oracle=None, timing_status="not_measured", triton_eligibility="not_checked")
        result["cases"] = [{"case_id": run.identity["public_case_ids"][0], "status": "candidate_incorrect"}]
    install_profiler(monkeypatch, run, fail)
    run.check(GOOD)
    run.profile(core.code_sha256(GOOD))
    with pytest.raises(SessionError):
        run.profile(core.code_sha256(GOOD))
    result = run.finish(GOOD)
    assert result["selected_candidate"]["public_correct"] is False
    report.read_completed_run(run.output_dir)


def test_new_check_invalidates_stale_profile(tmp_path, setup, monkeypatch):
    run = make_session(tmp_path, setup)
    install_profiler(monkeypatch, run)
    run.check(GOOD)
    run.profile(core.code_sha256(GOOD))
    run.check(GOOD)
    result = run.finish(GOOD)
    assert "profile" not in result["selected_candidate"]
    assert result["timing_status"] == "not_measured"
    report.read_completed_run(run.output_dir)


def test_weaker_same_source_recheck_cannot_erase_repeatability_failure(tmp_path, setup, monkeypatch):
    run = make_session(tmp_path, setup)
    def fail(value):
        value.update(status="candidate_incorrect", qualified=False, candidate_correctness=False,
                     speedup_vs_oracle=None, timing_status="not_measured", triton_eligibility="not_checked",
                     cases=[{"case_id": run.identity["public_case_ids"][0], "status": "candidate_incorrect"}])
    install_profiler(monkeypatch, run, fail)
    run.check(GOOD)
    run.profile(core.code_sha256(GOOD))
    run.check(GOOD)
    result = run.finish(GOOD)
    assert result["selected_candidate"]["check"]["all_correct"] is True
    assert result["selected_candidate"]["public_correct"] is False
    assert result["selected_candidate"]["profile"]["candidate_correctness"] is False
    report.read_completed_run(run.output_dir)


def test_crlf_source_is_profiled_and_frozen_without_normalizing_bytes(tmp_path, setup, monkeypatch):
    code = GOOD.replace("\n", "\r\n")
    run = make_session(tmp_path, setup, oracle_code=code)
    calls = install_profiler(monkeypatch, run)
    run.check(code)
    assert run.profile(core.code_sha256(code))["qualified"]
    assert calls[0][1] == calls[0][2] == code
    run.finish(code)
    assert (run.output_dir / "submission.py").read_bytes() == code.encode()
    report.read_completed_run(run.output_dir)


def test_lost_profiler_keeps_unknown_work_and_terminal_failure(tmp_path, setup, monkeypatch):
    run = make_session(tmp_path, setup)
    def broken(*args, **kwargs):
        raise RuntimeError("do-not-leak-secret-text")
    monkeypatch.setattr(scoring, "profile_candidate", broken)
    run.check(GOOD)
    observed = run.profile(core.code_sha256(GOOD))
    assert observed["status"] == "worker_error"
    with pytest.raises(EvaluationError):
        run.model("s", "p")
    result = run.finish(GOOD)
    assert result["status"] == "evaluator_error"
    assert result["usage"]["profiling"]["work"]["measured_candidate_calls"] is None
    assert result["usage"]["profiling"]["known_work"]["measured_candidate_calls"] == 0
    assert "do-not-leak-secret-text" not in (run.output_dir / "trace.jsonl").read_text()
    report.read_completed_run(run.output_dir)


@pytest.mark.parametrize("mutation", [
    lambda r: r.update(speedup_vs_oracle=1e9),
    lambda r: r.update(timing_status="invented"),
    lambda r: r.update(triton_eligibility="invented"),
    lambda r: r.update(checker_sha256="0" * 64),
    lambda r: r.update(scoring_protocol_version="different"),
    lambda r: r["work"].update(measured_candidate_calls=0),
    lambda r: r["work"].update(sampled_gpu_ms=0),
    lambda r: r["cases"][0].pop("candidate_timing"),
    lambda r: r["cases"][0]["candidate_timing"].update(median_ms=0.001),
    lambda r: r["cases"][0]["candidate_timing"]["samples_ms"].pop(),
    lambda r: r["cases"][0]["candidate_timing"].update(stable=False),
    lambda r: r["cases"][0].update(speedup_vs_oracle=50),
    lambda r: r["cases"][0].pop("eligibility"),
    lambda r: r["cases"][0]["eligibility"].update(cuda_kernel_events=[]),
    lambda r: r["cases"][0]["guarded_invocations"].pop(),
    lambda r: r["cases"][0]["guarded_invocations"][0]["evidence"].update(triton_launches=[]),
    lambda r: r["precision"].update(cuda_matmul_allow_tf32=True),
    lambda r: r["gpu"].update(name="different device"),
    lambda r: r["execution_defaults"].update(dtype="torch.float64"),
])
def test_forged_or_inconsistent_profile_is_rejected_before_selection(tmp_path, setup, monkeypatch, mutation):
    run = make_session(tmp_path, setup)
    install_profiler(monkeypatch, run, mutation)
    run.check(GOOD)
    value = run.profile(core.code_sha256(GOOD))
    assert value["status"] == "worker_error" and value["qualified"] is False
    result = run.finish(GOOD)
    assert result["status"] == "evaluator_error"
    report.read_completed_run(run.output_dir)


def test_changed_frozen_oracle_cannot_be_used_or_resumed(tmp_path, setup, monkeypatch):
    run = make_session(tmp_path, setup)
    install_profiler(monkeypatch, run)
    run.check(GOOD)
    run.profile(core.code_sha256(GOOD))
    run.finish(GOOD)
    (run.output_dir / "profiles/oracle.py").write_text(SECOND)
    with pytest.raises(report.ReportError, match="oracle"):
        report.read_completed_run(run.output_dir)


def test_dynamic_profiles_after_check_budget_is_used_and_then_selects(tmp_path, setup, monkeypatch):
    digest = core.code_sha256(GOOD)
    responses = [json.dumps({"action": "evaluate", "code": GOOD}),
                 json.dumps({"action": "profile", "candidate_sha256": digest}),
                 json.dumps({"action": "select", "candidate_sha256": digest})]
    setup[3].update(max_evaluation_batches=1, max_individual_case_checks=1)
    backend = Backend(responses)
    run = make_session(tmp_path, setup, backend=backend)
    install_profiler(monkeypatch, run)
    outcome = policies.run_policy("dynamic", run)
    assert outcome.code == GOOD
    assert run.snapshot()["evaluation_batches"] == 1
    assert run.snapshot()["profiling"]["profile_calls"] == 1
    assert backend.calls == 3
    run.finish(outcome.code, status=outcome.status)
    report.read_completed_run(run.output_dir)


def test_policy_keeps_repeated_failure_after_weaker_same_hash_recheck(tmp_path, setup, monkeypatch):
    digest = core.code_sha256(GOOD)
    responses = [json.dumps({"action": "evaluate", "code": GOOD}),
                 json.dumps({"action": "profile", "candidate_sha256": digest}),
                 json.dumps({"action": "evaluate", "code": SECOND}),
                 json.dumps({"action": "evaluate", "code": GOOD})]
    setup[3].update(max_model_calls=4, max_evaluation_batches=3, max_individual_case_checks=3)
    run = make_session(tmp_path, setup, backend=Backend(responses))
    def fail(value):
        value.update(status="candidate_incorrect", qualified=False, candidate_correctness=False,
                     speedup_vs_oracle=None, timing_status="not_measured", triton_eligibility="not_checked",
                     cases=[{"case_id": run.identity["public_case_ids"][0], "status": "candidate_incorrect"}])
    install_profiler(monkeypatch, run, fail)
    outcome = policies.run_policy("dynamic", run)
    assert outcome.code == SECOND
    run.finish(outcome.code)
    report.read_completed_run(run.output_dir)


@pytest.mark.parametrize("method", ["fixed", "resampling"])
def test_static_policies_use_same_profile_cap_and_choose_best_measured_candidate(tmp_path, setup, monkeypatch, method):
    setup[3]["max_model_calls"] = 2
    run = make_session(tmp_path, setup, backend=Backend([GOOD, SECOND]))
    def scorer(task, code, oracle, **kwargs):
        return good_report(run.identity, core.code_sha256(code), ratio=2 if code == GOOD else 3)
    monkeypatch.setattr(scoring, "profile_candidate", scorer)
    outcome = policies.run_policy(method, run)
    assert outcome.code == SECOND
    assert run.snapshot()["profiling"]["profile_calls"] == 2
    result = run.finish(outcome.code)
    assert result["selected_candidate"]["profile"]["speedup_vs_oracle"] == 3
    report.read_completed_run(run.output_dir)


def test_manifest_paths_and_exact_task_coverage(tmp_path):
    (tmp_path / "oracle.py").write_text(GOOD)
    manifest = tmp_path / "profiles.json"
    manifest.write_text(json.dumps({"schema_version": 1, "max_profile_calls": 2,
                                   "settings": SETTINGS, "oracles": {"add": "oracle.py"}}))
    assert profiling.load_config(manifest, {"add"})["add"]["oracle_code"] == GOOD
    with pytest.raises(ValueError, match="exactly"):
        profiling.load_config(manifest, {"add", "matmul"})


@pytest.mark.parametrize("source", [
    "from local_helper import oracle\n" + GOOD,
    "from .helper import oracle\n" + GOOD,
    "import importlib\n" + GOOD,
    "helper = __import__('helper')\n" + GOOD,
    "loader = eval\n" + GOOD,
])
def test_oracle_cannot_silently_import_unpinned_helper(source):
    with pytest.raises(ValueError, match="self-contained|dynamic"):
        profiling.prepare({"oracle_code": source, "max_profile_calls": 1}, device="cuda")


def test_manifest_retains_exact_oracle_bytes(tmp_path):
    code = GOOD.replace("\n", "\r\n")
    (tmp_path / "oracle.py").write_bytes(code.encode())
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"schema_version": 1, "max_profile_calls": 1, "oracles": {"add": "oracle.py"}}))
    assert profiling.load_config(path, {"add"})["add"]["oracle_code"] == code


def test_profile_runner_resume_is_byte_identical_and_changed_settings_fail(tmp_path, setup, monkeypatch):
    pack_path, _, config, _ = setup
    plan = build_plan(pack_path, model="test-model", methods=["fixed"], operators=["add"],
                      repeats=1, max_model_calls=1, max_evaluations=1)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    output = tmp_path / "experiment"
    backends, profile_calls = [], []
    def factory(job):
        backend = Backend([GOOD])
        backends.append(backend)
        return backend
    def scorer(task, code, oracle, **kwargs):
        profile_calls.append(1)
        start = json.loads(next(output.glob("*/trace.jsonl")).read_text().splitlines()[0])
        return good_report(start["identity"], core.code_sha256(code))
    monkeypatch.setattr(scoring, "profile_candidate", scorer)
    summary = runner.execute_plan(plan_path, pack_path, output, factory, device="cuda", profiling={"add": config})
    assert summary["counts"]["public_correct"] == 1
    assert summary["usage"]["profiling"]["profile_calls"] == 1
    before = {str(path.relative_to(output)): path.read_bytes() for path in output.rglob("*") if path.is_file()}
    resumed = runner.execute_plan(plan_path, pack_path, output, factory, device="cuda", resume=True, profiling={"add": config})
    assert resumed == summary and profile_calls == [1] and backends[-1].calls == 0
    assert before == {str(path.relative_to(output)): path.read_bytes() for path in output.rglob("*") if path.is_file()}
    changed = {**config, "max_profile_calls": 1}
    with pytest.raises(ValueError, match="configuration changed"):
        runner.execute_plan(plan_path, pack_path, output, factory, device="cuda", resume=True, profiling={"add": changed})
    assert backends[-1].calls == 0 and profile_calls == [1]


def test_report_recomputes_speedup_even_after_trace_hash_is_refreshed(tmp_path, setup, monkeypatch):
    run = make_session(tmp_path, setup)
    install_profiler(monkeypatch, run)
    run.check(GOOD)
    run.profile(core.code_sha256(GOOD))
    result = run.finish(GOOD)
    records = [json.loads(line) for line in (run.output_dir / "trace.jsonl").read_text().splitlines()]
    for event in records:
        if event["event"] == "profile_finished":
            event["report"]["speedup_vs_oracle"] = 1e9
    result["selected_candidate"]["profile"]["speedup_vs_oracle"] = 1e9
    raw = "".join(json.dumps(row) + "\n" for row in records).encode()
    (run.output_dir / "trace.jsonl").write_bytes(raw)
    result["trace_sha256"] = hashlib.sha256(raw).hexdigest()
    (run.output_dir / "result.json").write_text(json.dumps(result))
    with pytest.raises(report.ReportError, match="speedup"):
        report.read_completed_run(run.output_dir)
