"""Leader-SS shared-session adapter: ledger routing, decision rules, and evidence.

All model responses are scripted and checks are either scripted or real CPU
checks of PyTorch stand-ins. Nothing here is model-quality or GPU evidence.
"""
from __future__ import annotations

import copy
import hashlib
import json

import pytest

from benchmark.experiments import leader_adapter, policies, report, runner, session as session_module
from benchmark.experiments.leader_adapter import ANALYZE_SYSTEM, GENERATE_SYSTEM
from benchmark.experiments.models import ModelReply
from benchmark.experiments.session import ExperimentSession, SessionError
from benchmark.taskpacks import core, scoring
from scripts.plan_harness_experiments import build_plan
from tests.ci.test_experiment_profiling import RUNTIME, SETTINGS, good_report


# Leader's historical decode() strips surrounding whitespace, so sources have no final newline.
FIRST = "def triton_add(a, b):\n    return a + b"
SECOND = "def triton_add(a, b):\n    return b + a"
THIRD = "def triton_add(a, b):\n    return (a + b)"
FOURTH = "def triton_add(a, b):\n    return (b + a)"
ANALYSIS = "We should consider checking the dtype handling carefully here."
FIXTURE = core.REPO_ROOT / "examples/experiments/offline-candidates.json"


class Backend:
    def __init__(self, responses, *, model="scripted"):
        self.responses = list(responses)
        self.calls = []
        self.model_name = model

    def identity(self):
        return {"provider": "leader-test", "model": self.model_name, "automatic_retries": 0}

    def complete(self, system, prompt):
        self.calls.append({"system": system, "prompt": prompt})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return ModelReply(response, {"input_tokens": 3, "output_tokens": 5}, model=self.model_name)


class Checker:
    """Outcome per call: True (correct) or False (all cases wrong)."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, task, code, *, protocol_version, device, timeout=None, redact_env=()):
        self.calls.append(code)
        correct = self.outcomes.pop(0)
        status = "correct" if correct else "wrong"
        return {"status": status, "all_correct": correct,
                "cases": [{"case_id": case["id"], "status": status,
                           "mismatches": [] if correct else ["value mismatch"]} for case in task["cases"]],
                "task_id": task["id"], "candidate_sha256": core.code_sha256(code),
                "protocol_version": protocol_version, "device": device,
                "case_count": len(task["cases"]), **core.task_fingerprints(task)}


@pytest.fixture
def pack_path(tmp_path):
    pack = core.load_pack()
    task = core.load_task(pack, "add")
    first = copy.deepcopy(task["cases"][0])
    for arg in first["args"]:
        arg["shape"] = [2, 3]
    task["cases"] = [first]
    pack["tasks"] = [task]
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(pack))
    return path


def start(tmp_path, pack_path, monkeypatch, responses, outcomes, *, calls, evaluations=10, name="run"):
    backend, checker = Backend(responses), Checker(outcomes)
    monkeypatch.setattr(core, "check_candidate", checker)
    limits = {"max_model_calls": calls, "max_evaluation_batches": evaluations,
              "max_individual_case_checks": evaluations}
    session = ExperimentSession(pack_path, "add", backend, limits, tmp_path / name, name)
    return session, backend, checker


def events(session):
    return [json.loads(row) for row in (session.output_dir / "trace.jsonl").read_text().splitlines()]


def purposes(session):
    return [row["purpose"] for row in events(session) if row["event"] == "model_started"]


def actions(session, name):
    return [row["details"] for row in events(session) if row["event"] == "action" and row["action"] == name]


def finish_and_validate(session, outcome):
    session.finish(outcome.code, status=outcome.status)
    return report.read_completed_run(session.output_dir)


def test_prompts_and_historical_source_are_pinned():
    source = (core.REPO_ROOT / leader_adapter.HISTORICAL_SOURCE).read_text()
    for literal in (GENERATE_SYSTEM, ANALYZE_SYSTEM, leader_adapter.DEFAULT_INSTRUCTIONS):
        assert literal in source
    assert leader_adapter.historical_source_status() == (leader_adapter.HISTORICAL_SOURCE_SHA256, None)
    identity = leader_adapter.adapter_identity()
    canonical = json.dumps(identity["config"], sort_keys=True, separators=(",", ":")).encode()
    assert identity["config_sha256"] == hashlib.sha256(canonical).hexdigest()
    assert identity["label"] == report.LEADER_LABEL == leader_adapter.LABEL
    assert "leader" in policies.ALL_METHODS and "leader" not in policies.METHODS


def test_changed_historical_source_refuses_to_run(tmp_path, pack_path, monkeypatch):
    monkeypatch.setattr(leader_adapter, "HISTORICAL_SOURCE_SHA256", "0" * 64)
    session, backend, checker = start(tmp_path, pack_path, monkeypatch, [], [], calls=2)
    with pytest.raises(SessionError, match="historical Leader source changed"):
        policies.run_policy("leader", session)
    assert backend.calls == [] and checker.calls == []


def test_workflow_routes_every_call_through_session_in_historical_order(tmp_path, pack_path, monkeypatch):
    responses = [ANALYSIS, FIRST, ANALYSIS, SECOND, ANALYSIS, FIRST]
    session, backend, checker = start(tmp_path, pack_path, monkeypatch, responses, [False, True, True], calls=6)
    outcome = policies.run_policy("leader", session)
    # Failure -> analysis; success -> optimization analysis; analysis repeats while errors exist.
    assert purposes(session) == ["leader_analysis", "leader_generate", "leader_analysis", "leader_generate",
                                 "leader_optimization_analysis", "leader_analysis"]
    assert [call["system"] for call in backend.calls] == [ANALYZE_SYSTEM, GENERATE_SYSTEM, ANALYZE_SYSTEM,
                                                          GENERATE_SYSTEM, ANALYZE_SYSTEM, ANALYZE_SYSTEM]
    assert checker.calls == [FIRST, SECOND]
    assert "Fix the error: status=wrong" in backend.calls[3]["prompt"]
    assert "Optimize for better performance. Current latency: unknown ms." in backend.calls[5]["prompt"]
    assert '"entry_point": "triton_add"' in backend.calls[1]["prompt"]
    assert outcome.code == SECOND and outcome.reason == "model_budget_exhausted"
    assert outcome.steps == 6 == session.snapshot()["model_calls"]
    starts = actions(session, "leader_adapter_started")
    assert starts == [{"label": leader_adapter.LABEL, "historical_source_sha256": leader_adapter.HISTORICAL_SOURCE_SHA256,
                       "config_sha256": leader_adapter.adapter_identity()["config_sha256"]}]
    assert all(step["step"] != "web_search" for step in actions(session, "leader_step"))
    result = finish_and_validate(session, outcome)
    assert result["selected_candidate"]["public_correct"] is True


def test_workflow_ends_after_max_iterations_without_extra_calls(tmp_path, pack_path, monkeypatch):
    responses = [ANALYSIS, FIRST, ANALYSIS, SECOND, ANALYSIS, THIRD, ANALYSIS, FOURTH]
    session, backend, checker = start(tmp_path, pack_path, monkeypatch, responses, [True] * 4, calls=20)
    outcome = policies.run_policy("leader", session)
    # The fourth success is the last iteration: the historical workflow breaks instead of analyzing.
    assert outcome.reason == "leader_workflow_finished" and outcome.code == FIRST
    assert len(backend.calls) == 8 and session.snapshot()["model_calls"] == 8
    assert len(checker.calls) == 4
    finish_and_validate(session, outcome)


def test_model_budget_exhaustion_mid_plan_stops_without_unbudgeted_work(tmp_path, pack_path, monkeypatch):
    session, backend, checker = start(tmp_path, pack_path, monkeypatch, [ANALYSIS], [], calls=1)
    outcome = policies.run_policy("leader", session)
    assert outcome.code is None and outcome.reason == "model_budget_exhausted"
    assert len(backend.calls) == 1 and checker.calls == []
    assert any(row["event"] == "budget_denied" and row["resource"] == "model_calls" for row in events(session))
    finish_and_validate(session, outcome)


def test_evaluation_budget_exhaustion_never_selects_unchecked_code(tmp_path, pack_path, monkeypatch):
    session, backend, checker = start(tmp_path, pack_path, monkeypatch, [ANALYSIS, FIRST, ANALYSIS, SECOND],
                                      [False], calls=6, evaluations=1)
    outcome = policies.run_policy("leader", session)
    assert outcome.reason == "evaluation_budget_exhausted"
    assert checker.calls == [FIRST] and outcome.code == FIRST
    # Like the baseline policies, no model call is spent once no check can follow it.
    assert len(backend.calls) == 2 == session.snapshot()["model_calls"]
    assert purposes(session) == ["leader_analysis", "leader_generate"]
    result = finish_and_validate(session, outcome)
    assert result["selected_candidate"]["candidate_sha256"] == core.code_sha256(FIRST)
    assert result["selected_candidate"]["public_correct"] is False


def test_check_cap_stops_before_optimization_analysis(tmp_path, pack_path, monkeypatch):
    session, backend, checker = start(tmp_path, pack_path, monkeypatch, [ANALYSIS, FIRST, ANALYSIS],
                                      [True], calls=6, evaluations=1)
    outcome = policies.run_policy("leader", session)
    assert outcome.reason == "evaluation_budget_exhausted" and outcome.code == FIRST
    assert checker.calls == [FIRST] and len(backend.calls) == 2 == session.snapshot()["model_calls"]
    assert "leader_optimization_analysis" not in purposes(session)
    assert finish_and_validate(session, outcome)["selected_candidate"]["public_correct"] is True


def test_case_check_cap_below_case_count_stops_before_any_call(tmp_path, pack_path, monkeypatch):
    pack = json.loads(pack_path.read_text())
    second = copy.deepcopy(pack["tasks"][0]["cases"][0])
    second["id"] = second["id"] + "-second"
    pack["tasks"][0]["cases"].append(second)
    pack_path.write_text(json.dumps(pack))
    backend, checker = Backend([ANALYSIS]), Checker([])
    monkeypatch.setattr(core, "check_candidate", checker)
    limits = {"max_model_calls": 4, "max_evaluation_batches": 2, "max_individual_case_checks": 1}
    session = ExperimentSession(pack_path, "add", backend, limits, tmp_path / "run", "run")
    outcome = policies.run_policy("leader", session)
    assert outcome.reason == "evaluation_budget_exhausted" and outcome.code is None
    assert backend.calls == [] and checker.calls == []


_PROMPT_SCRIPT = """
import hashlib, json
from benchmark.experiments.leader_adapter import _HistoricalPrompts
context = {"torch_code": json.dumps({"a": 1}), "instructions": "x", "error_history": ["boom"],
           "iteration": 1, "analysis": "y", "recommendations": ["r"], "current_code": "c",
           "search_results": [], "previous_diff": "d"}
print(hashlib.sha256(_HistoricalPrompts()._build_analysis_prompt(context).encode()).hexdigest())
"""


def test_analysis_prompt_bytes_do_not_depend_on_hash_seed():
    import os
    import subprocess
    import sys

    digests = set()
    for seed in ("1", "2", "3", "4"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "CUDA_VISIBLE_DEVICES": ""}
        done = subprocess.run([sys.executable, "-c", _PROMPT_SCRIPT], cwd=core.REPO_ROOT, env=env,
                              capture_output=True, text=True, timeout=120, check=True)
        digests.add(done.stdout.strip())
    assert len(digests) == 1


def test_analysis_context_uses_every_historical_field_in_fixed_order():
    base = leader_adapter.LeaderAgent._make_context_serializable
    context = {key: "v" for key in leader_adapter.CONTEXT_KEY_ORDER}
    context.update(torch_code="t", error_history=[], extra="dropped")
    historical = base(leader_adapter._HistoricalPrompts(), context)
    ordered = leader_adapter._HistoricalPrompts()._make_context_serializable(context)
    assert ordered == historical  # Same keys and values; only the order is fixed.
    assert tuple(ordered) == leader_adapter.CONTEXT_KEY_ORDER
    assert leader_adapter.FROZEN_CONFIG["analysis_context_key_order"] == list(leader_adapter.CONTEXT_KEY_ORDER)


@pytest.mark.parametrize("malformed", ["I am unable to write this kernel.", "``````", ""])
def test_malformed_generation_consumes_its_call_without_a_check(tmp_path, pack_path, monkeypatch, malformed):
    session, backend, checker = start(tmp_path, pack_path, monkeypatch, [ANALYSIS, malformed], [], calls=2)
    outcome = policies.run_policy("leader", session)
    assert checker.calls == [] and outcome.code is None
    assert session.snapshot()["model_calls"] == len(backend.calls) == 2
    assert session.snapshot()["evaluation_batches"] == 0
    assert len(actions(session, "leader_invalid_generation")) == 1
    finish_and_validate(session, outcome)


def test_precheck_failure_feeds_historical_error_text(tmp_path, pack_path, monkeypatch):
    session, backend, _ = start(tmp_path, pack_path, monkeypatch,
                                [ANALYSIS, "x = 1", ANALYSIS, FIRST, ANALYSIS], [True], calls=5)
    policies.run_policy("leader", session)
    assert "Fix the error: Code doesn't contain function definition" in backend.calls[3]["prompt"]


def test_provider_failure_is_charged_once_and_not_retried(tmp_path, pack_path, monkeypatch):
    responses = [ANALYSIS, RuntimeError("provider down"), FIRST, ANALYSIS]
    session, backend, checker = start(tmp_path, pack_path, monkeypatch, responses, [True], calls=4)
    outcome = policies.run_policy("leader", session)
    snapshot = session.snapshot()
    assert len(backend.calls) == snapshot["model_calls"] == 4 and snapshot["model_calls_failed"] == 1
    assert snapshot["input_tokens_unknown_calls"] == 1
    assert actions(session, "leader_model_call_failed")[0]["kind"] == "RuntimeError"
    assert checker.calls == [FIRST] and outcome.code == FIRST and outcome.status == "completed"
    finish_and_validate(session, outcome)


def test_all_failed_model_calls_report_model_error(tmp_path, pack_path, monkeypatch):
    session, backend, checker = start(tmp_path, pack_path, monkeypatch, [RuntimeError("down")] * 3, [], calls=3)
    outcome = policies.run_policy("leader", session)
    assert outcome.status == "model_error" and outcome.code is None and checker.calls == []
    assert len(backend.calls) == 3
    finish_and_validate(session, outcome)


def test_selects_still_correct_checked_candidate_by_exact_hash(tmp_path, pack_path, monkeypatch):
    # FIRST passes, then the same bytes fail a recheck; SECOND passes later.
    responses = [ANALYSIS, FIRST, ANALYSIS, FIRST, ANALYSIS, SECOND, ANALYSIS]
    session, _, checker = start(tmp_path, pack_path, monkeypatch, responses, [True, False, True], calls=7)
    outcome = policies.run_policy("leader", session)
    assert checker.calls == [FIRST, FIRST, SECOND]
    assert outcome.code == SECOND
    result = finish_and_validate(session, outcome)
    assert result["selected_candidate"]["candidate_sha256"] == core.code_sha256(SECOND)
    assert result["selected_candidate"]["public_correct"] is True


def test_first_correct_candidate_wins_without_timing(tmp_path, pack_path, monkeypatch):
    session, _, _ = start(tmp_path, pack_path, monkeypatch, [ANALYSIS, FIRST, ANALYSIS, SECOND, ANALYSIS],
                          [True, True], calls=5)
    outcome = policies.run_policy("leader", session)
    assert outcome.code == FIRST


@pytest.fixture
def cuda_mock(monkeypatch):
    monkeypatch.setattr(session_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(session_module, "_runtime", lambda device: {**RUNTIME, "device": device})


def test_profiles_only_publicly_correct_candidates_and_prefers_lower_latency(tmp_path, pack_path, monkeypatch,
                                                                             cuda_mock):
    third = THIRD
    responses = [ANALYSIS, FIRST, ANALYSIS, SECOND, ANALYSIS, ANALYSIS, third]
    backend, checker = Backend(responses), Checker([False, True, True])
    monkeypatch.setattr(core, "check_candidate", checker)
    limits = {"max_model_calls": 7, "max_evaluation_batches": 5, "max_individual_case_checks": 5}
    session = ExperimentSession(pack_path, "add", backend, limits, tmp_path / "prof", "prof", device="cuda",
                                profiling={"oracle_code": FIRST, "max_profile_calls": 3, "settings": SETTINGS})
    profiled = []

    def scorer(task, code, oracle, **kwargs):
        profiled.append(code)
        result = good_report(session.identity, core.code_sha256(code), ratio=2 if code == SECOND else 4)
        # The synthetic report keeps candidate latency at 1 ms; scale it so the third is faster.
        if code == third:
            for row in result["cases"]:
                row["candidate_timing"].update(samples_ms=[0.5] * SETTINGS["measured_iterations"], median_ms=0.5,
                                               q1_ms=0.5, q3_ms=0.5)
                row["oracle_timing"].update(samples_ms=[2] * SETTINGS["measured_iterations"], median_ms=2,
                                            q1_ms=2, q3_ms=2)
            result["work"]["sampled_gpu_ms"] = 2.5 * SETTINGS["measured_iterations"] * len(result["cases"])
        return result

    monkeypatch.setattr(scoring, "profile_candidate", scorer)
    outcome = policies.run_policy("leader", session)
    assert profiled == [SECOND, third]  # FIRST was publicly wrong and never profiled.
    assert session.snapshot()["profiling"]["profile_calls"] == 2
    assert "Current latency: 1.0 ms" in backend.calls[5]["prompt"]
    assert outcome.code == third
    result = finish_and_validate(session, outcome)
    assert result["selected_candidate"]["profile"]["qualified"] is True


def test_repeated_call_profile_failure_becomes_error_feedback(tmp_path, pack_path, monkeypatch, cuda_mock):
    responses = [ANALYSIS, FIRST, ANALYSIS, SECOND, ANALYSIS]
    backend, checker = Backend(responses), Checker([True, True])
    monkeypatch.setattr(core, "check_candidate", checker)
    limits = {"max_model_calls": 5, "max_evaluation_batches": 5, "max_individual_case_checks": 5}
    session = ExperimentSession(pack_path, "add", backend, limits, tmp_path / "bad", "bad", device="cuda",
                                profiling={"oracle_code": FIRST, "max_profile_calls": 1, "settings": SETTINGS})

    def scorer(task, code, oracle, **kwargs):
        result = good_report(session.identity, core.code_sha256(code))
        result.update(status="candidate_incorrect", qualified=False, candidate_correctness=False,
                      speedup_vs_oracle=None, timing_status="not_measured", triton_eligibility="not_checked",
                      cases=[{"case_id": session.identity["public_case_ids"][0], "status": "candidate_incorrect"}])
        return result

    monkeypatch.setattr(scoring, "profile_candidate", scorer)
    outcome = policies.run_policy("leader", session)
    assert "Fix the error: public profile found repeated-call incorrect output" in backend.calls[3]["prompt"]
    # The profile cap is spent, so SECOND is accepted on public correctness alone.
    assert outcome.code == SECOND
    finish_and_validate(session, outcome)


def _plan(tmp_path, methods, *, operators=("add",), calls=6, evaluations=4):
    pack = tmp_path / "pack.json"
    pack.write_bytes((core.REPO_ROOT / "benchmark/taskpacks/development.json").read_bytes())
    plan = build_plan(pack, model="scripted-smoke", methods=methods, operators=operators, repeats=1,
                      max_model_calls=calls, max_evaluations=evaluations)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path, pack, plan


def test_default_plan_excludes_leader_and_leader_is_opt_in(tmp_path):
    pack = core.REPO_ROOT / "benchmark/taskpacks/development.json"
    default = build_plan(pack, model="m")
    explicit = build_plan(pack, model="m", methods=("dynamic", "fixed", "resampling"))
    assert default == explicit and {job["method"] for job in default["jobs"]} == {"dynamic", "fixed", "resampling"}
    assert len(default["jobs"]) == 27
    with_leader = build_plan(pack, model="m", methods=("dynamic", "fixed", "resampling", "leader"))
    assert len(with_leader["jobs"]) == 36
    assert [job for job in with_leader["jobs"] if job["method"] != "leader"][0]["limits"] == default["jobs"][0]["limits"]


def test_runner_refuses_changed_historical_source_before_backends(tmp_path, monkeypatch):
    path, pack, _ = _plan(tmp_path, ("leader",))
    monkeypatch.setattr(leader_adapter, "HISTORICAL_SOURCE_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="historical Leader source changed"):
        runner.execute_plan(path, pack, tmp_path / "runs", lambda job: pytest.fail("backend constructed"))
    assert not (tmp_path / "runs").exists()


def test_leader_resume_identity_is_frozen(tmp_path, monkeypatch):
    path, pack, plan = _plan(tmp_path, ("leader",))
    monkeypatch.setattr(core, "check_candidate", Checker([False, True, True, True]))
    out = tmp_path / "runs"
    backends = []

    def factory(job):
        backends.append(runner.ScriptedBackend(FIXTURE, job))
        return backends[-1]

    runner.execute_plan(path, pack, out, factory, execution_mode="offline_smoke")
    run_dir = out / plan["jobs"][0]["run_id"]
    result = json.loads((run_dir / "result.json").read_text())
    assert result["identity"]["metadata"]["leader_adapter"] == leader_adapter.adapter_identity()
    before = (run_dir / "result.json").read_bytes()
    runner.execute_plan(path, pack, out, factory, execution_mode="offline_smoke", resume=True)
    assert [backend.calls for backend in backends] == [6, 0]
    assert (run_dir / "result.json").read_bytes() == before
    # A changed frozen control configuration is a different run identity.
    monkeypatch.setitem(leader_adapter.FROZEN_CONFIG, "max_iterations", 5)
    with pytest.raises(ValueError, match="identity changed"):
        runner.execute_plan(path, pack, out, factory, execution_mode="offline_smoke", resume=True)
    assert backends[-1].calls == 0


def test_report_binds_leader_metadata_to_its_trace(tmp_path, monkeypatch):
    path, pack, plan = _plan(tmp_path, ("fixed", "leader"))
    monkeypatch.setattr(core, "check_candidate", Checker([False, True, False, True] + [True] * 4))
    out = tmp_path / "runs"
    runner.execute_plan(path, pack, out, lambda job: runner.ScriptedBackend(FIXTURE, job),
                        execution_mode="offline_smoke")
    fixed, leader = (report.read_completed_run(out / job["run_id"]) for job in plan["jobs"])
    records = [json.loads(line) for line in (out / plan["jobs"][1]["run_id"] / "trace.jsonl").read_text().splitlines()]
    with pytest.raises(report.ReportError, match="non-Leader"):
        report._method_binding({"metadata": {**fixed["identity"]["metadata"],
                                             "leader_adapter": leader["identity"]["metadata"]["leader_adapter"]}}, records)
    tampered = copy.deepcopy(leader["identity"])
    tampered["metadata"]["leader_adapter"]["config"]["max_iterations"] = 9
    with pytest.raises(report.ReportError, match="hash differs"):
        report._method_binding(tampered, records)
    with pytest.raises(report.ReportError, match="frozen configuration record"):
        report._method_binding(leader["identity"], [records[0], *records[2:]])
    missing = copy.deepcopy(leader["identity"])
    del missing["metadata"]["leader_adapter"]
    with pytest.raises(report.ReportError, match="frozen adapter identity"):
        report._method_binding(missing, records)


def test_four_method_scripted_smoke_validates_in_reporter(tmp_path):
    """3 tasks x 4 methods with real CPU checks of PyTorch stand-ins (offline wiring only)."""
    methods = ("dynamic", "fixed", "resampling", "leader")
    path, pack, plan = _plan(tmp_path, methods, operators=("add", "log_softmax", "matmul"))
    out = tmp_path / "runs"
    summary = runner.execute_plan(path, pack, out, lambda job: runner.ScriptedBackend(FIXTURE, job),
                                  execution_mode="offline_smoke")
    assert summary["execution_mode"] == "offline_smoke" and summary["counts"]["planned"] == 12
    assert summary["counts"]["completed"] == 12 and summary["counts"]["public_correct"] == 12
    assert summary["leader_adapter"]["config_sha256"] == leader_adapter.adapter_identity()["config_sha256"]
    groups = {group["method"]: group for group in summary["groups"]}
    assert set(groups) == set(methods)
    # Matched caps: every method ran under the same per-run limits and signature.
    assert {json.dumps(job["limits"], sort_keys=True) for job in plan["jobs"] if job["task"] == "add"} == {
        json.dumps(plan["jobs"][0]["limits"], sort_keys=True)}
    assert groups["leader"]["usage"]["model_calls"] == 18  # 6 per task: analysis/generation/optimization calls.
    assert "Leader-SS (shared-session adaptation)" in (out / "summary.md").read_text()
    for job in plan["jobs"]:
        report.read_completed_run(out / job["run_id"], expected_job=job)
