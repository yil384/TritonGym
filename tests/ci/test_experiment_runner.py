"""Integration checks for pinned plans, bounded execution, and safe resumption."""
import json

import pytest

from benchmark.experiments import runner
from benchmark.experiments.models import ModelReply
from benchmark.experiments.session import ExperimentSession, IdentityChanged
from benchmark.taskpacks import core
from scripts.plan_harness_experiments import build_plan


GOOD = "def triton_add(a, b):\n    return a + b\n"


class FakeBackend:
    def __init__(self, model, *, variant="one", interrupt=False):
        self.model, self.variant, self.interrupt = model, variant, interrupt
        self.calls = 0

    def identity(self):
        return {"provider": "fake", "model": self.model, "variant": self.variant}

    def complete(self, system, prompt):
        self.calls += 1
        if self.interrupt:
            raise KeyboardInterrupt("test interruption")
        return ModelReply(GOOD, {"input_tokens": 7, "output_tokens": 3, "reasoning_tokens": 0},
                          model=self.model, response_id="fake", stop_reason="stop")


def correct_checker(task, code, *, protocol_version, device, **kwargs):
    return {"status": "correct", "all_correct": True,
            "cases": [{"case_id": case["id"], "status": "correct", "mismatches": []} for case in task["cases"]],
            "task_id": task["id"], "protocol_version": protocol_version, "device": device,
            "candidate_sha256": core.code_sha256(code), **core.task_fingerprints(task),
            "case_count": len(task["cases"]), "latency_ms": None,
            "timing_status": "not_measured", "triton_eligibility": "not_checked"}


def setup_plan(tmp_path, *, repeats=1, methods=("fixed",), calls=2):
    pack = tmp_path / "pack.json"
    pack.write_bytes((core.REPO_ROOT / "benchmark/taskpacks/development.json").read_bytes())
    plan = build_plan(pack, model="test-model-exact", methods=methods, operators=("add",),
                      repeats=repeats, max_model_calls=calls, max_evaluations=calls)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path, pack, plan


def factory_list(backends, **kwargs):
    def factory(job):
        backend = FakeBackend(job["model"], **kwargs)
        backends.append(backend)
        return backend
    return factory


def test_plan_binds_public_inputs_budgets_and_family_partition(tmp_path):
    path, pack, plan = setup_plan(tmp_path)
    assert runner.load_plan(path, pack) == plan
    assert plan["reservation_totals"]["max_individual_case_checks"] == 8


@pytest.mark.parametrize("change", ["budget", "cases", "partition", "private", "reference"])
def test_edited_plan_fails_before_any_backend_is_created(tmp_path, change):
    path, pack, plan = setup_plan(tmp_path)
    if change == "budget":
        plan["jobs"][0]["limits"]["max_model_calls"] += 1
    elif change == "cases":
        plan["public_input_specs"]["add"][0]["id"] = "invented"
    elif change == "partition":
        plan["partitions"]["development"]["task_ids"].append("add")
    elif change == "private":
        plan["partitions"]["is_private_final_test"] = True
    else:
        plan["jobs"][0]["reference_sha256"] = "0" * 64
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        runner.execute_plan(path, pack, tmp_path / "runs", lambda job: pytest.fail("backend construction"))
    assert not (tmp_path / "runs").exists()


def test_resume_reuses_completed_run_without_additional_calls(tmp_path, monkeypatch):
    path, pack, plan = setup_plan(tmp_path)
    monkeypatch.setattr(core, "check_candidate", correct_checker)
    backends = []
    out = tmp_path / "runs"
    runner.execute_plan(path, pack, out, factory_list(backends))
    result_path = out / plan["jobs"][0]["run_id"] / "result.json"
    before = result_path.read_bytes()
    result = json.loads(before)
    assert result["usage"]["model_calls"] == 2
    assert result["usage"]["evaluation_batches"] == 2
    assert result["usage"]["individual_case_checks"] == 8
    assert result["usage"]["input_tokens"] == 14
    assert result["selected_candidate"]["public_correct"] is True
    assert result["scored_submission"] is False
    runner.execute_plan(path, pack, out, factory_list(backends), resume=True)
    assert [backend.calls for backend in backends] == [2, 0]
    assert result_path.read_bytes() == before


def test_changed_configuration_cannot_reuse_or_overwrite_results(tmp_path, monkeypatch):
    path, pack, plan = setup_plan(tmp_path)
    monkeypatch.setattr(core, "check_candidate", correct_checker)
    out, initial, resumed = tmp_path / "runs", [], []
    runner.execute_plan(path, pack, out, factory_list(initial))
    original = (out / "experiment.json").read_bytes()
    with pytest.raises(ValueError, match="configuration changed"):
        runner.execute_plan(path, pack, out, factory_list(resumed, variant="different"), resume=True)
    assert resumed[0].calls == 0
    assert (out / "experiment.json").read_bytes() == original


def test_tampered_submission_is_rejected_before_more_calls(tmp_path, monkeypatch):
    path, pack, plan = setup_plan(tmp_path)
    monkeypatch.setattr(core, "check_candidate", correct_checker)
    out, first, second = tmp_path / "runs", [], []
    runner.execute_plan(path, pack, out, factory_list(first))
    submission = out / plan["jobs"][0]["run_id"] / "submission.py"
    submission.write_text(GOOD + "# changed\n")
    with pytest.raises(ValueError):
        runner.execute_plan(path, pack, out, factory_list(second), resume=True)
    assert second[0].calls == 0


def test_interrupted_attempt_is_not_silently_rebilled(tmp_path):
    path, pack, plan = setup_plan(tmp_path)
    out, first, second = tmp_path / "runs", [], []
    with pytest.raises(KeyboardInterrupt):
        runner.execute_plan(path, pack, out, factory_list(first, interrupt=True))
    directory = out / plan["jobs"][0]["run_id"]
    assert not (directory / "result.json").exists()
    trace = (directory / "trace.jsonl").read_bytes()
    assert b"model_started" in trace
    with pytest.raises(ValueError, match="interrupted run"):
        runner.execute_plan(path, pack, out, factory_list(second), resume=True)
    assert first[0].calls == 1 and second[0].calls == 0
    assert (directory / "trace.jsonl").read_bytes() == trace


def test_pack_change_during_backend_construction_fails_before_execution(tmp_path):
    path, pack, plan = setup_plan(tmp_path)
    backend = FakeBackend(plan["jobs"][0]["model"])
    def factory(job):
        changed = json.loads(pack.read_text())
        changed["tasks"][0]["cases"][0]["seed"] += 1
        pack.write_text(json.dumps(changed))
        return backend
    with pytest.raises(IdentityChanged, match="validated plan"):
        runner.execute_plan(path, pack, tmp_path / "runs", factory)
    assert backend.calls == 0 and not (tmp_path / "runs").exists()


def test_pack_change_after_preflight_cannot_enter_policy(tmp_path, monkeypatch):
    path, pack, plan = setup_plan(tmp_path)
    backends = []
    def changed_session(*args, **kwargs):
        data = json.loads(pack.read_text())
        data["tasks"][0]["cases"][0]["seed"] += 1
        pack.write_text(json.dumps(data))
        return ExperimentSession(*args, **kwargs)
    monkeypatch.setattr(runner, "ExperimentSession", changed_session)
    monkeypatch.setattr(runner.policies, "run_policy", lambda *args: pytest.fail("policy entered"))
    with pytest.raises(IdentityChanged, match="after preflight"):
        runner.execute_plan(path, pack, tmp_path / "runs", factory_list(backends))
    assert backends[0].calls == 0


def test_partial_selection_can_resume_other_jobs_without_repeating_first(tmp_path, monkeypatch):
    path, pack, plan = setup_plan(tmp_path, repeats=2, calls=1)
    monkeypatch.setattr(core, "check_candidate", correct_checker)
    out, first, second = tmp_path / "runs", [], []
    ids = [job["run_id"] for job in plan["jobs"]]
    runner.execute_plan(path, pack, out, factory_list(first), run_ids=ids[:1])
    assert [backend.calls for backend in first] == [1, 0]
    runner.execute_plan(path, pack, out, factory_list(second), resume=True, run_ids=ids[1:])
    assert [backend.calls for backend in second] == [0, 1]
    assert all((out / run_id / "result.json").exists() for run_id in ids)


def test_scripted_fixture_cannot_be_labeled_as_model_experiment(tmp_path):
    path, pack, plan = setup_plan(tmp_path)
    fixture = core.REPO_ROOT / "examples/experiments/offline-candidates.json"
    with pytest.raises(ValueError, match="offline_smoke"):
        runner.execute_plan(path, pack, tmp_path / "runs", lambda job: runner.ScriptedBackend(fixture, job))
    assert not (tmp_path / "runs").exists()


def test_mixed_backend_config_is_rejected_before_first_model_call(tmp_path):
    path, pack, plan = setup_plan(tmp_path, repeats=2)
    backends = []
    def factory(job):
        backend = FakeBackend(job["model"], variant=f"decoding-{job['repeat']}")
        backends.append(backend)
        return backend
    with pytest.raises(ValueError, match="incompatible backend settings"):
        runner.execute_plan(path, pack, tmp_path / "runs", factory,
                            run_ids=[plan["jobs"][0]["run_id"]])
    assert all(backend.calls == 0 for backend in backends)
    assert not (tmp_path / "runs").exists()


def test_leader_is_not_silently_replaced_by_another_method(tmp_path, monkeypatch):
    from benchmark.experiments import leader_adapter
    path, pack, plan = setup_plan(tmp_path, methods=("leader",))
    monkeypatch.setattr(core, "check_candidate", correct_checker)
    entered = []
    original = leader_adapter.run_leader
    monkeypatch.setattr(leader_adapter, "run_leader", lambda session: entered.append(1) or original(session))
    def baseline(*args, **kwargs):
        pytest.fail("Leader dispatched to a baseline schedule")
    monkeypatch.setattr(runner.policies, "decode_source", baseline)
    monkeypatch.setattr(runner.policies, "decode_decision", baseline)
    backends = []
    runner.execute_plan(path, pack, tmp_path / "runs", factory_list(backends))
    assert entered == [1]
    result = json.loads((tmp_path / "runs" / plan["jobs"][0]["run_id"] / "result.json").read_text())
    assert result["identity"]["metadata"]["leader_adapter"]["label"] == "Leader-SS (shared-session adaptation)"


def test_cli_preview_neither_calls_provider_nor_creates_output(tmp_path, monkeypatch, capsys):
    path, pack, plan = setup_plan(tmp_path)
    monkeypatch.setattr(runner, "HTTPModelBackend", lambda provider, model, **kwargs: FakeBackend(model, interrupt=True))
    out = tmp_path / "runs"
    assert runner.main(["--plan", str(path), "--pack", str(pack), "--output", str(out),
                        "--provider", "deepseek"]) == 0
    assert json.loads(capsys.readouterr().out)["execution_status"] == "not_run"
    assert not out.exists()


def test_cli_model_failure_is_recorded_and_returns_nonzero(tmp_path, monkeypatch, capsys):
    path, pack, plan = setup_plan(tmp_path)
    def fail_request(self, system, prompt):
        raise RuntimeError("synthetic provider failure")
    monkeypatch.setattr(FakeBackend, "complete", fail_request)
    monkeypatch.setattr(runner, "HTTPModelBackend", lambda provider, model, **kwargs: FakeBackend(model))
    out = tmp_path / "runs"
    assert runner.main(["--plan", str(path), "--pack", str(pack), "--output", str(out),
                        "--provider", "deepseek", "--execute", "--device", "cpu"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["counts"]["model_error"] == 1
    assert json.loads((out / "summary.json").read_text())["usage"]["input_tokens"] is None
