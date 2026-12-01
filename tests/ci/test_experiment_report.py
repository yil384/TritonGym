"""Evidence-integrity and accounting checks; model/checker behavior is mocked."""
import copy
import hashlib
import json

import pytest

from benchmark.experiments.models import ModelReply
from benchmark.experiments.report import ReportError, comparison_signatures, read_completed_run, write_summary
from benchmark.experiments.session import BudgetExceeded, ExperimentSession, ModelCallError, SessionError
from benchmark.taskpacks import core
from scripts.plan_harness_experiments import build_plan, digest


CODE = "def triton_add(a, b):\n    return a + b\n"


class Backend:
    def __init__(self, model, *, fail=False, usage=None, configuration=None):
        self.model, self.fail = model, fail
        self.usage = {"input_tokens": 2, "output_tokens": 1} if usage is None else usage
        self.configuration = configuration or {}

    def identity(self):
        return {"provider": "test", "model": self.model, **self.configuration}

    def complete(self, system, prompt):
        if self.fail:
            raise RuntimeError("mock unavailable")
        return ModelReply(CODE, self.usage, model="reported-version", response_id="response")


@pytest.fixture
def pack(tmp_path):
    source = core.load_pack()
    task = core.load_task(source, "add")
    task["cases"] = task["cases"][:1]
    for arg in task["cases"][0]["args"]:
        arg["shape"] = [2, 3]
    source["tasks"] = [task]
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(source))
    return path


@pytest.fixture
def plan(pack):
    return build_plan(pack, model="requested-version", operators=["add"], repeats=2,
                      max_model_calls=2, max_evaluations=2)


def checker(status):
    def check(task, code, *, protocol_version, device, timeout, redact_env=()):
        passed = status == "correct"
        cases = [{"case_id": case["id"], "status": status} for case in task["cases"]]
        if status in {"timeout", "compile_error"}:
            cases = []
        return {"status": status, "all_correct": passed, "cases": cases,
                "task_id": task["id"], "candidate_sha256": core.code_sha256(code),
                "case_count": len(task["cases"]), "protocol_version": protocol_version,
                "device": device, **core.task_fingerprints(task)}
    return check


def session_for(pack, job, root, *, fail=False, mode="offline_smoke", usage=None, configuration=None):
    return ExperimentSession(pack, job["task"], Backend(job["model"], fail=fail, usage=usage, configuration=configuration),
                             job["limits"], root / job["run_id"], job["run_id"],
                             metadata={"job": job, "execution_mode": mode,
                                       "source_sha256": {"test_runner": "a" * 64}, "plan_sha256": "b" * 64})


def complete(pack, job, root, monkeypatch, *, outcome="correct", mode="offline_smoke", usage=None, configuration=None):
    session = session_for(pack, job, root, fail=outcome == "model_error", mode=mode,
                          usage=usage, configuration=configuration)
    if outcome == "model_error":
        with pytest.raises(ModelCallError):
            session.model("system", "prompt")
        result = session.finish(None, status="model_error")
    else:
        monkeypatch.setattr(core, "check_candidate", checker(outcome))
        session.model("system", "prompt")
        session.check(CODE)
        result = session.finish(CODE)
    return session, result


def rewrite(directory, *, result_change=None, trace_change=None):
    result = json.loads((directory / "result.json").read_text())
    if trace_change:
        records = [json.loads(line) for line in (directory / "trace.jsonl").read_text().splitlines()]
        trace_change(records)
        encoded = ("\n".join(json.dumps(row, sort_keys=True) for row in records) + "\n").encode()
        (directory / "trace.jsonl").write_bytes(encoded)
        result["trace_sha256"] = hashlib.sha256(encoded).hexdigest()
    if result_change:
        result_change(result)
    (directory / "result.json").write_text(json.dumps(result))


def test_completed_run_binds_identity_trace_and_frozen_submission(tmp_path, pack, plan, monkeypatch):
    session, result = complete(pack, plan["jobs"][0], tmp_path / "runs", monkeypatch)
    assert read_completed_run(session.output_dir, expected_identity=session.identity,
                              expected_job=plan["jobs"][0]) == result
    assert result["selected_candidate"]["public_correct"]
    assert result["usage"]["input_tokens"] == 2
    assert result["usage"]["reasoning_tokens"] is None


def test_expected_identity_and_job_changes_are_rejected(tmp_path, pack, plan, monkeypatch):
    session, _ = complete(pack, plan["jobs"][0], tmp_path / "runs", monkeypatch)
    changed = session.identity
    changed["backend"]["model"] = "another-model"
    with pytest.raises(ReportError, match="identity changed"):
        read_completed_run(session.output_dir, expected_identity=changed)
    job = copy.deepcopy(plan["jobs"][0])
    job["pack_sha256"] = "a" * 64
    with pytest.raises(ReportError, match="planned job"):
        read_completed_run(session.output_dir, expected_job=job)


@pytest.mark.parametrize("field", ["identity_sha256", "trace_sha256"])
def test_plain_hash_tampering_is_rejected(tmp_path, pack, plan, monkeypatch, field):
    session, _ = complete(pack, plan["jobs"][0], tmp_path / "runs", monkeypatch)
    rewrite(session.output_dir, result_change=lambda result: result.update({field: "0" * 64}))
    with pytest.raises(ReportError, match="hash differs"):
        read_completed_run(session.output_dir)


def test_rehashed_sequence_tampering_is_rejected(tmp_path, pack, plan, monkeypatch):
    session, _ = complete(pack, plan["jobs"][0], tmp_path / "runs", monkeypatch)
    rewrite(session.output_dir, trace_change=lambda records: records[2].update(sequence=99))
    with pytest.raises(ReportError, match="sequence"):
        read_completed_run(session.output_dir)


def test_rehashed_usage_cannot_erase_calls(tmp_path, pack, plan, monkeypatch):
    session, _ = complete(pack, plan["jobs"][0], tmp_path / "runs", monkeypatch)
    rewrite(session.output_dir,
            trace_change=lambda rows: rows[-1]["usage"].update(model_calls=0),
            result_change=lambda result: result["usage"].update(model_calls=0))
    with pytest.raises(ReportError, match="accounting differs"):
        read_completed_run(session.output_dir)


def test_rehashed_unfinished_attempt_is_not_completed(tmp_path, pack, plan, monkeypatch):
    session, _ = complete(pack, plan["jobs"][0], tmp_path / "runs", monkeypatch)
    def alter(rows):
        rows[:] = [row for row in rows if row["event"] != "check_finished"]
        for i, row in enumerate(rows):
            row["sequence"] = i
    rewrite(session.output_dir, trace_change=alter)
    with pytest.raises(ReportError, match="unfinished attempt"):
        read_completed_run(session.output_dir)


def test_selected_check_must_be_latest_for_that_source(tmp_path, pack, plan, monkeypatch):
    session = session_for(pack, plan["jobs"][0], tmp_path / "runs")
    monkeypatch.setattr(core, "check_candidate", checker("correct"))
    first = session.check(CODE)
    monkeypatch.setattr(core, "check_candidate", checker("wrong"))
    session.check(CODE)
    session.finish(CODE)
    assert read_completed_run(session.output_dir)["selected_candidate"]["public_correct"] is False
    rewrite(session.output_dir, result_change=lambda result: result["selected_candidate"].update(check=first, public_correct=True))
    with pytest.raises(ReportError, match="latest recorded check"):
        read_completed_run(session.output_dir)


@pytest.mark.parametrize("artifact", ["source_path", "submission_path"])
def test_changed_candidate_or_submission_bytes_are_rejected(tmp_path, pack, plan, monkeypatch, artifact):
    session, result = complete(pack, plan["jobs"][0], tmp_path / "runs", monkeypatch)
    (session.output_dir / result["selected_candidate"][artifact]).write_text(CODE + "# changed\n")
    with pytest.raises(ReportError, match="differs"):
        read_completed_run(session.output_dir)


def test_symlinked_candidate_cannot_escape_run_directory(tmp_path, pack, plan, monkeypatch):
    session, result = complete(pack, plan["jobs"][0], tmp_path / "runs", monkeypatch)
    outside = tmp_path / "outside.py"
    outside.write_text(CODE)
    path = session.output_dir / result["selected_candidate"]["source_path"]
    path.unlink()
    path.symlink_to(outside)
    with pytest.raises(ReportError, match="escapes"):
        read_completed_run(session.output_dir)


def test_reference_error_cannot_be_relabeled_completed(tmp_path, pack, plan, monkeypatch):
    session, result = complete(pack, plan["jobs"][0], tmp_path / "runs", monkeypatch, outcome="reference_error")
    assert result["status"] == "evaluator_error"
    rewrite(session.output_dir, trace_change=lambda rows: rows[-1].update(status="completed"),
            result_change=lambda result: result.update(status="completed"))
    with pytest.raises(ReportError, match="relabeled"):
        read_completed_run(session.output_dir)


def test_model_failure_and_unknown_tokens_reconcile(tmp_path, pack, plan, monkeypatch):
    session, result = complete(pack, plan["jobs"][0], tmp_path / "runs", monkeypatch, outcome="model_error")
    assert read_completed_run(session.output_dir) == result
    assert result["usage"]["model_calls"] == 1 and result["usage"]["input_tokens"] is None


def test_invalid_source_and_uncalled_model_attempt_consume_budget(tmp_path, pack, plan):
    session = session_for(pack, plan["jobs"][0], tmp_path / "runs")
    with pytest.raises(ModelCallError):
        session.model(None, "invalid request")
    with pytest.raises(SessionError):
        session.check("")
    result = session.finish(None)
    assert read_completed_run(session.output_dir) == result
    assert result["usage"]["evaluation_failures"] == 1
    assert result["usage"]["individual_case_checks"] == 1
    assert result["usage"]["input_tokens"] == 0


def test_budget_denial_is_not_an_extra_attempt(tmp_path, pack, plan):
    session = session_for(pack, plan["jobs"][0], tmp_path / "runs")
    session.model("", "one")
    session.model("", "two")
    with pytest.raises(BudgetExceeded):
        session.model("", "three")
    result = session.finish(None)
    assert read_completed_run(session.output_dir) == result
    assert result["usage"]["model_calls"] == 2


def test_nonfinite_json_is_rejected_even_when_number_overflows(tmp_path, pack, plan, monkeypatch):
    session, _ = complete(pack, plan["jobs"][0], tmp_path / "runs", monkeypatch)
    path = session.output_dir / "result.json"
    path.write_text(path.read_text().replace('"schema_version": 1', '"schema_version": 1e999', 1))
    with pytest.raises(ReportError, match="nonfinite"):
        read_completed_run(session.output_dir)


def test_summary_keeps_failures_missing_runs_and_unknown_costs_distinct(tmp_path, pack, plan, monkeypatch):
    root = tmp_path / "runs"
    for job, outcome in zip(plan["jobs"][:4], ["correct", "wrong", "reference_error", "model_error"]):
        complete(pack, job, root, monkeypatch, outcome=outcome)
    (root / plan["jobs"][4]["run_id"]).mkdir()
    summary = write_summary(plan, root)
    assert summary["counts"] == {"planned": 6, "completed": 4, "public_correct": 1,
        "candidate_failed": 1, "evaluator_error": 1, "model_error": 1, "interrupted": 1, "not_run": 1}
    assert summary["usage"]["known_model_calls"] == 4
    assert summary["usage"]["model_calls"] is None
    assert summary["usage"]["known_evaluation_batches"] == 3
    assert summary["usage"]["known_case_results_returned"] == 3
    assert summary["usage"]["input_tokens"] is None
    assert summary["usage"]["known_input_tokens"] == 6
    assert summary["execution_mode"] == "offline_smoke" and summary["scored_submission"] is False
    assert "OFFLINE SMOKE" in (root / "summary.md").read_text()
    assert "unknown" in (root / "summary.md").read_text()
    assert summary == json.loads((root / "summary.json").read_text())
    assert len(summary["groups"]) == 3


def test_summary_uses_zero_only_for_no_executed_attempts(tmp_path, plan):
    summary = write_summary(plan, tmp_path / "runs")
    assert summary["counts"]["not_run"] == 6
    assert summary["usage"]["model_calls"] == 0 and summary["usage"]["input_tokens"] == 0
    assert summary["execution_mode"] == "no_completed_runs"


def test_summary_rejects_present_broken_evidence(tmp_path, plan):
    root = tmp_path / "runs"
    directory = root / plan["jobs"][0]["run_id"]
    directory.mkdir(parents=True)
    (directory / "result.json").write_text("broken")
    with pytest.raises(ReportError):
        write_summary(plan, root)
    assert not (root / "summary.json").exists()


def test_summary_rejects_broken_result_symlink_instead_of_hiding_it(tmp_path, plan):
    root = tmp_path / "runs"
    directory = root / plan["jobs"][0]["run_id"]
    directory.mkdir(parents=True)
    (directory / "result.json").symlink_to(directory / "absent.json")
    with pytest.raises(ReportError, match="missing"):
        write_summary(plan, root)


def test_summary_rejects_mix_of_scripted_and_model_results(tmp_path, pack, plan, monkeypatch):
    root = tmp_path / "runs"
    complete(pack, plan["jobs"][0], root, monkeypatch)
    complete(pack, plan["jobs"][1], root, monkeypatch, mode="model_experiment")
    with pytest.raises(ReportError, match="cannot aggregate"):
        write_summary(plan, root)


@pytest.mark.parametrize("changed", ["pack", "inputs"])
def test_summary_binds_completed_records_to_plan(tmp_path, pack, plan, monkeypatch, changed):
    root = tmp_path / "runs"
    complete(pack, plan["jobs"][0], root, monkeypatch)
    if changed == "pack":
        plan["pack_sha256"] = "a" * 64
    else:
        plan["public_input_specs"]["add"][0]["seed"] += 1
    with pytest.raises(ReportError, match="plan|specifications"):
        write_summary(plan, root)


def test_summary_rejects_run_path_traversal(tmp_path, plan):
    plan["jobs"][0]["run_id"] = "../outside"
    with pytest.raises(ReportError, match="run ID"):
        write_summary(plan, tmp_path / "runs")


def test_timeout_reports_reserved_cases_separately_from_returned_cases(tmp_path, pack, plan, monkeypatch):
    root = tmp_path / "runs"
    complete(pack, plan["jobs"][0], root, monkeypatch, outcome="timeout")
    summary = write_summary(plan, root)
    assert summary["counts"]["candidate_failed"] == 1
    assert summary["usage"]["individual_case_checks"] == 1
    assert summary["usage"]["case_results_returned"] == 0


def test_summary_rejects_different_decoding_for_one_requested_model(tmp_path, pack, plan, monkeypatch):
    root = tmp_path / "runs"
    complete(pack, plan["jobs"][0], root, monkeypatch, configuration={"decoding": {"temperature": 0.2}})
    complete(pack, plan["jobs"][1], root, monkeypatch, configuration={"decoding": {"temperature": 0.8}})
    with pytest.raises(ReportError, match="different backend configurations"):
        write_summary(plan, root)


@pytest.mark.parametrize("field, value", [("checker_sha256", "c" * 64), ("timeout", 45)])
def test_summary_rejects_copied_complete_result_with_other_checker_configuration(
        tmp_path, pack, plan, monkeypatch, field, value):
    root = tmp_path / "runs"
    complete(pack, plan["jobs"][0], root, monkeypatch)
    session, original = complete(pack, plan["jobs"][1], root, monkeypatch)
    identity = copy.deepcopy(original["identity"])
    identity[field] = value
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    rewrite(session.output_dir,
            trace_change=lambda rows: rows[0].update(identity=identity, identity_sha256=identity_hash),
            result_change=lambda result: result.update(identity=identity, identity_sha256=identity_hash))
    # Each saved run remains internally consistent, but combining these two
    # runs would compare different evaluator versions or timeout budgets.
    assert read_completed_run(session.output_dir)["identity"][field] == value
    with pytest.raises(ReportError, match="different benchmark, runtime, source, or budget"):
        write_summary(plan, root)


def test_scripted_offline_routing_can_differ_but_fixture_is_retained(tmp_path, pack, plan, monkeypatch):
    root = tmp_path / "runs"
    identities = []
    for job in (plan["jobs"][0], plan["jobs"][2]):
        session, _ = complete(pack, job, root, monkeypatch, configuration={
            "provider": "scripted", "fixture_sha256": "c" * 64,
            "task": job["task"], "method": job["method"],
        })
        identities.append(session.identity)
    first_common, first_backend = comparison_signatures(identities[0])
    other = copy.deepcopy(identities[1])
    other["backend"]["task"] = "another-task"
    other["limits"]["max_individual_case_checks"] += 4
    other["public_case_ids"] = ["different", "case", "count"]
    assert comparison_signatures(other) == (first_common, first_backend)
    assert "task" not in first_backend["backend"] and "method" not in first_backend["backend"]
    assert first_backend["backend"]["fixture_sha256"] == "c" * 64
    assert first_backend["backend"]["provider"] == "scripted"
    assert first_backend["backend"]["model"] == plan["jobs"][0]["model"]
    other["backend"]["fixture_sha256"] = "d" * 64
    assert comparison_signatures(other)[1] != first_backend
    assert write_summary(plan, root)["counts"]["completed"] == 2


def test_non_scripted_task_method_settings_are_not_stripped(tmp_path, pack, plan):
    session = session_for(pack, plan["jobs"][0], tmp_path / "runs",
                          configuration={"task": "add", "method": "fixed"})
    identity = session.identity
    alternate = copy.deepcopy(identity)
    alternate["backend"]["method"] = "dynamic"
    assert comparison_signatures(identity)[1] != comparison_signatures(alternate)[1]
    copied_common, copied_backend = comparison_signatures(identity)
    copied_common["runtime"]["device"] = "changed"
    copied_backend["backend"]["method"] = "changed"
    assert session.identity == identity


def test_different_requested_models_keep_separate_backend_groups(tmp_path, pack, plan, monkeypatch):
    root = tmp_path / "runs"
    plan["jobs"] = copy.deepcopy(plan["jobs"][:2])
    plan["jobs"][1]["model"] = "second-model-version"
    for job in plan["jobs"]:
        job.pop("run_id")
    plan["plan_id"] = digest({"jobs": plan["jobs"], "partitions": plan["partitions"]})[:20]
    for job in plan["jobs"]:
        job["run_id"] = f"{plan['plan_id']}-{job['task']}-{job['method']}-r{job['repeat']:03d}"
    plan["reservation_totals"] = {"runs": len(plan["jobs"]), **{
        key: sum(job["limits"][key] for job in plan["jobs"])
        for key in ("max_model_calls", "max_evaluation_batches", "max_individual_case_checks")}}
    for job, temperature in zip(plan["jobs"], (0.2, 0.8)):
        complete(pack, job, root, monkeypatch, mode="model_experiment",
                 configuration={"decoding": {"temperature": temperature}})
    summary = write_summary(plan, root)
    assert {group["model"] for group in summary["groups"]} == {"requested-version", "second-model-version"}
    assert len(summary["backend_signatures"]) == 2
    assert summary["counts"]["completed"] == 2


@pytest.mark.parametrize("field", ["source_sha256", "plan_sha256"])
def test_comparison_signature_requires_source_and_plan_identity(tmp_path, pack, plan, field):
    session = session_for(pack, plan["jobs"][0], tmp_path / "runs")
    identity = session.identity
    identity["metadata"].pop(field)
    with pytest.raises(ReportError, match="source|plan"):
        comparison_signatures(identity)
