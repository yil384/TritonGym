"""Policy behavior through the real public-only, budgeted execution session."""
from __future__ import annotations

import copy
import json

import pytest

from benchmark.experiments.models import ModelReply
from benchmark.experiments.policies import run_policy
from benchmark.experiments.session import ExperimentSession
from benchmark.taskpacks import core


FIRST = "def triton_add(a, b):\n    return a + b\n"
SECOND = "def triton_add(a, b):\n    return b + a\n"


class ScriptedBackend:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def identity(self):
        return {"provider": "policy-test", "model": "scripted", "automatic_retries": 0}

    def complete(self, system, prompt):
        self.calls.append({"system": system, "prompt": prompt})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return ModelReply(response, {"input_tokens": 3, "output_tokens": 5}, model="scripted")


class ScriptedChecker:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, task, code, *, protocol_version, device, timeout, redact_env=()):
        self.calls.append(code)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        statuses = outcome.get("case_statuses", ["correct", "correct"])
        all_correct = all(status == "correct" for status in statuses)
        report = {
            "status": outcome.get("status", "correct" if all_correct else statuses[0]),
            "all_correct": all_correct,
            "cases": [{"case_id": case["id"], "status": status}
                      for case, status in zip(task["cases"], statuses)],
            "task_id": task["id"], "candidate_sha256": core.code_sha256(code),
            "protocol_version": protocol_version, "device": device,
            "case_count": len(task["cases"]), **core.task_fingerprints(task),
        }
        return report


@pytest.fixture
def pack_path(tmp_path):
    pack = core.load_pack()
    task = core.load_task(pack, "add")
    first = copy.deepcopy(task["cases"][0])
    for arg in first["args"]:
        arg["shape"] = [2, 3]
    second = copy.deepcopy(first)
    second.update(id="second_public_case", seed=1001)
    task["cases"] = [first, second]
    pack["tasks"] = [task]
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(pack))
    return path


def setup_run(tmp_path, pack_path, monkeypatch, responses, outcomes, *, calls=None, name="run"):
    backend = ScriptedBackend(responses)
    checker = ScriptedChecker(outcomes)
    monkeypatch.setattr(core, "check_candidate", checker)
    max_calls = len(responses) if calls is None else calls
    limits = {"max_model_calls": max_calls, "max_evaluation_batches": max_calls + 1,
              "max_individual_case_checks": 2 * (max_calls + 1)}
    session = ExperimentSession(pack_path, "add", backend, limits, tmp_path / name, name)
    return session, backend, checker


def decision(action, **kwargs):
    return json.dumps({"action": action, **kwargs})


def events(session):
    return [json.loads(row) for row in (session.output_dir / "trace.jsonl").read_text().splitlines()]


def test_fixed_receives_feedback_while_resampling_reuses_original_prompt(tmp_path, pack_path, monkeypatch):
    outcomes = [{"status": "wrong", "case_statuses": ["wrong", "wrong"]}, {}]
    fixed, fixed_backend, fixed_checker = setup_run(tmp_path, pack_path, monkeypatch,
                                                  [FIRST, SECOND], outcomes, name="fixed")
    fixed_outcome = run_policy("fixed", fixed)
    assert fixed_outcome.code == SECOND
    assert fixed_backend.calls[0]["prompt"] != fixed_backend.calls[1]["prompt"]
    assert "Revise the previous candidate" in fixed_backend.calls[1]["prompt"]
    assert '"status": "wrong"' in fixed_backend.calls[1]["prompt"]
    assert fixed_checker.calls == [FIRST, SECOND]

    samples, sample_backend, sample_checker = setup_run(tmp_path, pack_path, monkeypatch,
                                                       [FIRST, SECOND], outcomes, name="resampling")
    sample_outcome = run_policy("resampling", samples)
    assert sample_outcome.code == SECOND
    assert sample_backend.calls[0] == sample_backend.calls[1]
    assert "Revise the previous candidate" not in sample_backend.calls[1]["prompt"]
    assert sample_checker.calls == [FIRST, SECOND]


def test_dynamic_restart_clears_history_but_keeps_budget_and_best(tmp_path, pack_path, monkeypatch):
    responses = [decision("evaluate", code=FIRST), decision("restart", reason="new approach"),
                 decision("evaluate", code=SECOND), decision("stop")]
    session, backend, checker = setup_run(tmp_path, pack_path, monkeypatch, responses,
                                          [{"status": "wrong", "case_statuses": ["wrong", "wrong"]}, {}])
    outcome = run_policy("dynamic", session)
    assert outcome.code == SECOND and outcome.reason == "policy_stop"
    assert outcome.steps == 4
    after_restart = json.loads(backend.calls[2]["prompt"])
    assert after_restart["recent_history"] == []
    assert after_restart["best_candidate"] == core.code_sha256(FIRST)
    assert after_restart["remaining"]["model_calls"] == 2
    assert after_restart["remaining"]["evaluation_batches"] == 4
    assert checker.calls == [FIRST, SECOND]
    assert session.snapshot()["model_calls"] == 4
    assert session.snapshot()["evaluation_batches"] == 2


def test_dynamic_can_explicitly_select_a_previously_checked_candidate(tmp_path, pack_path, monkeypatch):
    responses = [decision("evaluate", code=FIRST), decision("evaluate", code=SECOND),
                 decision("select", candidate_sha256=core.code_sha256(FIRST))]
    session, _, checker = setup_run(tmp_path, pack_path, monkeypatch, responses,
                                    [{"status": "wrong", "case_statuses": ["wrong", "wrong"]}, {}])
    outcome = run_policy("dynamic", session)
    assert outcome.code == FIRST and outcome.reason == "policy_selection"
    result = session.finish(outcome.code, status=outcome.status)
    assert result["selected_candidate"]["public_correct"] is False
    assert checker.calls == [FIRST, SECOND]


@pytest.mark.parametrize("invalid", [
    "not JSON",
    '{"action":"stop","action":"evaluate","code":"pass"}',
    '{"action":"stop","reason":NaN}',
    '[{"action":"stop"}]',
    '{"action":"profile"}',
    '{"action":"final","cases_file":"/private/cases.json"}',
    json.dumps({"action": "evaluate", "code": FIRST, "hidden": True}),
    json.dumps({"action": "evaluate", "code": FIRST, "cases_file": "/private/cases.json"}),
])
def test_invalid_or_private_decisions_consume_calls_without_executing_tools(tmp_path, pack_path, monkeypatch, invalid):
    session, backend, checker = setup_run(tmp_path, pack_path, monkeypatch, [invalid], [])
    outcome = run_policy("dynamic", session)
    assert outcome.code is None and outcome.reason == "model_budget_exhausted"
    assert len(backend.calls) == 1 and checker.calls == []
    assert session.snapshot()["model_calls"] == 1
    assert session.snapshot()["evaluation_batches"] == 0
    actions = [event for event in events(session) if event["event"] == "action"]
    assert len(actions) == 1 and actions[0]["action"] == "invalid_decision"


def test_restart_cannot_replenish_model_budget_or_loop_forever(tmp_path, pack_path, monkeypatch):
    session, backend, checker = setup_run(tmp_path, pack_path, monkeypatch,
                                          [decision("restart")] * 3, [])
    outcome = run_policy("dynamic", session)
    assert outcome.steps == len(backend.calls) == 3
    assert outcome.code is None and outcome.reason == "model_budget_exhausted"
    assert session.snapshot()["remaining"]["model_calls"] == 0
    assert checker.calls == []


def test_unchecked_selection_is_rejected_then_stop_returns_no_candidate(tmp_path, pack_path, monkeypatch):
    session, backend, checker = setup_run(tmp_path, pack_path, monkeypatch,
        [decision("select", candidate_sha256=core.code_sha256(FIRST)), decision("stop")], [])
    outcome = run_policy("dynamic", session)
    assert outcome.code is None and outcome.reason == "policy_stop"
    assert len(backend.calls) == 2 and checker.calls == []
    assert any(event.get("action") == "invalid_selection" for event in events(session))
    second_prompt = json.loads(backend.calls[1]["prompt"])
    assert second_prompt["last_response_issue"] == "selection_was_not_checked_in_this_run"


def test_first_best_candidate_wins_an_equal_quality_tie(tmp_path, pack_path, monkeypatch):
    session, _, checker = setup_run(tmp_path, pack_path, monkeypatch, [FIRST, SECOND], [{}, {}])
    outcome = run_policy("fixed", session)
    assert outcome.code == FIRST
    assert checker.calls == [FIRST, SECOND]


def test_duplicate_candidate_is_rechecked_and_recomputes_best_from_latest_evidence(tmp_path, pack_path, monkeypatch):
    outcomes = [{}, {"status": "wrong", "case_statuses": ["correct", "wrong"]},
                {"status": "wrong", "case_statuses": ["wrong", "wrong"]}]
    session, _, checker = setup_run(tmp_path, pack_path, monkeypatch, [FIRST, SECOND, FIRST], outcomes)
    outcome = run_policy("fixed", session)
    assert checker.calls == [FIRST, SECOND, FIRST]
    assert session.snapshot()["evaluation_batches"] == 3
    assert outcome.code == SECOND
    result = session.finish(outcome.code, status=outcome.status)
    assert result["selected_candidate"]["public_correct"] is False


@pytest.mark.parametrize("failure", [
    {"status": "reference_error", "case_statuses": ["reference_error", "reference_error"]},
    {"status": "wrong", "case_statuses": ["wrong", "reference_error"]},
    OSError("checker unavailable"),
])
def test_reference_or_infrastructure_failure_stops_and_stays_terminal(tmp_path, pack_path, monkeypatch, failure):
    session, backend, checker = setup_run(tmp_path, pack_path, monkeypatch,
                                          [FIRST, SECOND], [failure])
    outcome = run_policy("fixed", session)
    assert outcome.status == "evaluator_error"
    assert len(backend.calls) == len(checker.calls) == 1
    result = session.finish(outcome.code, status=outcome.status)
    assert result["status"] == "evaluator_error"
    assert result["scored_submission"] is False


def test_all_failed_model_calls_exhaust_budget_with_honest_empty_outcome(tmp_path, pack_path, monkeypatch):
    session, backend, checker = setup_run(tmp_path, pack_path, monkeypatch,
                                          [OSError("first"), OSError("second")], [])
    outcome = run_policy("fixed", session)
    assert outcome.status == "model_error" and outcome.reason == "model_calls_failed"
    assert outcome.code is None
    assert len(backend.calls) == 2 and checker.calls == []
    result = session.finish(outcome.code, status=outcome.status)
    assert result["usage"]["model_calls_failed"] == 2
    assert result["usage"]["input_tokens"] is None
    assert result["selected_candidate"] is None


def test_late_model_failure_does_not_erase_checked_candidate_or_unknown_usage(tmp_path, pack_path, monkeypatch):
    session, backend, checker = setup_run(tmp_path, pack_path, monkeypatch,
                                          [FIRST, OSError("late failure")], [{}])
    outcome = run_policy("fixed", session)
    assert outcome.code == FIRST and outcome.status == "completed"
    result = session.finish(outcome.code, status=outcome.status)
    assert result["selected_candidate"]["public_correct"] is True
    assert result["usage"]["model_calls_failed"] == 1
    assert result["usage"]["input_tokens"] is None
    assert result["usage"]["known_input_tokens"] == 3
    assert len(backend.calls) == 2 and checker.calls == [FIRST]
