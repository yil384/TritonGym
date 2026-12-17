"""Typed state/action controller: typed states, legal actions, budgets, and selection.

All model responses are scripted and checks are either scripted or real CPU
checks of PyTorch stand-ins. Nothing here is model-quality or GPU evidence.
"""
from __future__ import annotations

import hashlib
import json

import pytest

from benchmark.experiments import policies, report, runner, typed_controller as typed
from benchmark.experiments.session import ExperimentSession, ModelCallError
from benchmark.taskpacks import core, scoring
from tests.ci.test_experiment_profiling import SETTINGS, good_report
from tests.ci.test_leader_adapter import (FIRST, FIXTURE, SECOND, THIRD, FOURTH, Backend, Checker, _plan, actions,
                                          cuda_mock, events, finish_and_validate, pack_path, start)  # noqa: F401


def write(action, code, **fields):
    return json.dumps({"action": action, "code": code, "reason": "test", **fields})


def state_seen(backend, index):
    return json.loads(backend.calls[index]["prompt"])


def legal(backend, index):
    return state_seen(backend, index)["legal_actions"]


def entry(*, correct=True, profile=None, cases=1):
    status = "correct" if correct else "wrong"
    return {"code": "x", "made_by": "new_approach", "base": None, "profile": profile,
            "check": {"all_correct": correct, "status": status,
                      "cases": [{"case_id": f"k{i}", "status": status} for i in range(cases)]}}


def profile_of(*, eligible=True, speed=None, correctness=True):
    case = {"case_id": "k0", "status": "profiled" if speed else "timing_unstable",
            "eligibility": {"status": "eligible" if eligible else "ineligible",
                            "denied_ops": {} if eligible else {"aten.clone.default": 1},
                            "reason": "observed" if eligible else "forbidden_torch_operation"}}
    return {"qualified": speed is not None, "candidate_correctness": correctness,
            "speedup_vs_oracle_matched": speed, "status": "profiled", "cases": [case]}


def test_configuration_is_pinned_by_hash_and_opt_in():
    identity = typed.controller_identity()
    canonical = json.dumps(identity["config"], sort_keys=True, separators=(",", ":")).encode()
    assert identity["config_sha256"] == hashlib.sha256(canonical).hexdigest()
    assert identity["config"]["prompts"]["protocol"] == typed.PROTOCOL
    assert "typed" in policies.ALL_METHODS and "typed" not in policies.METHODS


def _compile_error(lines, exception):
    """A synthetic compiler error in the checker's layout: location, quoted source, caret, exception."""
    source = "\n".join(f"    value_{index} = tl.load(pointer + offsets_{index}, mask=inside, other=0.0)"
                       for index in range(lines))
    return f"at {lines + 7}:53:\n{source}\n    scale = 1.0 / math.sqrt(WIDTH)\n{' ' * 23}^\n{exception}"


@pytest.mark.parametrize("lines", [6, 12, 60])
def test_long_failure_detail_keeps_the_location_and_the_exception(lines):
    view = typed.FROZEN_CONFIG["state_view"]
    limit, head = view["max_detail_characters"], view["detail_head_characters"]
    exception = "TypeError('must be real number, not tensor')"
    message = _compile_error(lines, exception)
    assert len(message) > limit
    shown = typed._trim(message, limit, head)
    assert len(shown) <= limit
    assert shown.startswith(f"at {lines + 7}:53:") and shown.endswith(exception)
    # The failing source line and its caret, which precede the exception, are kept too.
    assert "scale = 1.0 / math.sqrt(WIDTH)" in shown and "^\n" + exception in shown
    omitted = len(message) - head - (limit - head - typed._OMISSION_RESERVE)
    assert f"...[{omitted} characters omitted]..." in shown
    # Version 2 showed only the first 300 characters, which ends inside the quoted source.
    assert exception not in message[:300]


@pytest.mark.parametrize("value", ["", "ValueError('x')", "y" * 400, [{"path": "output.return", "max_abs": 0.5}]])
def test_failure_detail_within_the_bound_is_unchanged(value):
    view = typed.FROZEN_CONFIG["state_view"]
    expected = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    assert typed._trim(value, view["max_detail_characters"], view["detail_head_characters"]) == expected


def test_failure_detail_bound_holds_for_any_length_and_for_structured_values():
    view = typed.FROZEN_CONFIG["state_view"]
    limit, head = view["max_detail_characters"], view["detail_head_characters"]
    for length in (401, 402, 999, 10 ** 4, 10 ** 6):
        shown = typed._trim("a" * (length - 1) + "Z", limit, head)
        assert len(shown) <= limit and shown.endswith("Z") and shown.startswith("a" * head)
    mismatches = [{"path": f"output.state.{index}", "reason": "values", "max_abs": index / 7} for index in range(40)]
    shown = typed._trim(mismatches, limit, head)
    assert len(shown) <= limit and shown.endswith("}]") and shown.startswith('[{"max_abs"')


def test_candidate_summary_shows_the_exception_of_a_failed_case_and_of_a_failed_check():
    exception = "CompilationError('incompatible shapes [16, 32] and [32]')"
    message = _compile_error(20, exception)
    failed = {"code": "x", "made_by": "new_approach", "base": None, "profile": None,
              "check": {"all_correct": False, "status": "runtime_error", "message": message,
                        "cases": [{"case_id": "k0", "status": "runtime_error", "message": message},
                                  {"case_id": "k1", "status": "correct"}]}}
    row = typed.summarize("c1", failed, 2)
    assert row["state"] == typed.FAILED
    for shown in (row["check_message"], row["failed_cases"][0]["detail"]):
        assert shown.startswith("at 27:53:") and shown.endswith(exception) and len(shown) <= 400


def test_model_is_shown_the_exception_after_a_failed_check(tmp_path, pack_path, monkeypatch):
    exception = "TypeError(\"float() argument must be a string or a real number, not 'tensor'\")"
    responses = [write("new_approach", FIRST), json.dumps({"action": "stop", "reason": "done"})]
    session, backend, checker = start(tmp_path, pack_path, monkeypatch, responses, [False], calls=4)

    def failing_to_compile(task, code, **options):
        report = checker(task, code, **options)
        report["status"] = "runtime_error"
        for case in report["cases"]:
            case.update(status="runtime_error", message=_compile_error(20, exception))
            case.pop("mismatches")
        return report

    monkeypatch.setattr(core, "check_candidate", failing_to_compile)
    outcome = policies.run_policy("typed", session)
    detail = state_seen(backend, 1)["candidates"][0]["failed_cases"][0]["detail"]
    assert detail.startswith("at 27:53:") and detail.endswith(exception) and len(detail) <= 400
    finish_and_validate(session, outcome)


def test_default_policy_config_is_the_frozen_controller(tmp_path, pack_path, monkeypatch):
    from benchmark.experiments import policy_config as pc

    default = pc.default_config("typed")
    assert default["prompts"]["system"] == typed.SYSTEM and default["prompts"]["dynamic_guidance"] == ""
    assert pc.is_default(default) and typed.controller_identity()["config"]["prompts"]["system"] == typed.SYSTEM
    requests = []
    for name, config in (("plain", None), ("default", default)):
        session, backend, _ = start(tmp_path, pack_path, monkeypatch, [write("new_approach", FIRST)], [True],
                                    calls=1, name=name)
        policies.run_policy("typed", session, config)
        requests.append(backend.calls)
    assert requests[0] == requests[1]


def test_policy_config_edits_only_system_text_and_guidance(tmp_path, pack_path, monkeypatch):
    from benchmark.experiments import policy_config as pc

    config = pc.default_config("typed", name="edited")
    config["prompts"]["system"] = "Edited base text."
    config["prompts"]["dynamic_guidance"] = "Profile the first correct candidate."
    session, backend, _ = start(tmp_path, pack_path, monkeypatch, [write("new_approach", FIRST)], [True], calls=1)
    policies.run_policy("typed", session, config)
    assert backend.calls[0]["system"] == ("Edited base text." + typed.PROTOCOL
                                          + "\nProfile the first correct candidate.")
    assert pc.ACTIVE_FIELDS["typed"] == {"prompts": ("system", "dynamic_guidance"), "controller": ()}
    assert pc.editable_surface("typed")["controller"] == {}
    # A field the typed controller never reads does not change its effective identity.
    inert = pc.default_config("typed", name="inert")
    inert["prompts"]["task_instruction"] = "unused"
    inert["controller"]["recent_history_window"] = 5
    assert pc.effective_sha256(inert)[0] == pc.effective_sha256(pc.default_config("typed"))[0]
    assert pc.effective_sha256(config)[0] != pc.effective_sha256(pc.default_config("typed"))[0]


def test_policy_config_for_another_method_is_rejected(tmp_path, pack_path, monkeypatch):
    from benchmark.experiments import policy_config as pc

    session, backend, _ = start(tmp_path, pack_path, monkeypatch, [], [], calls=2)
    with pytest.raises(ValueError, match="method differs"):
        policies.run_policy("typed", session, pc.default_config("dynamic"))
    with pytest.raises(ValueError, match="invalid policy config"):
        policies.run_policy("typed", session, {"method": "typed"})
    assert backend.calls == []


@pytest.mark.parametrize("candidate,expected", [
    (entry(correct=False), typed.FAILED),
    (entry(), typed.CORRECT_UNPROFILED),
    (entry(profile=profile_of(eligible=False)), typed.INELIGIBLE),
    (entry(profile=profile_of()), typed.ELIGIBLE_UNTIMED),
    (entry(profile=profile_of(speed=1.5)), typed.TIMED),
    (entry(profile=profile_of(speed=1.5, correctness=False)), typed.INVALIDATED),
    (entry(profile={"qualified": False, "candidate_correctness": None, "cases": []}), typed.PROFILE_INCONCLUSIVE),
])
def test_classification_keeps_missing_evidence_separate(candidate, expected):
    assert typed.classify(candidate, 1) == expected


def test_selection_rule_orders_correctness_then_eligibility_then_qualified_speed():
    failed, unprofiled = entry(correct=False), entry()
    ineligible = entry(profile=profile_of(eligible=False))
    untimed, slow = entry(profile=profile_of()), entry(profile=profile_of(speed=1.0))
    noise, fast = entry(profile=profile_of(speed=1.04)), entry(profile=profile_of(speed=1.2))
    invalid = entry(profile=profile_of(speed=9.0, correctness=False))
    better = lambda new, old: typed.better(new, old, 1)  # noqa: E731
    assert better(unprofiled, failed) and not better(failed, unprofiled)
    assert better(unprofiled, ineligible) and not better(ineligible, unprofiled)
    assert better(untimed, unprofiled) and better(slow, untimed) and not better(untimed, slow)
    # A slow eligible kernel beats any ineligible one; speed is compared only among timed candidates.
    assert better(slow, ineligible)
    assert not better(noise, slow) and better(fast, slow) and not better(slow, fast)
    assert not better(invalid, failed) and better(failed, invalid) and not better(invalid, unprofiled)
    assert not better(entry(), unprofiled)  # ties keep the earliest checked candidate


def test_first_turn_offers_only_a_fresh_attempt(tmp_path, pack_path, monkeypatch):
    session, backend, checker = start(tmp_path, pack_path, monkeypatch, [write("new_approach", FIRST)], [True],
                                      calls=1)
    outcome = policies.run_policy("typed", session)
    seen = state_seen(backend, 0)
    assert seen["legal_actions"] == [{"action": "new_approach"}]
    assert seen["candidates"] == [] and seen["best"] is None and seen["sources"] == {}
    assert outcome.code == FIRST + "\n" and outcome.reason == "model_budget_exhausted" and outcome.steps == 1
    assert actions(session, "typed_controller_started")[0]["config_sha256"] == typed.controller_identity()["config_sha256"]
    finish_and_validate(session, outcome)


def test_legal_actions_follow_the_candidate_state(tmp_path, pack_path, monkeypatch):
    responses = [write("new_approach", FIRST), write("repair", SECOND, base="c1", expect="all cases pass"),
                 write("optimize", THIRD, base="c2"), json.dumps({"action": "stop", "reason": "done"})]
    session, backend, checker = start(tmp_path, pack_path, monkeypatch, responses, [False, True, True], calls=6)
    outcome = policies.run_policy("typed", session)
    assert legal(backend, 1) == [{"action": "new_approach"}, {"action": "repair", "base": "c1"}, {"action": "stop"}]
    assert legal(backend, 2) == [{"action": "new_approach"}, {"action": "optimize", "base": "c2"}, {"action": "stop"}]
    failed = state_seen(backend, 1)["candidates"][0]
    assert failed["state"] == "failed" and failed["failed_cases"][0]["status"] == "wrong"
    assert state_seen(backend, 2)["sources"] == {"c2": SECOND + "\n"}
    # Without timing the earliest correct candidate stays best; c3 is visible as the latest.
    assert state_seen(backend, 3)["best"] == "c2" and set(state_seen(backend, 3)["sources"]) == {"c2", "c3"}
    assert outcome.code == SECOND + "\n" and outcome.reason == "policy_stop" and outcome.steps == 4
    decisions = actions(session, "typed_decision")
    assert [row["action"] for row in decisions] == ["new_approach", "repair", "optimize", "stop"]
    assert decisions[1]["subject_state"] == "failed" and decisions[1]["expect"] == "all cases pass"
    assert decisions[2]["subject_state"] == "correct_unprofiled"
    assert actions(session, "typed_selection")[0]["states"] == {
        "c1": "failed", "c2": "correct_unprofiled", "c3": "correct_unprofiled"}
    finish_and_validate(session, outcome)


@pytest.mark.parametrize("response,issue", [
    (write("optimize", SECOND, base="c1"), "action_not_legal_in_this_state"),   # c1 failed: only repair is typed
    (write("repair", SECOND, base="c9"), "action_not_legal_in_this_state"),
    (json.dumps({"action": "profile", "candidate": "c1", "reason": "x"}), "unknown_action_or_field"),
    (json.dumps({"action": "select", "candidate_sha256": "0" * 64, "reason": "x"}), "unknown_action_or_field"),
    (write("repair", SECOND, base="first"), "invalid_base"),
    (write("repair", "def broken(:", base="c1"), "invalid_python_source"),
    ("```json\n{}\n```", "invalid_decision_json"),
    ("", "invalid_decision_json"),
])
def test_invalid_or_illegal_action_consumes_its_call_without_a_check(tmp_path, pack_path, monkeypatch,
                                                                     response, issue):
    responses = [write("new_approach", FIRST), response, json.dumps({"action": "stop", "reason": "done"})]
    session, backend, checker = start(tmp_path, pack_path, monkeypatch, responses, [False], calls=3)
    outcome = policies.run_policy("typed", session)
    assert len(checker.calls) == 1 and session.snapshot()["model_calls"] == 3
    assert state_seen(backend, 2)["last_response_issue"] == issue
    assert actions(session, "invalid_decision")[0]["reason"] == issue
    assert outcome.code == FIRST + "\n" and outcome.status == "completed"
    finish_and_validate(session, outcome)


def test_evaluation_budget_exhaustion_ends_without_another_model_call(tmp_path, pack_path, monkeypatch):
    responses = [write("new_approach", FIRST), write("repair", SECOND, base="c1"), write("new_approach", THIRD)]
    session, backend, checker = start(tmp_path, pack_path, monkeypatch, responses, [False, True], calls=5,
                                      evaluations=2)
    outcome = policies.run_policy("typed", session)
    assert len(backend.calls) == 2 and checker.calls == [FIRST + "\n", SECOND + "\n"]
    assert outcome.code == SECOND + "\n" and outcome.reason == "no_useful_action_left"
    finish_and_validate(session, outcome)


def test_provider_failure_is_charged_once_and_not_retried(tmp_path, pack_path, monkeypatch):
    responses = [ModelCallError("timeout"), write("new_approach", FIRST)]
    session, backend, checker = start(tmp_path, pack_path, monkeypatch, responses, [True], calls=2)
    outcome = policies.run_policy("typed", session)
    assert session.snapshot()["model_calls"] == 2 and session.snapshot()["model_calls_failed"] == 1
    assert state_seen(backend, 1)["last_response_issue"] == "model_request_failed:timeout"
    assert outcome.code == FIRST + "\n" and outcome.status == "completed"
    finish_and_validate(session, outcome)


def test_all_failed_model_calls_report_model_error(tmp_path, pack_path, monkeypatch):
    session, backend, checker = start(tmp_path, pack_path, monkeypatch,
                                      [ModelCallError("timeout"), ModelCallError("timeout")], [], calls=2)
    outcome = policies.run_policy("typed", session)
    assert (outcome.code, outcome.status, outcome.reason) == (None, "model_error", "model_calls_failed")
    finish_and_validate(session, outcome)


def test_already_checked_source_is_rejected_without_a_check(tmp_path, pack_path, monkeypatch):
    """First live runs: 17 of 83 checks re-ran identical bytes and discarded their profile evidence."""
    responses = [write("new_approach", FIRST), write("optimize", FIRST, base="c1"),
                 write("new_approach", FIRST), json.dumps({"action": "stop", "reason": "done"})]
    session, backend, checker = start(tmp_path, pack_path, monkeypatch, responses, [True], calls=4)
    outcome = policies.run_policy("typed", session)
    assert checker.calls == [FIRST + "\n"] and session.snapshot()["evaluation_batches"] == 1
    assert session.snapshot()["model_calls"] == 4
    for index in (2, 3):
        seen = state_seen(backend, index)
        assert seen["last_response_issue"] == "submitted_source_was_already_checked_as_c1"
        assert [row["id"] for row in seen["candidates"]] == ["c1"]
    assert len(actions(session, "invalid_decision")) == 2
    finish_and_validate(session, outcome)


def profiled_session(tmp_path, pack_path, monkeypatch, responses, outcomes, scorer, *, calls=6, profiles=3):
    backend, checker = Backend(responses), Checker(outcomes)
    monkeypatch.setattr(core, "check_candidate", checker)
    limits = {"max_model_calls": calls, "max_evaluation_batches": 5, "max_individual_case_checks": 5}
    session = ExperimentSession(pack_path, "add", backend, limits, tmp_path / "prof", "prof", device="cuda",
                                profiling={"oracle_code": FIRST, "max_profile_calls": profiles, "settings": SETTINGS})
    profiled = []

    def wrapped(task, code, oracle, **kwargs):
        profiled.append(code)
        return scorer(session, code)

    monkeypatch.setattr(scoring, "profile_candidate", wrapped)
    return session, backend, checker, profiled


def ineligible_report(session, code):
    result = good_report(session.identity, core.code_sha256(code))
    for row in result["cases"]:
        row["eligibility"].update(eligible=False, status="ineligible", reason="forbidden_torch_operation",
                                  denied_ops={"aten.clone.default": 1})
        row.update(status="ineligible", candidate_correctness=None, speedup_vs_oracle=None,
                   candidate_timing=None, oracle_timing=None)
    result.update(status="ineligible", qualified=False, candidate_correctness=None, speedup_vs_oracle=None,
                  timing_status="not_measured", triton_eligibility="ineligible")
    return result


def test_eligible_candidate_is_selected_over_an_earlier_ineligible_one(tmp_path, pack_path, monkeypatch, cuda_mock):
    """The pilot failure: a correct but ineligible kernel must not beat an eligible one."""
    responses = [write("new_approach", FIRST, profile_if_correct=True),
                 write("make_eligible", SECOND, base="c1", profile_if_correct=True),
                 write("optimize", THIRD, base="c2"),
                 json.dumps({"action": "stop", "reason": "done"})]

    def scorer(session, code):
        if code == FIRST + "\n":
            return ineligible_report(session, code)
        return good_report(session.identity, core.code_sha256(code), ratio=2)

    session, backend, checker, profiled = profiled_session(tmp_path, pack_path, monkeypatch, responses,
                                                           [True, True, True], scorer)
    outcome = policies.run_policy("typed", session)
    # profile_if_correct used profile calls but no extra model calls.
    assert profiled == [FIRST + "\n", SECOND + "\n"] and session.snapshot()["model_calls"] == 4
    first = state_seen(backend, 1)
    assert first["candidates"][0]["state"] == "ineligible"
    assert first["candidates"][0]["eligibility_problems"][0]["denied_ops"] == {"aten.clone.default": 1}
    assert {"action": "make_eligible", "base": "c1"} in first["legal_actions"]
    assert {"action": "optimize", "base": "c1"} not in first["legal_actions"]
    second = state_seen(backend, 2)
    assert second["best"] == "c2" and second["candidates"][1]["state"] == "timed"
    # Two of three profile calls are the model's; the third is reserved for final verification.
    assert second["candidates"][1]["speedup_vs_oracle"] == 2 and second["profile_calls_remaining"] == 0
    assert state_seen(backend, 0)["profile_calls_remaining"] == 2
    # c3 is correct but unprofiled; the timed eligible c2 stays selected.
    assert outcome.code == SECOND + "\n"
    assert actions(session, "typed_selection")[0]["state"] == "timed"
    result = finish_and_validate(session, outcome)
    assert result["selected_candidate"]["profile"]["qualified"] is True


def test_profile_action_and_speed_margin(tmp_path, pack_path, monkeypatch, cuda_mock):
    responses = [write("new_approach", FIRST), json.dumps({"action": "profile", "candidate": "c1", "reason": "m"}),
                 write("optimize", SECOND, base="c1", profile_if_correct=True),
                 write("optimize", THIRD, base="c1", profile_if_correct=True),
                 write("optimize", FOURTH, base="c3", profile_if_correct=True)]
    ratios = {FIRST + "\n": 2, SECOND + "\n": 2.05, THIRD + "\n": 4}

    def scorer(session, code):
        return good_report(session.identity, core.code_sha256(code), ratio=ratios[code])

    session, backend, checker, profiled = profiled_session(tmp_path, pack_path, monkeypatch, responses,
                                                           [True, True, True, True], scorer, calls=5, profiles=4)
    outcome = policies.run_policy("typed", session)
    # Evidence first: an unprofiled candidate is offered to `profile`, not as an optimization base.
    assert legal(backend, 1) == [{"action": "new_approach"}, {"action": "profile", "candidate": "c1"},
                                 {"action": "stop"}]
    assert {"action": "optimize", "base": "c1"} in legal(backend, 2)
    assert state_seen(backend, 3)["best"] == "c1"   # 2.05 is within the 5% margin of 2
    assert state_seen(backend, 4)["best"] == "c3"   # 4 is a real gain
    # The model's three profile calls were spent before c4. The reserve is not used either: the
    # candidate about to be submitted (c3) is already timed.
    assert profiled == [FIRST + "\n", SECOND + "\n", THIRD + "\n"]
    assert actions(session, "typed_selection")[0]["states"]["c4"] == "correct_unprofiled"
    assert outcome.code == THIRD + "\n"
    finish_and_validate(session, outcome)


def test_repeated_call_failure_invalidates_and_asks_for_repair(tmp_path, pack_path, monkeypatch, cuda_mock):
    responses = [write("new_approach", FIRST, profile_if_correct=True), write("repair", SECOND, base="c1"),
                 json.dumps({"action": "stop", "reason": "done"})]

    def scorer(session, code):
        result = good_report(session.identity, core.code_sha256(code))
        result.update(status="candidate_incorrect", qualified=False, candidate_correctness=False,
                      speedup_vs_oracle=None, timing_status="not_measured", triton_eligibility="not_checked",
                      cases=[{"case_id": session.identity["public_case_ids"][0], "status": "candidate_incorrect"}])
        return result if code == FIRST + "\n" else good_report(session.identity, core.code_sha256(code))

    session, backend, checker, profiled = profiled_session(tmp_path, pack_path, monkeypatch, responses,
                                                           [True, True], scorer, profiles=2)
    outcome = policies.run_policy("typed", session)
    assert profiled == [FIRST + "\n", SECOND + "\n"]  # the second is the reserved final verification
    seen = state_seen(backend, 1)
    assert seen["candidates"][0]["state"] == "invalidated"
    assert {"action": "repair", "base": "c1"} in seen["legal_actions"]
    assert all(option["action"] != "profile" for option in seen["legal_actions"])
    assert outcome.code == SECOND + "\n"
    finish_and_validate(session, outcome)


def test_profiling_fields_are_rejected_when_profiling_is_disabled(tmp_path, pack_path, monkeypatch):
    responses = [write("new_approach", FIRST, profile_if_correct=True), write("new_approach", FIRST)]
    session, backend, checker = start(tmp_path, pack_path, monkeypatch, responses, [True], calls=2)
    outcome = policies.run_policy("typed", session)
    assert "profile_calls_remaining" not in state_seen(backend, 0)
    assert typed.PROFILE_PROTOCOL not in backend.calls[0]["system"]
    assert state_seen(backend, 1)["last_response_issue"] == "unknown_action_or_field"
    assert outcome.code == FIRST + "\n"
    finish_and_validate(session, outcome)


def test_runner_records_an_edited_typed_policy_config(tmp_path):
    from benchmark.experiments import policy_config as pc

    path, pack, plan = _plan(tmp_path, ("typed",))
    with pytest.raises(ValueError, match="cannot run plan methods"):
        runner.resolve_policy_config(pc.default_config("dynamic", name="edited"), plan)
    assert runner.resolve_policy_config(pc.default_config("typed"), plan) == (None, None)
    edited = pc.default_config("typed", name="edited")
    edited["prompts"]["dynamic_guidance"] = "Profile the first correct candidate."
    out = tmp_path / "runs"
    summary = runner.execute_plan(path, pack, out, lambda job: runner.ScriptedBackend(FIXTURE, job),
                                  execution_mode="offline_smoke", policy_config=edited)
    assert summary["counts"]["completed"] == summary["counts"]["planned"]
    for job in plan["jobs"]:
        metadata = report.read_completed_run(out / job["run_id"], expected_job=job)["identity"]["metadata"]
        assert metadata["typed_controller"] == typed.controller_identity()
        assert metadata["policy_config_sha256"] == pc.policy_sha256(edited)


def test_five_method_scripted_smoke_validates_in_reporter(tmp_path):
    """3 tasks x 5 methods with real CPU checks of PyTorch stand-ins (offline wiring only)."""
    methods = ("dynamic", "fixed", "resampling", "leader", "typed")
    path, pack, plan = _plan(tmp_path, methods, operators=("add", "log_softmax", "matmul"))
    out = tmp_path / "runs"
    summary = runner.execute_plan(path, pack, out, lambda job: runner.ScriptedBackend(FIXTURE, job),
                                  execution_mode="offline_smoke")
    assert summary["counts"]["planned"] == 15 and summary["counts"]["completed"] == 15
    assert summary["counts"]["public_correct"] == 15
    assert {group["method"] for group in summary["groups"]} == set(methods)
    for job in plan["jobs"]:
        result = report.read_completed_run(out / job["run_id"], expected_job=job)
        if job["method"] == "typed":
            assert result["identity"]["metadata"]["typed_controller"] == typed.controller_identity()


def test_reserved_profile_verifies_the_final_submission(tmp_path, pack_path, monkeypatch, cuda_mock):
    """First live runs: 5 of 9 submissions had no profile because the cap was spent early."""
    responses = [write("new_approach", FIRST, profile_if_correct=True), json.dumps({"action": "stop", "reason": "x"})]
    session, backend, checker, profiled = profiled_session(
        tmp_path, pack_path, monkeypatch, responses, [True],
        lambda session, code: good_report(session.identity, core.code_sha256(code)), profiles=1)
    outcome = policies.run_policy("typed", session)
    # The only profile call is the reserve, so the model had none and optimize was offered directly.
    assert state_seen(backend, 0)["profile_calls_remaining"] == 0
    assert legal(backend, 1) == [{"action": "new_approach"}, {"action": "optimize", "base": "c1"}, {"action": "stop"}]
    assert profiled == [FIRST + "\n"] and session.snapshot()["model_calls"] == 2
    assert actions(session, "profile")[0]["reason"].startswith("final verification")
    assert actions(session, "typed_selection")[0]["state"] == "timed"
    result = finish_and_validate(session, outcome)
    assert result["selected_candidate"]["profile"]["qualified"] is True


def test_final_verification_falls_back_when_the_candidate_is_ineligible(tmp_path, pack_path, monkeypatch, cuda_mock):
    responses = [write("new_approach", FIRST), write("optimize", SECOND, base="c1"),
                 json.dumps({"action": "stop", "reason": "x"})]
    session, backend, checker, profiled = profiled_session(tmp_path, pack_path, monkeypatch, responses,
                                                           [True, True], ineligible_report, profiles=1)
    outcome = policies.run_policy("typed", session)
    # c1 was about to be submitted, was verified, and turned out ineligible; c2 is unverified but not known-bad.
    assert profiled == [FIRST + "\n"] and outcome.code == SECOND + "\n"
    assert actions(session, "typed_selection")[0]["states"] == {"c1": "ineligible", "c2": "correct_unprofiled"}
    finish_and_validate(session, outcome)


def test_bounded_optimizer_can_edit_the_typed_guidance(tmp_path, monkeypatch):
    """Offline wiring only: the outer optimizer proposes guidance for `typed`, and it is screened and promoted."""
    from benchmark.experiments import optimizer, policy_config as pc
    from benchmark.experiments.models import ModelReply
    from tests.ci import test_policy_optimizer as outer

    class TypedInner:
        def __init__(self, job):
            self.job, self.calls = job, 0

        def identity(self):
            return {"provider": "fake", "model": self.job["model"], "variant": "typed-prompt-sensitive"}

        def complete(self, system, prompt):
            self.calls += 1
            code = outer.CANDIDATES[self.job["task"]][1 if "PROMOTE-ME" in system else 0]
            decision = (write("new_approach", code) if self.calls == 1
                        else json.dumps({"action": "stop", "reason": "fixture"}))
            return ModelReply(decision, {"input_tokens": 5, "output_tokens": 2, "reasoning_tokens": 0},
                              model=self.job["model"], response_id="fake", stop_reason="stop")

    def edit(manifest, plan):
        initial = pc.default_config("typed")
        manual = pc.default_config("typed", name="manual-typed")
        manual["prompts"]["dynamic_guidance"] = "Read the listed eligibility problems before writing."
        for name, config in (("initial", initial), ("manual", manual)):
            (tmp_path / f"typed-{name}.json").write_text(json.dumps(config))
            manifest["anchors"][name] = {"path": f"typed-{name}.json", "policy_sha256": pc.policy_sha256(config)}
        manifest["method"] = "typed"
        manifest["screening_run_ids"] = [job["run_id"] for job in plan["jobs"] if job["split"] == "development"]
        manifest["selection_run_ids"] = [job["run_id"] for job in plan["jobs"]
                                         if job["split"] == "selection_validation"]

    monkeypatch.setattr(core, "check_candidate", outer.checker)
    proposal = json.dumps({"motivation": "Traces show a wrong first candidate.",
                           "prompts": {"dynamic_guidance": "PROMOTE-ME: check boundary masking first."},
                           "controller": {}})
    refused = json.dumps({"motivation": "m", "prompts": {}, "controller": {"recent_history_window": 2}})
    result = outer.run(tmp_path, outer.ListOuter([proposal, refused, proposal, proposal]), inner=TypedInner,
                       setup_result=outer.setup(tmp_path, edit=edit, methods=("typed",)))
    assert result["promoted"]
    assert "inert_field:controller.recent_history_window" in [item["rejection_reason"]
                                                              for item in result["proposals"]]
    surface = json.loads(next((tmp_path / "opt/outer").glob("*.prompt.txt")).read_text())["editable_surface"]
    assert set(surface["prompts"]) == {"system", "dynamic_guidance"} and surface["controller"] == {}
