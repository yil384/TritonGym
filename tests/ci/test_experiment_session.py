"""Budget, evidence, and public-boundary checks for experiment execution."""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
from pathlib import Path

import pytest

from benchmark.experiments.models import ModelReply
from benchmark.experiments.session import (
    BudgetExceeded, EvaluationError, ExperimentSession, IdentityChanged,
    ModelCallError, SessionError, session_identity,
)
from benchmark.taskpacks import core


GOOD = "def triton_add(a, b):\n    return a + b\n"
BAD = "def triton_add(a, b):\n    return a - b\n"


class FakeBackend:
    def __init__(self, replies=None):
        self.calls = []
        self.replies = list(replies or [])
        self.configuration = {"provider": "test", "model": "test-only", "automatic_retries": 0}

    def identity(self):
        return copy.deepcopy(self.configuration)

    def complete(self, system, prompt):
        self.calls.append((system, prompt))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def pack_path(tmp_path):
    pack = core.load_pack()
    task = core.load_task(pack, "add")
    task["cases"] = task["cases"][:1]
    for arg in task["cases"][0]["args"]:
        arg["shape"] = [2, 3]
    pack["tasks"] = [task]
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(pack))
    return path


@pytest.fixture
def limits():
    return {"max_model_calls": 2, "max_evaluation_batches": 2, "max_individual_case_checks": 2}


def make_session(tmp_path, pack_path, limits, backend=None, **kwargs):
    return ExperimentSession(pack_path, "add", backend or FakeBackend(), limits,
                             tmp_path / "run", "test-run", **kwargs)


def read_trace(session):
    return [json.loads(line) for line in (session.output_dir / "trace.jsonl").read_text().splitlines()]


def fake_checker(*, correct=True, status=None, cases=None):
    def run(task, code, *, protocol_version, device, timeout, redact_env=()):
        rows = ([{"case_id": case["id"], "status": "correct" if correct else "wrong"}
                 for case in task["cases"]] if cases is None else cases)
        return {"status": status or ("correct" if correct else "wrong"), "all_correct": correct,
                "cases": rows, "task_id": task["id"], "candidate_sha256": core.code_sha256(code),
                "protocol_version": protocol_version, "device": device,
                "case_count": len(task["cases"]), **core.task_fingerprints(task)}
    return run


def test_real_cpu_public_check_freezes_exact_candidate_and_evidence(tmp_path, pack_path, limits):
    session = make_session(tmp_path, pack_path, limits)
    result = session.check(GOOD)
    assert result["all_correct"]
    final = session.finish(GOOD)
    assert final["selected_candidate"]["public_correct"] is True
    assert final["scored_submission"] is False
    assert final["timing_status"] == "not_measured"
    assert final["triton_eligibility"] == "not_checked"
    assert final["private_evaluation"] == "not_run"
    assert final["usage"]["evaluation_batches"] == 1
    assert final["usage"]["individual_case_checks"] == 1
    assert final["usage"]["case_results_returned"] == 1
    assert (session.output_dir / "submission.py").read_bytes() == GOOD.encode()
    assert final == json.loads((session.output_dir / "result.json").read_text())
    assert final["trace_sha256"] == hashlib.sha256((session.output_dir / "trace.jsonl").read_bytes()).hexdigest()
    assert read_trace(session)[-1]["event"] == "session_finished"


def test_task_access_is_copied_and_has_no_private_switch(tmp_path, pack_path, limits):
    session = make_session(tmp_path, pack_path, limits)
    task = session.task()
    task["cases"][0]["args"][0]["shape"][0] = 999
    task["reference_source"] = "altered"
    assert session.task()["cases"][0]["args"][0]["shape"] == [2, 3]
    assert session.task()["reference_source"] != "altered"
    assert not {"final", "private", "cases_file", "hidden"}.intersection(inspect.signature(session.check).parameters)
    with pytest.raises(TypeError):
        session.check(GOOD, final=True)


def test_model_attempt_budget_blocks_backend_and_counts_planning(tmp_path, pack_path, limits):
    backend = FakeBackend([ModelReply("a", {"input_tokens": 4, "output_tokens": 2}),
                           ModelReply("b", {"input_tokens": 5, "output_tokens": 3})])
    session = make_session(tmp_path, pack_path, limits, backend)
    session.model("system", "choose action", purpose="plan")
    session.model("system", "write code", purpose="generate")
    with pytest.raises(BudgetExceeded) as exc:
        session.model("system", "third")
    assert exc.value.resource == "model_calls"
    assert len(backend.calls) == 2
    usage = session.snapshot()
    assert usage["model_calls"] == 2 and usage["remaining"]["model_calls"] == 0
    assert usage["input_tokens"] == 9 and usage["output_tokens"] == 5
    assert [r["event"] for r in read_trace(session)].count("model_started") == 2


def test_failed_request_consumes_budget_and_does_not_leak_exception_text(tmp_path, pack_path, limits):
    secret = "secret-key-should-never-be-in-traces"
    backend = FakeBackend([RuntimeError(secret), ModelReply("ok", {"input_tokens": 2, "output_tokens": 1})])
    session = make_session(tmp_path, pack_path, limits, backend)
    with pytest.raises(ModelCallError) as exc:
        session.model("system", "prompt")
    assert secret not in str(exc.value)
    session.model("system", "retry")
    usage = session.snapshot()
    assert usage["model_calls"] == 2 and usage["model_calls_failed"] == 1
    assert usage["input_tokens"] is None and usage["output_tokens"] is None
    assert usage["known_input_tokens"] == 2 and usage["input_tokens_unknown_calls"] == 1
    assert secret not in (session.output_dir / "trace.jsonl").read_text()


def test_missing_and_malformed_token_usage_never_becomes_measured_zero(tmp_path, pack_path, limits):
    backend = FakeBackend([ModelReply("empty usage", {}),
                           ModelReply("bad usage", {"input_tokens": -1, "output_tokens": 1})])
    session = make_session(tmp_path, pack_path, limits, backend)
    session.model("s", "p")
    with pytest.raises(ModelCallError):
        session.model("s", "p")
    assert session.snapshot()["input_tokens"] is None
    assert session.snapshot()["input_tokens_unknown_calls"] == 2


def test_invalid_model_request_consumes_reservation_without_calling_backend(tmp_path, pack_path, limits):
    backend = FakeBackend()
    session = make_session(tmp_path, pack_path, limits, backend)
    with pytest.raises(ModelCallError):
        session.model(None, "prompt")
    assert not backend.calls
    assert session.snapshot()["model_calls"] == 1


def test_evaluation_case_budget_is_reserved_atomically_before_checker(tmp_path, pack_path, limits, monkeypatch):
    calls = []
    def checker(*args, **kwargs):
        calls.append(1)
        return fake_checker(correct=False, status="timeout", cases=[])(*args, **kwargs)
    monkeypatch.setattr(core, "check_candidate", checker)
    limits["max_individual_case_checks"] = 1
    session = make_session(tmp_path, pack_path, limits)
    report = session.check(GOOD)
    assert report["status"] == "timeout"
    with pytest.raises(BudgetExceeded) as exc:
        session.check(GOOD)
    assert exc.value.resource == "individual_case_checks"
    assert calls == [1]
    usage = session.snapshot()
    assert usage["evaluation_batches"] == usage["individual_case_checks"] == 1
    assert usage["case_results_returned"] == 0


def test_empty_source_is_charged_and_never_reaches_checker(tmp_path, pack_path, limits, monkeypatch):
    monkeypatch.setattr(core, "check_candidate", lambda *a, **k: pytest.fail("unexpected checker"))
    session = make_session(tmp_path, pack_path, limits)
    with pytest.raises(SessionError):
        session.check("")
    assert session.snapshot()["evaluation_batches"] == 1
    assert session.snapshot()["individual_case_checks"] == 1
    assert session.snapshot()["evaluation_failures"] == 1


def test_reference_failure_is_terminal_and_cannot_be_reclassified_success(tmp_path, pack_path, limits, monkeypatch):
    case_id = core.load_task(core.load_pack(pack_path), "add")["cases"][0]["id"]
    monkeypatch.setattr(core, "check_candidate", fake_checker(correct=False, status="reference_error",
                       cases=[{"case_id": case_id, "status": "reference_error", "message": "bad reference"}]))
    session = make_session(tmp_path, pack_path, limits)
    report = session.check(GOOD)
    assert report["failure_class"] == "evaluator_error"
    with pytest.raises(EvaluationError):
        session.model("s", "p")
    assert session.finish(None, status="completed")["status"] == "evaluator_error"


def test_checker_exception_is_infrastructure_failure_and_redacted(tmp_path, pack_path, limits, monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("sensitive filesystem detail")
    monkeypatch.setattr(core, "check_candidate", broken)
    session = make_session(tmp_path, pack_path, limits)
    result = session.check(GOOD)
    assert result["status"] == "evaluator_error" and result["error_type"] == "OSError"
    assert "sensitive filesystem detail" not in (session.output_dir / "trace.jsonl").read_text()
    assert session.finish(None)["status"] == "evaluator_error"


def test_incomplete_passing_checker_report_is_rejected(tmp_path, pack_path, limits, monkeypatch):
    monkeypatch.setattr(core, "check_candidate", fake_checker(cases=[]))
    session = make_session(tmp_path, pack_path, limits)
    assert session.check(GOOD)["status"] == "evaluator_error"


def test_finish_requires_checked_code_and_preserves_wrong_candidate(tmp_path, pack_path, limits, monkeypatch):
    monkeypatch.setattr(core, "check_candidate", fake_checker(correct=False))
    session = make_session(tmp_path, pack_path, limits)
    with pytest.raises(SessionError, match="must have been checked"):
        session.finish(GOOD)
    session.check(BAD)
    result = session.finish(BAD)
    assert not result["selected_candidate"]["public_correct"]
    with pytest.raises(SessionError, match="already finished"):
        session.check(GOOD)


def test_changed_candidate_file_cannot_be_frozen(tmp_path, pack_path, limits, monkeypatch):
    monkeypatch.setattr(core, "check_candidate", fake_checker())
    session = make_session(tmp_path, pack_path, limits)
    session.check(GOOD)
    path = session.output_dir / "candidates" / (core.code_sha256(GOOD) + ".py")
    path.write_text(BAD)
    with pytest.raises(IdentityChanged, match="candidate"):
        session.finish(GOOD)


@pytest.mark.parametrize("change", ["pack", "backend"])
def test_changed_execution_identity_stops_before_more_work(tmp_path, pack_path, limits, change):
    backend = FakeBackend()
    session = make_session(tmp_path, pack_path, limits, backend)
    if change == "pack":
        pack_path.write_text(pack_path.read_text() + "\n")
    else:
        backend.configuration["model"] = "different-model"
    with pytest.raises(IdentityChanged):
        session.model("s", "p")
    assert not backend.calls


def test_identity_inspection_does_not_create_output_and_matches_session(tmp_path, pack_path, limits):
    backend = FakeBackend()
    expected = session_identity(pack_path, "add", backend, limits, "test-run", metadata={"method": "fixed"})
    assert not (tmp_path / "run").exists()
    session = make_session(tmp_path, pack_path, limits, backend, metadata={"method": "fixed"})
    assert session.identity == expected
    assert session.identity["public_case_ids"] == [session.task()["cases"][0]["id"]]
    copy_identity = session.identity
    copy_identity["limits"]["max_model_calls"] = 999
    assert session.identity["limits"]["max_model_calls"] == 2


def test_existing_output_directory_is_never_overwritten(tmp_path, pack_path, limits):
    session = make_session(tmp_path, pack_path, limits)
    before = (session.output_dir / "trace.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        make_session(tmp_path, pack_path, limits)
    assert (session.output_dir / "trace.jsonl").read_bytes() == before


@pytest.mark.parametrize("invalid", [0, -1, True, 1.5, float("inf")])
def test_bad_limits_fail_before_creating_artifacts(tmp_path, pack_path, limits, invalid):
    limits["max_model_calls"] = invalid
    with pytest.raises(ValueError):
        make_session(tmp_path, pack_path, limits)
    assert not (tmp_path / "run").exists()


def test_backend_credentials_and_nonfinite_metadata_are_rejected(tmp_path, pack_path, limits):
    backend = FakeBackend()
    backend.configuration["api_key"] = "secret"
    with pytest.raises(ValueError, match="credentials"):
        make_session(tmp_path, pack_path, limits, backend)
    with pytest.raises(ValueError):
        make_session(tmp_path, pack_path, limits, metadata={"bad": float("nan")})
    with pytest.raises(ValueError, match="credentials"):
        make_session(tmp_path, pack_path, limits, metadata={"nested": {"authorization": "secret"}})


def test_spawned_candidate_loses_credentials_but_keeps_runtime_environment(tmp_path, pack_path, limits, monkeypatch):
    values = {"DEEPSEEK_API_KEY": "synthetic-deepseek-key", "TRITONGYM_TEST_AUTH": "synthetic-custom-key",
              "TRITONGYM_TEST_ACCESS_TOKEN": "synthetic-token", "AWS_ACCESS_KEY_ID": "synthetic-aws-id"}
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,3")
    inherited_path = os.environ["PATH"]
    backend = FakeBackend()
    backend.api_key_env = "TRITONGYM_TEST_AUTH"
    session = make_session(tmp_path, pack_path, limits, backend)
    assert session.identity["redact_env"] == ["TRITONGYM_TEST_AUTH"]
    code = ("import os\n"
            f"assert all(name not in os.environ for name in {list(values)!r})\n"
            "assert os.environ['CUDA_VISIBLE_DEVICES'] == '0,3'\n"
            f"assert os.environ['PATH'] == {inherited_path!r}\n" + GOOD)
    report = session.check(code)
    assert report["all_correct"], report
    assert all(os.environ.get(name) == value for name, value in values.items())
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,3"
    assert os.environ["PATH"] == inherited_path


@pytest.mark.parametrize("bad_name", ["", "HAS=DIRECT_ASSIGNMENT", "contains space", 123])
def test_invalid_backend_credential_variable_is_rejected_before_output(tmp_path, pack_path, limits, bad_name):
    backend = FakeBackend()
    backend.api_key_env = bad_name
    with pytest.raises(ValueError, match="environment variable name"):
        make_session(tmp_path, pack_path, limits, backend)
    assert not (tmp_path / "run").exists()


def test_backend_credential_variable_cannot_change_during_a_session(tmp_path, pack_path, limits):
    backend = FakeBackend()
    backend.api_key_env = "FIRST_CUSTOM_AUTH"
    session = make_session(tmp_path, pack_path, limits, backend)
    backend.api_key_env = "SECOND_CUSTOM_AUTH"
    with pytest.raises(IdentityChanged, match="credential environment"):
        session.model("system", "prompt")
    assert not backend.calls
