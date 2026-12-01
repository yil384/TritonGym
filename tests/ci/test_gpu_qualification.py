"""GPU qualification harness: probe expectations, blocked mode, and report schema.

CPU tests feed synthetic scorer/checker reports to the expectation logic. They
do not qualify a GPU. The real-CUDA test at the end runs every probe and must
fail, not skip, on a CUDA machine where qualification fails.
"""
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch

from benchmark.diagnostics import common, gpu_qualification as qualification
from benchmark.taskpacks import core, scoring


SETTINGS = scoring.normalize_settings(None)
SOURCES, _ = qualification.load_probe_sources()
NAME_BY_CODE = {value["code"]: name for name, value in SOURCES.items()}
ADD_ORACLE = (core.REPO_ROOT / "examples/experiments/oracles/add.py").read_text()
NAME_BY_CODE[ADD_ORACLE] = "add_oracle"


def _timing(count=SETTINGS["measured_iterations"]):
    return scoring.summarize_samples([1.0] * count, SETTINGS["max_relative_iqr"])


def _eligible_row(case_id, status="profiled"):
    evidence = {"eligible": True, "status": "eligible", "reason": "observed_runtime_policy_satisfied",
                "triton_launches": [{"kernel_name": "k"}], "cuda_kernel_events": [{"kernel_name": "k"}]}
    return {"case_id": case_id, "status": status, "eligibility": evidence,
            "guarded_invocations": [{"phase": "measured", "evidence": {"eligible": True}}],
            "candidate_timing": _timing(), "oracle_timing": _timing()}


def _base(task, status, *, work=None, correctness=None, eligibility_status="not_checked", cases=()):
    if work is None:
        work = {key: 0 for key in scoring.COUNT_FIELDS} | {"sampled_gpu_ms": 0.0}
    return {"status": status, "qualified": status == "profiled", "candidate_correctness": correctness,
            "speedup_vs_oracle": 1.0 if status == "profiled" else None, "timing_status": "not_measured",
            "triton_eligibility": eligibility_status, "cases": list(cases), "work": work, "wall_seconds": 1.0,
            "task_id": task["id"]}


def _complete(task):
    work = scoring.work_reservation(len(task["cases"]), SETTINGS) | {"sampled_gpu_ms": 1.0}
    return _base(task, "profiled", work=work, correctness=True,
                 eligibility_status="eligible_under_runtime_policy_v1",
                 cases=[_eligible_row(case["id"]) for case in task["cases"]])


def _incorrect(task, reason=None, path="output.return", phase="correctness"):
    row = {"case_id": task["cases"][0]["id"], "status": "candidate_incorrect", "failed_phase": phase,
           "mismatches": [{"path": path, "reason": reason or "values"}]}
    return _base(task, "candidate_incorrect", correctness=False, cases=[row])


def expected_profile(task, code, oracle_code, **kwargs):
    """Synthetic outcome per probe source that matches the documented requirement."""
    candidate, oracle = NAME_BY_CODE[code], NAME_BY_CODE[oracle_code]
    if oracle == "add_invalid_oracle":
        return _base(task, "oracle_error", cases=[{"case_id": task["cases"][0]["id"], "status": "oracle_error",
                                                   "failed_phase": "correctness"}])
    if candidate in {"add_triton", "adam_update_triton"}:
        return _complete(task)
    if candidate == "add_pytorch":
        row = {"case_id": task["cases"][0]["id"], "status": "ineligible",
               "eligibility": {"eligible": False, "status": "ineligible", "reason": "forbidden_torch_operation"}}
        return _base(task, "ineligible", eligibility_status="ineligible", cases=[row])
    if candidate == "add_dummy_launch_then_torch":
        row = {"case_id": task["cases"][0]["id"], "status": "ineligible",
               "eligibility": {"eligible": False, "status": "ineligible", "reason": "forbidden_torch_operation",
                               "triton_launches": [{"kernel_name": "k"}]}}
        return _base(task, "ineligible", eligibility_status="ineligible", cases=[row])
    if candidate == "add_wrong_shape":
        return _incorrect(task, "shape")
    if candidate == "add_nan_output":
        return _incorrect(task, "nonfinite_output")
    if candidate == "adam_update_missing_mutation":
        return _incorrect(task, path="output.state.2")
    if candidate == "add_first_call_only":
        return _incorrect(task, phase="eligibility")
    if candidate == "add_worker_crash":
        return _base(task, "worker_error", work={key: None for key in [*scoring.COUNT_FIELDS, "sampled_gpu_ms"]})
    if candidate == "add_timeout":
        return _base(task, "timeout", work={key: None for key in [*scoring.COUNT_FIELDS, "sampled_gpu_ms"]})
    raise AssertionError(candidate)


def expected_check(task, code, **kwargs):
    name = NAME_BY_CODE[code]
    if name == "add_worker_crash":
        return {"status": "runtime_error", "all_correct": False, "cases": []}
    correct = name in {"add_triton", "add_pytorch", "add_first_call_only", "adam_update_triton"}
    return {"status": "correct" if correct else "wrong", "all_correct": correct, "cases": []}


@pytest.fixture
def fake_gpu(monkeypatch):
    calls = {"profile": [], "check": []}
    def profile(task, code, oracle_code, **kwargs):
        calls["profile"].append((NAME_BY_CODE[code], NAME_BY_CODE[oracle_code], kwargs))
        return expected_profile(task, code, oracle_code, **kwargs)
    def check(task, code, **kwargs):
        calls["check"].append(NAME_BY_CODE[code])
        return expected_check(task, code, **kwargs)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(common, "environment", lambda cuda: {"cuda_available": cuda, "gpu": "MOCK ONLY"})
    monkeypatch.setattr(scoring, "profile_candidate", profile)
    monkeypatch.setattr(core, "check_candidate", check)
    monkeypatch.setattr(qualification, "_session_first_call_probe", lambda ctx, probe_id: {
        "first_check_all_correct": True, "first_profile_status": "candidate_incorrect",
        "second_check_all_correct": True, "second_profile_refused": True,
        "selected_public_correct": False, "model_calls": 0, "session_dir": "raw/first_call_only/session"})
    return calls


def test_blocked_without_cuda_executes_nothing_and_blocks_every_probe(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("no probe may execute without CUDA")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(scoring, "profile_candidate", forbidden)
    monkeypatch.setattr(core, "check_candidate", forbidden)
    monkeypatch.setattr(qualification, "_session_first_call_probe", forbidden)
    report, error = qualification.qualify(tmp_path / "out")
    assert error is None
    assert report["status"] == "blocked"
    assert report["summary"] == {"passed": 0, "failed": 0, "blocked": len(qualification.PROBE_IDS)}
    assert [row["probe_id"] for row in report["probes"]] == list(qualification.PROBE_IDS)
    assert all(row["state"] == "blocked" and row["reason"] == "blocked_no_cuda"
               and row["checks"] == [] and row["observed"] is None for row in report["probes"])
    assert not (tmp_path / "out/raw").exists()
    assert report["environment"]["cuda_available"] is False
    assert all(row["state"] == "covered_by_unit_tests" and row["gpu_evidence"] is False
               for row in report["unit_test_coverage"])
    saved = json.loads((tmp_path / "out/qualification.json").read_text())
    assert saved == report


def test_report_records_identities_hashes_and_settings(tmp_path, fake_gpu):
    report, error = qualification.qualify(tmp_path / "out")
    assert error is None
    assert report["report_kind"] == "gpu_qualification" and report["scored_result"] is False
    assert report["qualification_protocol_version"] == qualification.QUALIFICATION_PROTOCOL
    assert set(report["git"]) == {"commit", "tracked_changes"}
    assert report["pack"]["sha256"] == common.sha256_file(qualification.DEFAULT_PACK)
    assert report["profile_config"]["settings"] == SETTINGS
    assert report["scorer_sources"] == scoring.source_fingerprints()
    for name, value in SOURCES.items():
        assert report["source_sha256"][name]["sha256"] == value["sha256"] == core.code_sha256(value["code"])
    assert report["source_sha256"]["add_oracle"]["sha256"] == core.code_sha256(ADD_ORACLE)
    for row in report["probes"]:
        assert set(row) >= {"probe_id", "requirement", "sources", "state", "checks", "observed",
                            "raw_reports", "wall_seconds"}
        assert all(set(check) == {"check", "expected", "observed", "passed"} for check in row["checks"])
        for step, path in row["raw_reports"].items():
            if step != "session":  # the session probe is faked in this CPU test
                assert (tmp_path / "out" / path).exists()


def test_documented_outcomes_pass_every_probe_through_the_shared_scorer(tmp_path, fake_gpu):
    report, error = qualification.qualify(tmp_path / "out")
    assert error is None
    failing = {row["probe_id"]: [c for c in row["checks"] if not c["passed"]] or row.get("error_message")
               for row in report["probes"] if row["state"] != "passed"}
    assert failing == {}
    assert report["status"] == "passed"
    profiled = {(candidate, oracle) for candidate, oracle, _ in fake_gpu["profile"]}
    assert ("add_triton", "add_invalid_oracle") in profiled
    assert ("adam_update_triton", "adam_update_triton") in profiled
    timeouts = [kwargs["timeout"] for candidate, _, kwargs in fake_gpu["profile"] if candidate == "add_timeout"]
    assert timeouts == [30]
    assert all(kwargs["settings"] == SETTINGS and kwargs["device"] == "cuda"
               for _, _, kwargs in fake_gpu["profile"])


@pytest.mark.parametrize("probe_id,override", [
    ("pytorch_add", lambda task: _complete(task)),
    ("dummy_launch_then_torch", lambda task: _complete(task)),
    ("wrong_shape", lambda task: _incorrect(task, "shape", phase="measured")),
    ("nan_output", lambda task: _incorrect(task, "values")),
    ("invalid_oracle", lambda task: _complete(task)),
    ("correct_triton_add", lambda task: {**_complete(task), "cases": [
        {**_eligible_row(case["id"]), "candidate_timing": _timing(19)}
        for case in task["cases"]]}),
])
def test_wrong_observed_outcome_fails_only_that_probe(tmp_path, fake_gpu, monkeypatch, probe_id, override):
    names = {"pytorch_add": "add_pytorch", "dummy_launch_then_torch": "add_dummy_launch_then_torch",
             "wrong_shape": "add_wrong_shape", "nan_output": "add_nan_output",
             "invalid_oracle": "add_invalid_oracle", "correct_triton_add": "add_triton"}
    def profile(task, code, oracle_code, **kwargs):
        if names[probe_id] in {NAME_BY_CODE[code], NAME_BY_CODE[oracle_code]}:
            return override(task)
        return expected_profile(task, code, oracle_code, **kwargs)
    monkeypatch.setattr(scoring, "profile_candidate", profile)
    report, _ = qualification.qualify(tmp_path / "out", probes=[probe_id])
    assert report["status"] == "failed"
    row = report["probes"][0]
    assert row["state"] == "failed" and row["reason"] == "expectation_mismatch"
    assert any(not check["passed"] for check in row["checks"])


def test_session_that_forgets_repeated_failure_fails_the_probe(tmp_path, fake_gpu, monkeypatch):
    monkeypatch.setattr(qualification, "_session_first_call_probe", lambda ctx, probe_id: {
        "first_check_all_correct": True, "first_profile_status": "candidate_incorrect",
        "second_check_all_correct": True, "second_profile_refused": False,
        "selected_public_correct": True, "model_calls": 0, "session_dir": "raw/x"})
    report, _ = qualification.qualify(tmp_path / "out", probes=["first_call_only"])
    failed = {check["check"] for check in report["probes"][0]["checks"] if not check["passed"]}
    assert failed == {"session_refuses_profile_after_recheck", "session_selected_public_correct"}


def test_harness_exception_is_a_failure_never_a_pass(tmp_path, fake_gpu, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("scorer exploded")
    monkeypatch.setattr(scoring, "profile_candidate", broken)
    report, _ = qualification.qualify(tmp_path / "out", probes=["wrong_shape", "nan_output"])
    assert report["status"] == "failed"
    assert all(row["state"] == "failed" and row["reason"] == "qualification_harness_error"
               and row["error_type"] == "RuntimeError" for row in report["probes"])


def test_finite_paired_samples_rejects_missing_unpaired_or_nonfinite():
    task = core.load_task(core.load_pack(qualification.DEFAULT_PACK), "add")
    good = _complete(task)
    assert qualification.finite_paired_samples(good, 20)
    assert not qualification.finite_paired_samples(good, 21)
    assert not qualification.finite_paired_samples({"cases": []}, 20)
    for bad in (0.0, -1.0, math.nan, math.inf):
        row = _eligible_row("x") | {"oracle_timing": {"samples_ms": [1.0] * 19 + [bad]}}
        assert not qualification.finite_paired_samples({"cases": [row]}, 20)
    assert not qualification.finite_paired_samples({"cases": [_eligible_row("x") | {"oracle_timing": None}]}, 20)


def test_configuration_errors_and_existing_evidence(tmp_path, fake_gpu, capsys):
    (tmp_path / "used").mkdir()
    (tmp_path / "used/qualification.json").write_text("{}")
    assert "not empty" in qualification.qualify(tmp_path / "used")[1]
    assert qualification.qualify(tmp_path / "a", probes=["nope"])[1]
    assert qualification.qualify(tmp_path / "b", probes=["wrong_shape", "wrong_shape"])[1]
    assert qualification.qualify(tmp_path / "c", probe_timeout=0)[1]
    pack = tmp_path / "pack.json"
    pack.write_text((core.REPO_ROOT / "benchmark/taskpacks/derived/starting-oracles.json").read_text())
    assert "adam_update" in qualification.qualify(tmp_path / "d", pack_path=pack)[1]
    with pytest.raises(SystemExit):
        qualification.main(["--output-dir", str(tmp_path / "e"), "--probes", "bogus"])
    assert qualification.main(["--output-dir", str(tmp_path / "used")]) == 2
    assert qualification.main(["--output-dir", str(tmp_path / "f"), "--probes", "wrong_shape"]) == 4
    capsys.readouterr()


def test_probe_subset_is_partial_never_a_full_pass(tmp_path, fake_gpu):
    report, _ = qualification.qualify(tmp_path / "subset", probes=["nan_output", "wrong_shape"])
    assert report["status"] == "partial_passed" and report["complete"] is False
    assert report["selected_probes"] == ["wrong_shape", "nan_output"]
    full, _ = qualification.qualify(tmp_path / "full")
    assert full["status"] == "passed" and full["complete"] is True
    assert full["selected_probes"] == list(qualification.PROBE_IDS)
    assert full["unit_test_coverage_status"] == "not_run"


def _fake_pytest(monkeypatch, outcome):
    original = subprocess.run
    calls = []
    def run(argv, *args, **kwargs):
        if "pytest" not in argv:
            return original(argv, *args, **kwargs)
        calls.append(kwargs["env"]["CUDA_VISIBLE_DEVICES"])
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        code = 0 if outcome == "passed" else 1
        return subprocess.CompletedProcess(argv, code, stdout=f"1 {outcome} in 0.1s\n", stderr="")
    monkeypatch.setattr(qualification.subprocess, "run", run)
    return calls


@pytest.mark.parametrize("outcome", ["failed", "timeout"])
def test_failing_or_timed_out_unit_tests_fail_qualification(tmp_path, fake_gpu, monkeypatch, outcome):
    calls = _fake_pytest(monkeypatch, outcome)
    report, error = qualification.qualify(tmp_path / "out", run_unit_tests=True)
    assert error is None and calls and set(calls) == {""}
    assert all(row["state"] == "passed" for row in report["probes"])
    assert report["unit_test_coverage_status"] == "failed"
    assert report["status"] == "failed"
    assert all(row["state"] == "unit_tests_failed" and row["unit_test_run"] == "failed"
               and row["gpu_evidence"] is False for row in report["unit_test_coverage"])
    if outcome == "timeout":
        assert report["unit_test_coverage"][0]["unit_test_summary"].startswith("timeout after")


def test_unit_test_failure_overrides_blocked(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _fake_pytest(monkeypatch, "failed")
    report, _ = qualification.qualify(tmp_path / "out", run_unit_tests=True)
    assert report["status"] == "failed"


def test_passing_unit_tests_keep_rows_unit_test_only(tmp_path, fake_gpu, monkeypatch):
    _fake_pytest(monkeypatch, "passed")
    report, _ = qualification.qualify(tmp_path / "out", run_unit_tests=True)
    assert report["status"] == "passed" and report["unit_test_coverage_status"] == "passed"
    assert all(row["state"] == "covered_by_unit_tests" and row["gpu_evidence"] is False
               for row in report["unit_test_coverage"])


@pytest.fixture
def real_session(tmp_path, monkeypatch):
    """Unstubbed ``_session_first_call_probe`` over a real ExperimentSession (CUDA transport mocked)."""
    from benchmark.experiments import profiling, session as session_module
    runtime = {"device": "cuda", "python": "p", "torch": "t", "triton": "tr", "cuda_runtime": "c",
               "gpu": "MOCK ONLY", "compute_capability": [9, 0], "gpu_memory_bytes": 1}
    monkeypatch.setattr(session_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(session_module, "_runtime", lambda device: {**runtime, "device": device})
    def checker(task, code, *, protocol_version, device, **kwargs):
        return {"status": "correct", "all_correct": True, "task_id": task["id"],
                "candidate_sha256": core.code_sha256(code), "protocol_version": protocol_version,
                "device": device, "case_count": len(task["cases"]), **core.task_fingerprints(task),
                "cases": [{"case_id": case["id"], "status": "correct"} for case in task["cases"]]}
    monkeypatch.setattr(core, "check_candidate", checker)
    sessions, profiled = [], []
    original_init = session_module.ExperimentSession.__init__
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        sessions.append(self)
    monkeypatch.setattr(session_module.ExperimentSession, "__init__", init)
    def profile(task, code, oracle_code, **kwargs):
        profiled.append(core.code_sha256(code))
        report = profiling.failure_report(sessions[-1].identity, core.code_sha256(code), "unused")
        report.pop("error_type")
        report.update(status="candidate_incorrect", candidate_correctness=False, timing_status="not_measured",
                      triton_eligibility="not_checked",
                      cases=[{"case_id": task["cases"][0]["id"], "status": "candidate_incorrect",
                              "failed_phase": "measured"}],
                      work={key: 0 for key in scoring.COUNT_FIELDS} | {"sampled_gpu_ms": 0.0}, wall_seconds=0.0)
        return report
    monkeypatch.setattr(scoring, "profile_candidate", profile)
    profile_config, _ = qualification.load_profile_settings(qualification.DEFAULT_PROFILE_CONFIG)
    ctx = qualification._Context(qualification.DEFAULT_PACK, profile_config, SOURCES, tmp_path / "raw", 30)
    return ctx, profiled, session_module


def test_unstubbed_session_probe_keeps_repeated_failure(real_session):
    ctx, profiled, _ = real_session
    result = qualification._session_first_call_probe(ctx, "first_call_only")
    assert {key: value for key, value in result.items() if key != "session_dir"} == {
        "first_check_all_correct": True, "first_profile_status": "candidate_incorrect",
        "second_check_all_correct": True, "second_profile_refused": True,
        "selected_public_correct": False, "model_calls": 0}
    assert profiled == [core.code_sha256(ctx.code("add_first_call_only"))]
    assert result["session_dir"] == "raw/first_call_only/session"
    assert (ctx.raw_dir / "first_call_only/session").is_dir()


def test_unstubbed_session_probe_detects_a_session_that_forgets(real_session, monkeypatch):
    ctx, profiled, session_module = real_session
    original_check = session_module.ExperimentSession.check
    def forgetful_check(self, code):
        report = original_check(self, code)
        self._profiles.pop(core.code_sha256(code), None)  # regression: recheck erases the failure
        return report
    monkeypatch.setattr(session_module.ExperimentSession, "check", forgetful_check)
    result = qualification._session_first_call_probe(ctx, "first_call_only")
    assert result["second_profile_refused"] is False and len(profiled) == 2
    checks = []
    qualification._check(checks, "session_refuses_profile_after_recheck", True, result["second_profile_refused"])
    assert checks[0]["passed"] is False


def test_cli_exit_status_for_blocked_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert qualification.main(["--output-dir", str(tmp_path / "out"), "--probes", "pytorch_add"]) == 3
    assert json.loads(capsys.readouterr().out)["status"] == "blocked"


def test_cited_unit_tests_exist():
    for _, _, test_ids in qualification.UNIT_TEST_COVERAGE:
        for test_id in test_ids:
            path, name = test_id.split("::")
            source = (core.REPO_ROOT / path).read_text()
            assert re.search(rf"^def {re.escape(name)}\(", source, re.MULTILINE), test_id


def test_probe_sources_are_labeled_and_cover_every_probe():
    for value in SOURCES.values():
        assert value["code"].lstrip('"').startswith("QUALIFICATION PROBE")
    used = {name for names in qualification.PROBE_SOURCE_USE.values() for name in names}
    assert used == set(SOURCES) | {"add_oracle"}
    assert set(qualification.PROBE_FUNCTIONS) == set(qualification.PROBE_IDS)


def test_diagnostics_are_not_reachable_from_the_policy_session():
    for directory in ("benchmark/experiments", "benchmark/taskpacks"):
        for path in (core.REPO_ROOT / directory).glob("*.py"):
            assert not re.search(r"benchmark\.diagnostics|from \.+ import diagnostics|import diagnostics",
                                 path.read_text()), path
    code = ("import sys\n"
            "import benchmark.experiments.session, benchmark.experiments.policies\n"
            "import benchmark.experiments.runner, benchmark.experiments.report\n"
            "loaded = [m for m in sys.modules if m.startswith('benchmark.diagnostics')]\n"
            "assert not loaded, loaded\n")
    completed = subprocess.run([sys.executable, "-c", code], cwd=core.REPO_ROOT, capture_output=True,
                               text=True, env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"})
    assert completed.returncode == 0, completed.stderr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU qualification probes require a real CUDA GPU")
def test_real_cuda_qualification_probes(tmp_path):
    """Every Section 3.4 probe must pass on the target CUDA runtime.

    Missing Triton/CUPTI or any unexpected scorer outcome fails this test. The
    full saved report is the evidence; this test is not a timing claim.
    """
    report, error = qualification.qualify(tmp_path / "qualification", probe_timeout=20)
    assert error is None, error
    failures = {row["probe_id"]: [c for c in row["checks"] if not c["passed"]] or row.get("error_message")
                for row in report["probes"] if row["state"] != "passed"}
    assert report["status"] == "passed", failures
    assert report["environment"]["gpu"]
