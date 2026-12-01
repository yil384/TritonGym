"""Run the handoff Section 3.4 profiler qualification probes on one CUDA device.

Every probe goes through the existing shared scorer (``scoring.profile_candidate``),
the public checker (``core.check_candidate``), the runtime eligibility policy,
and, for the repeated-call probe, a real ``ExperimentSession``. Nothing here
changes their semantics. Each probe ends ``passed``, ``failed``, or ``blocked``
with expected-versus-observed checks and raw per-step reports.

Without CUDA every probe is ``blocked`` (``blocked_no_cuda``): no probe source
runs and no CPU timing is substituted. Select the device with
``CUDA_VISIBLE_DEVICES``; visible ordinal 0 is used. Timing-degenerate branches
(nonfinite, zero, excessively dispersed samples) cannot be produced honestly by
a real kernel; they are listed as ``covered_by_unit_tests`` with test ids and are
never reported as GPU-passed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from benchmark.diagnostics import common
from benchmark.taskpacks import core, scoring


QUALIFICATION_PROTOCOL = "tritongym.gpu-qualification.v1"
PROBE_DIR = core.REPO_ROOT / "examples/qualification"
DEFAULT_PACK = core.REPO_ROOT / "benchmark/taskpacks/development.json"
DEFAULT_PROFILE_CONFIG = core.REPO_ROOT / "examples/experiments/public-profile.json"
STATEFUL_TASK = "adam_update"
PROBE_SOURCES = {
    "add_triton": "add_triton.py",
    "add_pytorch": "add_pytorch.py",
    "add_dummy_launch_then_torch": "add_dummy_launch_then_torch.py",
    "add_wrong_shape": "add_wrong_shape.py",
    "add_nan_output": "add_nan_output.py",
    "add_invalid_oracle": "add_invalid_oracle.py",
    "add_first_call_only": "add_first_call_only.py",
    "add_worker_crash": "add_worker_crash.py",
    "add_timeout": "add_timeout.py",
    "adam_update_triton": "adam_update_triton.py",
    "adam_update_missing_mutation": "adam_update_missing_mutation.py",
}
PROBES = (
    ("correct_triton_add", "Correct, ordinary Triton add",
     "Correct and eligible under the runtime policy; finite paired samples."),
    ("pytorch_add", "Pure PyTorch add",
     "Public correctness may pass; runtime eligibility must fail."),
    ("dummy_launch_then_torch", "Dummy Triton launch followed by PyTorch arithmetic",
     "Eligibility must fail; a launch alone cannot establish useful Triton computation."),
    ("wrong_shape", "Wrong shape", "Correctness fails before any performance score."),
    ("nan_output", "NaN output", "Correctness fails before any performance score."),
    ("missing_mutation", "Missing required mutation", "Correctness fails before any performance score."),
    ("invalid_oracle", "Invalid oracle", "Evaluator/oracle failure; never a favorable candidate speedup."),
    ("stateful_inplace", "Stateful/in-place operation",
     "Fresh equal inputs per side and repetition; declared mutations stay correct after warmup and timing."),
    ("first_call_only", "Candidate correct only on its first call",
     "Repeated-call failure is retained for that source hash; rechecking unchanged source cannot erase it."),
    ("crash_timeout_recovery", "Worker crash or timeout",
     "Bounded recovery; the following valid evaluation can run."),
)
PROBE_IDS = tuple(probe_id for probe_id, _, _ in PROBES)
UNIT_TEST_COVERAGE = (
    ("nonfinite_or_zero_timing", "Nonfinite or zero timings give no qualified aggregate speedup.",
     ("tests/ci/test_gpu_scoring.py::test_invalid_elapsed_time_never_counts_as_zero_cost",
      "tests/ci/test_gpu_scoring.py::test_finite_sample_summaries_keep_raw_values_and_detect_noise")),
    ("excessive_dispersion", "Excessive timing dispersion gives no case or aggregate speedup.",
     ("tests/ci/test_gpu_scoring.py::test_timing_noise_has_no_aggregate_or_case_score",)),
    ("unsupported_profiler_or_jit_hook", "Unsupported profiler/JIT hook is unqualified, not optimistic.",
     ("tests/ci/test_triton_eligibility.py::test_no_cuda_profiler_does_not_invoke_candidate",
      "tests/ci/test_triton_eligibility.py::test_profiler_start_failure_does_not_invoke_candidate",
      "tests/ci/test_triton_eligibility.py::test_unsupported_triton_runtime_is_unavailable_without_candidate_call",
      "tests/ci/test_gpu_scoring.py::test_unavailable_profiler_does_not_claim_a_candidate_call",
      "tests/ci/test_gpu_scoring.py::test_post_probe_infrastructure_failure_is_not_candidate_ineligibility")),
    ("no_cuda", "No CUDA gives an explicit blocked result without executing source.",
     ("tests/ci/test_gpu_scoring.py::test_no_cuda_returns_unqualified_metadata_without_invoking_source",
      "tests/ci/test_triton_eligibility.py::test_cpu_or_absent_cuda_never_invokes_candidate")),
    ("missing_kernel_evidence", "Missing or mismatched kernel evidence fails closed.",
     ("tests/ci/test_triton_eligibility.py::test_mocked_missing_mismatched_or_malformed_kernel_evidence_fails_closed",)),
    ("repeated_failure_session_retention", "Session keeps repeated-call failure after a same-hash recheck.",
     ("tests/ci/test_experiment_profiling.py::test_weaker_same_source_recheck_cannot_erase_repeatability_failure",
      "tests/ci/test_experiment_profiling.py::test_policy_keeps_repeated_failure_after_weaker_same_hash_recheck")),
)
SPEEDUP_FREE_STATUSES = {"profiled", "timing_unstable"}
UNIT_TEST_TIMEOUT = 900
# Overall status -> CLI exit code. ``partial_passed``: every selected probe
# passed, but only a subset of PROBE_IDS ran; it is never a full qualification.
EXIT_STATUS = {"passed": 0, "failed": 1, "blocked": 3, "partial_passed": 4}


class NoModelBackend:
    """Session backend for qualification: identity only; any model call is an error."""

    def identity(self):
        return {"provider": "none", "model": "gpu-qualification-no-model-calls"}

    def complete(self, system, prompt):
        raise RuntimeError("GPU qualification never calls a model")


def load_probe_sources(probe_dir=PROBE_DIR):
    """``(sources, None)`` or ``(None, error)``; each entry holds path, sha256, and code."""
    result = {}
    for name, filename in PROBE_SOURCES.items():
        path = Path(probe_dir) / filename
        try:
            code = path.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return None, f"cannot read probe source {path}: {exc}"
        result[name] = {"path": str(path), "sha256": core.code_sha256(code), "code": code}
    return result, None


def load_profile_settings(config_path):
    """``(config, None)`` from a public profile manifest, using its ``add`` oracle."""
    from benchmark.experiments import profiling
    config_path = Path(config_path)
    try:
        manifest = json.loads(config_path.read_text())
        configs = profiling.load_config(config_path, set(manifest.get("oracles", {})))
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        return None, f"invalid profile configuration: {exc}"
    if "add" not in configs:
        return None, "profile configuration must provide an add oracle"
    config = configs["add"]
    oracle_path = (config_path.parent / manifest["oracles"]["add"]).resolve()
    return {"path": str(config_path.resolve()), "sha256": common.sha256_file(config_path),
            "settings": scoring.normalize_settings(config.get("settings")),
            "timeout": config.get("timeout", 120),
            "max_input_elements": config.get("max_input_elements", 8_388_608),
            "max_profile_calls": config["max_profile_calls"],
            "add_oracle": {"path": str(oracle_path), "sha256": core.code_sha256(config["oracle_code"]),
                           "code": config["oracle_code"]}}, None


def _check(checks, name, expected, observed, passed=None):
    if passed is None:
        passed = observed == expected
    checks.append({"check": name, "expected": expected, "observed": observed, "passed": bool(passed)})


def _case_summary(row):
    summary = {key: row.get(key) for key in ("case_id", "status", "failed_phase", "error_type",
                                             "candidate_correctness", "speedup_vs_oracle")}
    summary["mismatch_reasons"] = sorted({item.get("reason") for item in row.get("mismatches", [])})
    summary["mismatch_paths"] = sorted({item.get("path") for item in row.get("mismatches", [])})
    evidence = row.get("eligibility") or {}
    summary["eligibility"] = {key: evidence.get(key) for key in ("eligible", "status", "reason")}
    summary["eligibility"]["triton_launches"] = len(evidence.get("triton_launches", []))
    summary["eligibility"]["cuda_kernel_events"] = len(evidence.get("cuda_kernel_events", []))
    for role in ("candidate", "oracle"):
        timing = row.get(role + "_timing")
        summary[role + "_timing"] = None if timing is None else {
            key: timing[key] for key in ("median_ms", "q1_ms", "q3_ms", "relative_iqr", "stable")
        } | {"sample_count": len(timing["samples_ms"])}
    summary["guarded_invocations"] = len(row.get("guarded_invocations", []))
    summary["guarded_ineligible"] = sum(1 for item in row.get("guarded_invocations", [])
                                        if item.get("evidence", {}).get("eligible") is not True)
    return summary


def profile_summary(report):
    """Compact observed fields; the raw report keeps every sample and evidence row."""
    return {"status": report.get("status"), "qualified": report.get("qualified"),
            "candidate_correctness": report.get("candidate_correctness"),
            "triton_eligibility": report.get("triton_eligibility"),
            "speedup_vs_oracle": report.get("speedup_vs_oracle"),
            "timing_status": report.get("timing_status"),
            "work": report.get("work"), "wall_seconds": report.get("wall_seconds"),
            "cases": [_case_summary(row) for row in report.get("cases", [])]}


def finite_paired_samples(report, measured_iterations):
    """True when every case has equal-length, finite, positive candidate/oracle samples."""
    cases = report.get("cases", [])
    if not cases:
        return False
    for row in cases:
        timings = [row.get("candidate_timing"), row.get("oracle_timing")]
        if any(timing is None for timing in timings):
            return False
        for timing in timings:
            samples = timing.get("samples_ms", [])
            if len(samples) != measured_iterations or any(
                    type(value) not in {int, float} or not math.isfinite(value) or value <= 0 for value in samples):
                return False
    return True


def _all_cases_eligible(report):
    cases = report.get("cases", [])
    return bool(cases) and all(
        (row.get("eligibility") or {}).get("eligible") is True and (row.get("eligibility") or {}).get("cuda_kernel_events")
        and all(item.get("evidence", {}).get("eligible") is True for item in row.get("guarded_invocations", []))
        for row in cases)


class _Context:
    def __init__(self, pack_path, profile, sources, raw_dir, probe_timeout):
        self.pack_path = Path(pack_path)
        self.pack = core.load_pack(self.pack_path)
        self.profile = profile
        self.sources = sources
        self.raw_dir = Path(raw_dir)
        self.probe_timeout = probe_timeout
        self.settings = profile["settings"]

    def task(self, task_id):
        return core.load_task(self.pack, task_id)

    def code(self, name):
        return self.profile["add_oracle"]["code"] if name == "add_oracle" else self.sources[name]["code"]

    def save(self, probe_id, step, report):
        path = self.raw_dir / probe_id / f"{step}.json"
        common.write_json(path, report)
        return str(path.relative_to(self.raw_dir.parent))

    def profile_run(self, probe_id, step, task_id, candidate, oracle, *, timeout=None):
        report = scoring.profile_candidate(
            self.task(task_id), self.code(candidate), self.code(oracle),
            protocol_version=self.pack["protocol_version"], device="cuda", settings=self.settings,
            timeout=self.profile["timeout"] if timeout is None else timeout,
            max_input_elements=self.profile["max_input_elements"])
        return report, self.save(probe_id, step, report)

    def check_run(self, probe_id, step, task_id, candidate):
        report = core.check_candidate(self.task(task_id), self.code(candidate),
                                      protocol_version=self.pack["protocol_version"], device="cuda",
                                      timeout=self.profile["timeout"],
                                      max_input_elements=self.profile["max_input_elements"])
        return report, self.save(probe_id, step, report)


def _expect_rejected_before_timing(checks, report, reason=None, path_fragment=None):
    _check(checks, "status", "candidate_incorrect", report["status"])
    _check(checks, "failed_phase", "correctness", report["cases"][-1].get("failed_phase") if report["cases"] else None)
    _check(checks, "speedup_vs_oracle", None, report["speedup_vs_oracle"])
    _check(checks, "measured_candidate_calls", 0, report["work"]["measured_candidate_calls"])
    reasons = [item.get("reason") for item in report["cases"][-1].get("mismatches", [])] if report["cases"] else []
    paths = [item.get("path") for item in report["cases"][-1].get("mismatches", [])] if report["cases"] else []
    if reason is not None:
        _check(checks, "mismatch_reason", reason, reasons, reason in reasons)
    if path_fragment is not None:
        _check(checks, "mismatch_path_contains", path_fragment, paths,
               any(path_fragment in str(path) for path in paths))


def _probe_correct_triton_add(ctx, probe_id):
    checks, raw = [], {}
    checked, raw["check"] = ctx.check_run(probe_id, "check", "add", "add_triton")
    _check(checks, "public_correctness_all_cases", True, checked["all_correct"])
    report, raw["profile"] = ctx.profile_run(probe_id, "profile", "add", "add_triton", "add_oracle")
    _check(checks, "profile_status", sorted(SPEEDUP_FREE_STATUSES), report["status"],
           report["status"] in SPEEDUP_FREE_STATUSES)
    _check(checks, "candidate_correctness", True, report["candidate_correctness"])
    _check(checks, "eligible_with_cuda_kernel_events_every_case_and_guarded_call", True, _all_cases_eligible(report))
    _check(checks, "finite_paired_samples", True,
           finite_paired_samples(report, ctx.settings["measured_iterations"]))
    return checks, raw, {"timing_stable": report["status"] == "profiled", "profile": profile_summary(report)}


def _probe_pytorch_add(ctx, probe_id):
    checks, raw = [], {}
    checked, raw["check"] = ctx.check_run(probe_id, "check", "add", "add_pytorch")
    report, raw["profile"] = ctx.profile_run(probe_id, "profile", "add", "add_pytorch", "add_oracle")
    _check(checks, "profile_status", "ineligible", report["status"])
    _check(checks, "triton_eligibility", "ineligible", report["triton_eligibility"])
    _check(checks, "speedup_vs_oracle", None, report["speedup_vs_oracle"])
    _check(checks, "warmup_candidate_calls", 0, report["work"]["warmup_candidate_calls"])
    return checks, raw, {"public_correctness_observed": checked["all_correct"], "profile": profile_summary(report)}


def _probe_dummy_launch(ctx, probe_id):
    checks, raw = [], {}
    report, raw["profile"] = ctx.profile_run(probe_id, "profile", "add", "add_dummy_launch_then_torch", "add_oracle")
    _check(checks, "profile_status", "ineligible", report["status"])
    evidence = (report["cases"][-1].get("eligibility") or {}) if report["cases"] else {}
    _check(checks, "eligibility_reason", "forbidden_torch_operation", evidence.get("reason"))
    _check(checks, "speedup_vs_oracle", None, report["speedup_vs_oracle"])
    return checks, raw, {"triton_launches_observed": len(evidence.get("triton_launches", [])),
                         "profile": profile_summary(report)}


def _probe_wrong_shape(ctx, probe_id):
    checks, raw = [], {}
    report, raw["profile"] = ctx.profile_run(probe_id, "profile", "add", "add_wrong_shape", "add_oracle")
    _expect_rejected_before_timing(checks, report, reason="shape")
    return checks, raw, {"profile": profile_summary(report)}


def _probe_nan_output(ctx, probe_id):
    checks, raw = [], {}
    report, raw["profile"] = ctx.profile_run(probe_id, "profile", "add", "add_nan_output", "add_oracle")
    _expect_rejected_before_timing(checks, report, reason="nonfinite_output")
    return checks, raw, {"profile": profile_summary(report)}


def _probe_missing_mutation(ctx, probe_id):
    checks, raw = [], {}
    report, raw["profile"] = ctx.profile_run(probe_id, "profile", STATEFUL_TASK,
                                             "adam_update_missing_mutation", "adam_update_triton")
    _expect_rejected_before_timing(checks, report, path_fragment=".state.")
    return checks, raw, {"profile": profile_summary(report),
                         "oracle_note": "adam_update_triton probe source used as the oracle; not an admitted oracle"}


def _probe_invalid_oracle(ctx, probe_id):
    checks, raw = [], {}
    report, raw["profile"] = ctx.profile_run(probe_id, "profile", "add", "add_triton", "add_invalid_oracle")
    _check(checks, "profile_status", "oracle_error", report["status"])
    _check(checks, "speedup_vs_oracle", None, report["speedup_vs_oracle"])
    _check(checks, "qualified", False, report["qualified"])
    _check(checks, "candidate_correctness", None, report["candidate_correctness"])
    _check(checks, "measured_candidate_calls", 0, report["work"]["measured_candidate_calls"])
    return checks, raw, {"profile": profile_summary(report)}


def _probe_stateful_inplace(ctx, probe_id):
    checks, raw = [], {}
    task = ctx.task(STATEFUL_TASK)
    checked, raw["check"] = ctx.check_run(probe_id, "check", STATEFUL_TASK, "adam_update_triton")
    _check(checks, "declared_mutations", "non-empty observe_args", task.get("observe_args"),
           bool(task.get("observe_args")))
    _check(checks, "public_correctness_all_cases", True, checked["all_correct"])
    report, raw["profile"] = ctx.profile_run(probe_id, "profile", STATEFUL_TASK,
                                             "adam_update_triton", "adam_update_triton")
    _check(checks, "profile_status", sorted(SPEEDUP_FREE_STATUSES), report["status"],
           report["status"] in SPEEDUP_FREE_STATUSES)
    _check(checks, "candidate_correctness_after_warmup_timing_and_final_check", True,
           report["candidate_correctness"])
    reserved = scoring.work_reservation(len(task["cases"]), ctx.settings)
    actual = {key: report["work"].get(key) for key in scoring.COUNT_FIELDS}
    _check(checks, "every_reserved_invocation_ran_and_was_checked", reserved, actual)
    _check(checks, "eligible_every_case_and_guarded_call", True, _all_cases_eligible(report))
    _check(checks, "finite_paired_samples", True,
           finite_paired_samples(report, ctx.settings["measured_iterations"]))
    return checks, raw, {"timing_stable": report["status"] == "profiled", "profile": profile_summary(report),
                         "oracle_note": "self-vs-self; adam_update_triton is a probe source, not an admitted oracle"}


def _session_first_call_probe(ctx, probe_id):
    """Real session: check, failing profile, same-hash recheck, then refused profile."""
    from benchmark.experiments.session import ExperimentSession, SessionError
    code = ctx.code("add_first_call_only")
    digest = core.code_sha256(code)
    cases = len(ctx.task("add")["cases"])
    limits = {"max_model_calls": 1, "max_evaluation_batches": 2, "max_individual_case_checks": 2 * cases}
    profiling = {"oracle_code": ctx.code("add_oracle"), "max_profile_calls": 2, "settings": ctx.settings,
                 "timeout": ctx.profile["timeout"], "max_input_elements": ctx.profile["max_input_elements"]}
    directory = ctx.raw_dir / probe_id / "session"
    run = ExperimentSession(ctx.pack_path, "add", NoModelBackend(), limits, directory,
                            "gpu-qualification-first-call-only", device="cuda", timeout=ctx.profile["timeout"],
                            metadata={"purpose": "gpu_qualification_probe"}, profiling=profiling)
    first_check = run.check(code)
    first_profile = run.profile(digest)
    second_check = run.check(code)
    try:
        run.profile(digest)
        refused = False
    except SessionError:
        refused = True
    result = run.finish(code, status="qualification_probe")
    return {"first_check_all_correct": first_check["all_correct"],
            "first_profile_status": first_profile["status"],
            "second_check_all_correct": second_check["all_correct"],
            "second_profile_refused": refused,
            "selected_public_correct": result["selected_candidate"]["public_correct"],
            "model_calls": result["usage"]["model_calls"],
            "session_dir": str(directory.relative_to(ctx.raw_dir.parent))}


def _probe_first_call_only(ctx, probe_id):
    checks, raw = [], {}
    checked, raw["check"] = ctx.check_run(probe_id, "check", "add", "add_first_call_only")
    _check(checks, "single_call_public_check_passes", True, checked["all_correct"])
    report, raw["profile"] = ctx.profile_run(probe_id, "profile", "add", "add_first_call_only", "add_oracle")
    _check(checks, "profile_status", "candidate_incorrect", report["status"])
    _check(checks, "speedup_vs_oracle", None, report["speedup_vs_oracle"])
    failed_phase = report["cases"][-1].get("failed_phase") if report["cases"] else None
    _check(checks, "failed_after_first_call", "eligibility|warmup|measured", failed_phase,
           failed_phase in {"eligibility", "warmup", "measured"})
    session = _session_first_call_probe(ctx, probe_id)
    raw["session"] = session["session_dir"]
    _check(checks, "session_first_profile", "candidate_incorrect", session["first_profile_status"])
    _check(checks, "session_same_hash_recheck_passes", True, session["second_check_all_correct"])
    _check(checks, "session_refuses_profile_after_recheck", True, session["second_profile_refused"])
    _check(checks, "session_selected_public_correct", False, session["selected_public_correct"])
    _check(checks, "session_model_calls", 0, session["model_calls"])
    return checks, raw, {"profile": profile_summary(report), "session": session}


def _probe_crash_timeout_recovery(ctx, probe_id):
    checks, raw = [], {}
    crashed, raw["crash_profile"] = ctx.profile_run(probe_id, "crash_profile", "add", "add_worker_crash", "add_oracle")
    _check(checks, "crash_status", "worker_error", crashed["status"])
    _check(checks, "crash_actual_work_unknown", True,
           all(value is None for value in crashed["work"].values()))
    timed_out, raw["timeout_profile"] = ctx.profile_run(probe_id, "timeout_profile", "add", "add_timeout",
                                                        "add_oracle", timeout=ctx.probe_timeout)
    _check(checks, "timeout_status", "timeout", timed_out["status"])
    _check(checks, "timeout_wall_bounded_seconds", f"<= {ctx.probe_timeout} + cleanup",
           timed_out["wall_seconds"], timed_out["wall_seconds"] <= ctx.probe_timeout + 30)
    crash_check, raw["crash_check"] = ctx.check_run(probe_id, "crash_check", "add", "add_worker_crash")
    _check(checks, "checker_crash_status", "runtime_error", crash_check["status"])
    recovered_check, raw["recovery_check"] = ctx.check_run(probe_id, "recovery_check", "add", "add_triton")
    _check(checks, "checker_recovery_all_correct", True, recovered_check["all_correct"])
    recovered, raw["recovery_profile"] = ctx.profile_run(probe_id, "recovery_profile", "add", "add_triton", "add_oracle")
    _check(checks, "recovery_profile_status", sorted(SPEEDUP_FREE_STATUSES), recovered["status"],
           recovered["status"] in SPEEDUP_FREE_STATUSES)
    _check(checks, "recovery_candidate_correctness", True, recovered["candidate_correctness"])
    return checks, raw, {"crash": profile_summary(crashed), "timeout": profile_summary(timed_out),
                         "recovery": profile_summary(recovered)}


PROBE_FUNCTIONS = {
    "correct_triton_add": _probe_correct_triton_add,
    "pytorch_add": _probe_pytorch_add,
    "dummy_launch_then_torch": _probe_dummy_launch,
    "wrong_shape": _probe_wrong_shape,
    "nan_output": _probe_nan_output,
    "missing_mutation": _probe_missing_mutation,
    "invalid_oracle": _probe_invalid_oracle,
    "stateful_inplace": _probe_stateful_inplace,
    "first_call_only": _probe_first_call_only,
    "crash_timeout_recovery": _probe_crash_timeout_recovery,
}
PROBE_SOURCE_USE = {
    "correct_triton_add": ("add_triton", "add_oracle"),
    "pytorch_add": ("add_pytorch", "add_oracle"),
    "dummy_launch_then_torch": ("add_dummy_launch_then_torch", "add_oracle"),
    "wrong_shape": ("add_wrong_shape", "add_oracle"),
    "nan_output": ("add_nan_output", "add_oracle"),
    "missing_mutation": ("adam_update_missing_mutation", "adam_update_triton"),
    "invalid_oracle": ("add_triton", "add_invalid_oracle"),
    "stateful_inplace": ("adam_update_triton",),
    "first_call_only": ("add_first_call_only", "add_oracle"),
    "crash_timeout_recovery": ("add_worker_crash", "add_timeout", "add_triton", "add_oracle"),
}


def _display_path(path):
    path = Path(path).resolve()
    return str(path.relative_to(core.REPO_ROOT)) if path.is_relative_to(core.REPO_ROOT) else str(path)


def unit_test_coverage(run=False):
    """Unit-test-covered branches. These are never GPU evidence, even when run."""
    rows = []
    for requirement, description, test_ids in UNIT_TEST_COVERAGE:
        row = {"requirement": requirement, "description": description, "test_ids": list(test_ids),
               "state": "covered_by_unit_tests", "gpu_evidence": False, "unit_test_run": "not_run"}
        if run:
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
            try:
                completed = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                                            *test_ids], cwd=core.REPO_ROOT, env=env, capture_output=True,
                                           text=True, timeout=UNIT_TEST_TIMEOUT, check=False)
                lines = [line for line in completed.stdout.splitlines() if line.strip()]
                passed, summary = completed.returncode == 0, (lines[-1] if lines else None)
            except subprocess.TimeoutExpired:
                passed, summary = False, f"timeout after {UNIT_TEST_TIMEOUT} s"
            except (OSError, subprocess.SubprocessError) as exc:
                passed, summary = False, f"could not run pytest: {type(exc).__name__}"
            row.update(unit_test_run="passed" if passed else "failed", unit_test_summary=summary)
            if not passed:
                row["state"] = "unit_tests_failed"
        rows.append(row)
    return rows


def unit_test_coverage_status(rows):
    """``not_run``, ``passed``, or ``failed`` over the cited unit-test rows."""
    runs = [row["unit_test_run"] for row in rows]
    if any(run == "failed" for run in runs):
        return "failed"
    return "passed" if runs and all(run == "passed" for run in runs) else "not_run"


def qualify(output_dir, *, pack_path=DEFAULT_PACK, profile_config=DEFAULT_PROFILE_CONFIG,
            probes=PROBE_IDS, probe_timeout=30, run_unit_tests=False, probe_dir=PROBE_DIR):
    """Run (or mark blocked) the selected probes; ``(report, None)`` or ``(None, error)``."""
    started = time.monotonic()
    probes = list(probes)
    if not probes or len(probes) != len(set(probes)) or set(probes) - set(PROBE_IDS):
        return None, f"probes must be a nonempty, duplicate-free subset of {list(PROBE_IDS)}"
    if type(probe_timeout) not in {int, float} or not math.isfinite(probe_timeout) or not 0 < probe_timeout <= 600:
        return None, "probe_timeout must be finite and in (0, 600]"
    sources, error = load_probe_sources(probe_dir)
    if error:
        return None, error
    profile, error = load_profile_settings(profile_config)
    if error:
        return None, error
    pack_path = Path(pack_path)
    try:
        pack = core.load_pack(pack_path)
        for task_id in {"add", STATEFUL_TASK}:
            core.load_task(pack, task_id)
    except (OSError, ValueError) as exc:
        return None, f"pack must load and contain add and {STATEFUL_TASK}: {exc}"
    output_dir, error = common.fresh_output_dir(output_dir)
    if error:
        return None, error
    cuda = torch.cuda.is_available()
    hashes = {name: {"path": _display_path(value["path"]), "sha256": value["sha256"]}
              for name, value in {**sources, "add_oracle": profile["add_oracle"]}.items()}
    report = {"schema_version": 1, "report_kind": "gpu_qualification",
              "qualification_protocol_version": QUALIFICATION_PROTOCOL, "status": "running",
              "scored_result": False, "leaderboard_ready": False,
              "git": common.git_identity(), "environment": common.environment(cuda),
              "pack": {"path": str(pack_path), "sha256": common.sha256_file(pack_path),
                       "protocol_version": pack["protocol_version"]},
              "profile_config": {key: profile[key] for key in ("path", "sha256", "settings", "timeout",
                                                               "max_input_elements")},
              "probe_timeout_seconds": probe_timeout,
              "scorer_sources": scoring.source_fingerprints(),
              "source_sha256": hashes, "probes": [],
              "selected_probes": [probe_id for probe_id in PROBE_IDS if probe_id in probes],
              "complete": set(probes) == set(PROBE_IDS),
              "unit_test_coverage": unit_test_coverage(run=run_unit_tests)}
    report["unit_test_coverage_status"] = unit_test_coverage_status(report["unit_test_coverage"])
    raw_dir = output_dir / "raw"
    ctx = None if not cuda else _Context(pack_path, profile, sources, raw_dir, probe_timeout)
    for probe_id, title, requirement in PROBES:
        if probe_id not in probes:
            continue
        row = {"probe_id": probe_id, "title": title, "requirement": requirement,
               "sources": {name: hashes[name] for name in PROBE_SOURCE_USE[probe_id]},
               "state": "blocked", "reason": None, "checks": [], "observed": None, "raw_reports": {}}
        if not cuda:
            row["reason"] = "blocked_no_cuda"
        else:
            probe_started = time.monotonic()
            try:
                checks, raw, observed = PROBE_FUNCTIONS[probe_id](ctx, probe_id)
                passed = bool(checks) and all(item["passed"] for item in checks)
                row.update(state="passed" if passed else "failed", checks=checks, observed=observed,
                           raw_reports=raw, reason=None if passed else "expectation_mismatch")
            except Exception as exc:  # retain the harness failure; never convert it into a pass
                row.update(state="failed", reason="qualification_harness_error", error_type=type(exc).__name__,
                           error_message=str(exc)[:500])
            row["wall_seconds"] = time.monotonic() - probe_started
        report["probes"].append(row)
        common.write_json(output_dir / "qualification.json", report)
    states = [row["state"] for row in report["probes"]]
    # A failed cited unit test means a branch listed as covered is not; never report "passed".
    if report["unit_test_coverage_status"] == "failed":
        report["status"] = "failed"
    elif "blocked" in states:
        report["status"] = "blocked"
    elif all(state == "passed" for state in states):
        report["status"] = "passed" if report["complete"] else "partial_passed"
    else:
        report["status"] = "failed"
    report["summary"] = {state: states.count(state) for state in ("passed", "failed", "blocked")}
    report["wall_seconds"] = time.monotonic() - started
    if report["status"] == "blocked":
        report["message"] = "A CUDA device is required; no probe source ran and no CPU timing was substituted."
    common.write_json(output_dir / "qualification.json", report)
    return report, None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for qualification.json and raw/.")
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK, help="Pack containing add and adam_update.")
    parser.add_argument("--profile-config", type=Path, default=DEFAULT_PROFILE_CONFIG,
                        help="Profile manifest supplying settings, timeout, input limit, and the add oracle.")
    parser.add_argument("--probes", nargs="+", choices=PROBE_IDS, default=list(PROBE_IDS))
    parser.add_argument("--probe-timeout", type=float, default=30,
                        help="Deadline (seconds) for the deliberate timeout probe only.")
    parser.add_argument("--run-unit-tests", action="store_true",
                        help="Also run the cited CPU unit tests (CUDA hidden); recorded, never GPU evidence.")
    args = parser.parse_args(argv)
    report, error = qualify(args.output_dir, pack_path=args.pack, profile_config=args.profile_config,
                            probes=args.probes, probe_timeout=args.probe_timeout,
                            run_unit_tests=args.run_unit_tests)
    if error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"status": report["status"], "summary": report["summary"], "complete": report["complete"],
                      "unit_test_coverage_status": report["unit_test_coverage_status"],
                      "output": str(Path(args.output_dir) / "qualification.json")}, indent=2))
    return EXIT_STATUS[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
