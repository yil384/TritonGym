"""Integration checks for public/final boundaries and disposable evaluation workers."""
from __future__ import annotations

import copy
import hashlib
import inspect
import json

import pytest
import torch

from benchmark.taskpacks import cli
from benchmark.taskpacks.core import (
    REPO_ROOT,
    PackError,
    check_candidate,
    code_sha256,
    compare_tree,
    final_check,
    load_pack,
    load_task,
)


GOOD_ADD = "def triton_add(a, b):\n    return a + b\n"


@pytest.fixture
def add_task():
    return load_task(load_pack(), "add")


def private_file(tmp_path, add_task, *, reuse_public_shape=False):
    assert not tmp_path.resolve().is_relative_to(REPO_ROOT)
    case = copy.deepcopy(add_task["cases"][0])
    case["id"] = "private_case"
    case["seed"] = 982451653
    if not reuse_public_shape:
        for arg in case["args"]:
            arg["shape"] = [3, 5]
    path = tmp_path / "private.json"
    path.write_text(json.dumps({"schema_version": 1, "task_id": "add", "cases": [case]}))
    return path


def test_public_api_has_no_private_case_switch(add_task):
    parameters = inspect.signature(check_candidate).parameters
    assert not {"final", "hidden", "cases_file", "expected_sha256"}.intersection(parameters)
    with pytest.raises(TypeError):
        check_candidate(add_task, GOOD_ADD, protocol_version="test", final=True)


@pytest.mark.parametrize("names", ["API_KEY", ["HAS=VALUE"], ["with space"], [None], {"API_KEY"}])
def test_public_check_rejects_invalid_redaction_configuration(add_task, names):
    with pytest.raises(PackError, match="redact_env"):
        check_candidate(add_task, GOOD_ADD, protocol_version="test", redact_env=names)


def test_public_cli_rejects_private_case_options(tmp_path, capsys):
    candidate = tmp_path / "candidate.py"
    candidate.write_text(GOOD_ADD)
    with pytest.raises(SystemExit) as exc:
        cli.main(["check", "--task", "add", "--code", str(candidate),
                  "--cases-file", str(tmp_path / "private.json")])
    assert exc.value.code == 2
    assert "outer final command" in capsys.readouterr().err


def test_final_rejects_a_changed_submission_before_execution(tmp_path, add_task):
    path = private_file(tmp_path, add_task)
    with pytest.raises(PackError, match="changed after it was frozen"):
        final_check(add_task, GOOD_ADD + "# changed\n", cases_file=path,
                    expected_sha256=code_sha256(GOOD_ADD), protocol_version="test")


def test_final_rejects_public_shapes_even_with_new_ids_and_seeds(tmp_path, add_task):
    path = private_file(tmp_path, add_task, reuse_public_shape=True)
    with pytest.raises(PackError, match="shapes absent from the public set"):
        final_check(add_task, GOOD_ADD, cases_file=path,
                    expected_sha256=code_sha256(GOOD_ADD), protocol_version="test")


def test_final_rejects_case_file_inside_repository(add_task):
    with pytest.raises(PackError, match="outside the repository"):
        final_check(add_task, GOOD_ADD, cases_file=REPO_ROOT / "private.json",
                    expected_sha256=code_sha256(GOOD_ADD), protocol_version="test")


@pytest.mark.parametrize("manifest", [[], {"schema_version": True, "task_id": "add", "cases": []}])
def test_final_rejects_malformed_manifest_as_configuration_error(tmp_path, add_task, manifest):
    path = tmp_path / "invalid-private.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(PackError, match="invalid private-case schema"):
        final_check(add_task, GOOD_ADD, cases_file=path,
                    expected_sha256=code_sha256(GOOD_ADD), protocol_version="test")


def test_final_accepts_frozen_code_on_external_held_out_shapes(tmp_path, add_task):
    path = private_file(tmp_path, add_task)
    report = final_check(add_task, GOOD_ADD, cases_file=path,
                         expected_sha256=code_sha256(GOOD_ADD),
                         protocol_version="test", device="cpu", timeout=15)
    assert report["all_correct"]
    assert report["candidate_sha256"] == code_sha256(GOOD_ADD)
    assert report["suite_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["evaluation_split"] == "hidden_shapes"
    assert report["case_results_visibility"] == "evaluator_only"
    assert report["timing_status"] == "not_measured"
    assert report["latency_ms"] is None


def test_final_cli_hashes_the_original_crlf_source_bytes(tmp_path, add_task, capsys):
    path = private_file(tmp_path, add_task)
    candidate = tmp_path / "windows_candidate.py"
    source_bytes = GOOD_ADD.replace("\n", "\r\n").encode("utf-8")
    candidate.write_bytes(source_bytes)
    output = tmp_path / "final-report.json"
    digest = hashlib.sha256(source_bytes).hexdigest()
    assert cli.main(["final", "--task", "add", "--code", str(candidate),
                     "--cases-file", str(path), "--expected-sha256", digest,
                     "--device", "cpu", "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["candidate_sha256"] == digest
    assert json.loads(capsys.readouterr().out)["all_correct"]


def test_crashed_and_timed_out_workers_do_not_poison_later_checks(add_task):
    # A small valid case keeps this an execution-isolation check, not a workload test.
    add_task["cases"] = add_task["cases"][:1]
    common = {"protocol_version": "test", "device": "cpu"}
    crashed = check_candidate(add_task, "import os\nos._exit(7)\n", timeout=15, **common)
    assert not crashed["all_correct"]
    assert crashed["status"] == "runtime_error"

    hanging = "def triton_add(a, b):\n    while True:\n        pass\n"
    timed_out = check_candidate(add_task, hanging, timeout=2, **common)
    assert not timed_out["all_correct"]
    assert timed_out["status"] == "timeout"

    recovered = check_candidate(add_task, GOOD_ADD, timeout=15, **common)
    assert recovered["all_correct"]


def test_large_integer_scalar_is_not_rounded_into_equality():
    ref = torch.tensor(2**53, dtype=torch.int64)
    out = torch.tensor(2**53 + 1, dtype=torch.int64)
    mismatch = compare_tree(out, ref, atol=1e10, rtol=1e10)
    assert mismatch[0]["reason"] == "discrete_values"
    assert compare_tree(ref.clone(), ref, atol=0, rtol=0) == []


def test_complex_scalar_preserves_imaginary_difference():
    real = torch.tensor(1.0)
    wrong_type = torch.tensor(1.0 + 1.0j)
    assert compare_tree(wrong_type, real, atol=0, rtol=0)[0]["reason"] == "dtype"
    ref = torch.tensor(1.0 + 2.0j, dtype=torch.complex128)
    out = torch.tensor(1.0 + 3.0j, dtype=torch.complex128)
    mismatch = compare_tree(out, ref, atol=0, rtol=0)
    assert mismatch[0]["reason"] == "values"
    assert mismatch[0]["max_abs"] == 1.0


def test_container_structure_and_boolean_values_remain_exact():
    ref = {"value": (torch.tensor(True),)}
    assert compare_tree({"value": [torch.tensor(True)]}, ref, atol=0, rtol=0)[0]["reason"] == "output_structure"
    assert compare_tree({"value": (torch.tensor(False),)}, ref, atol=10, rtol=10)[0]["reason"] == "discrete_values"
    assert compare_tree({"renamed": ref["value"]}, ref, atol=0, rtol=0)[0]["reason"] == "output_keys"
