"""Manifest accounting and public-family boundaries; no model or GPU execution."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from benchmark.taskpacks import core

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("experiment_planner", ROOT / "scripts/plan_harness_experiments.py")
planner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(planner)


@pytest.fixture
def pack_path(tmp_path):
    pack = core.load_pack(ROOT / "benchmark/taskpacks/pilot.json")
    pack["tasks"] = pack["tasks"][:3]
    for task, family in zip(pack["tasks"], ("elementwise", "normalization", "matmul")):
        task["family"] = family
    variant = copy.deepcopy(pack["tasks"][0])
    variant["id"] = "add_variant"
    pack["tasks"].append(variant)
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(pack))
    return path


def test_default_plan_has_27_unexecuted_runs_and_full_batch_budget(pack_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Planner must not execute inputs, references, kernels, or GPU probes")
    for name in ("materialize_case", "check_candidate"):
        monkeypatch.setattr(core, name, forbidden)
    monkeypatch.setattr(core.torch.cuda, "is_available", forbidden)
    plan = planner.build_plan(pack_path, model="example-model-version")
    assert plan["reservation_totals"] == {
        "runs": 27, "max_model_calls": 270, "max_evaluation_batches": 270,
        "max_individual_case_checks": 1080,
    }
    assert len({job["run_id"] for job in plan["jobs"]}) == 27
    assert plan["execution_status"] == "not_run"
    for job in plan["jobs"]:
        assert job["execution_status"] == "not_run"
        assert job["requested_model_seed"] is None
        assert len(job["public_case_ids"]) == 4
        assert job["pack_sha256"] == hashlib.sha256(pack_path.read_bytes()).hexdigest()
        assert job["reference_sha256"] == hashlib.sha256(
            (ROOT / "benchmark/taskpacks/references.py").read_bytes()).hexdigest()
        assert job["input_spec_sha256"] == planner.digest(plan["public_input_specs"][job["task"]])
        assert job["limits"]["max_individual_case_checks"] == 40
    assert planner.build_plan(pack_path, model="example-model-version") == plan


def test_family_partition_keeps_variants_together_without_creating_final_test(pack_path):
    plan = planner.build_plan(pack_path, model="test", validation_families=["elementwise"],
                              operators=["add", "add_variant", "matmul"])
    parts = plan["partitions"]
    assert parts["scope"] == "entire_public_pack"
    assert parts["is_private_final_test"] is False
    assert parts["selection_validation"]["task_ids"] == ["add", "add_variant"]
    assert parts["development"]["task_ids"] == ["log_softmax", "matmul"]
    assert not set(parts["development"]["families"]) & set(parts["selection_validation"]["families"])
    assert all(job["split"] == ("development" if job["task"] == "matmul" else "selection_validation")
               for job in plan["jobs"])


@pytest.mark.parametrize("change", [
    {"operators": ["fake_task"]}, {"operators": ["add", "add"]},
    {"methods": ["dynamic", "dynamic"]}, {"methods": ["fake_method"]},
    {"repeats": 0}, {"max_model_calls": -1}, {"max_evaluations": 0},
    {"validation_families": ["unknown"]},
    {"validation_families": ["elementwise", "elementwise"]},
    {"validation_families": ["elementwise", "normalization", "matmul"]},
    {"model": "  "}, {"model_seed": -1},
])
def test_invalid_plan_arguments_fail_before_writing(pack_path, change):
    with pytest.raises(ValueError):
        planner.build_plan(pack_path, **{"model": "test", **change})


def test_split_requires_complete_metadata_and_duplicate_task_ids_fail(pack_path):
    pack = json.loads(pack_path.read_text())
    del pack["tasks"][0]["family"]
    pack_path.write_text(json.dumps(pack))
    with pytest.raises(ValueError, match="family for every task"):
        planner.build_plan(pack_path, model="test", validation_families=["matmul"])
    assert planner.build_plan(pack_path, model="test")["reservation_totals"]["runs"] == 27
    pack["tasks"][1]["id"] = "add"
    pack_path.write_text(json.dumps(pack))
    with pytest.raises(ValueError, match="duplicate task id"):
        planner.build_plan(pack_path, model="test")


def test_input_changes_change_manifest_identity_and_requested_seed_is_only_a_record(pack_path):
    before = planner.build_plan(pack_path, model="test", model_seed=10)
    assert {job["requested_model_seed"] for job in before["jobs"]} == {10, 11, 12}
    assert "not verified" in before["seed_policy"]
    pack = json.loads(pack_path.read_text())
    pack["tasks"][0]["cases"][0]["seed"] += 1
    pack_path.write_text(json.dumps(pack))
    after = planner.build_plan(pack_path, model="test", model_seed=10)
    assert before["plan_id"] != after["plan_id"]
    assert before["jobs"][0]["input_spec_sha256"] != after["jobs"][0]["input_spec_sha256"]


def test_cli_writes_only_plan_and_protects_pack(pack_path, tmp_path):
    output = tmp_path / "reports/plan.json"
    assert planner.main(["--pack", str(pack_path), "--model", "test", "--output", str(output)]) == 0
    assert json.loads(output.read_text())["reservation_totals"]["runs"] == 27
    original = pack_path.read_bytes()
    with pytest.raises(SystemExit):
        planner.main(["--pack", str(pack_path), "--model", "test", "--output", str(pack_path)])
    assert pack_path.read_bytes() == original
