"""Derived public packs: exact parent copies with recorded provenance (CPU only)."""
import hashlib
import json

import pytest
import torch

from benchmark.taskpacks import core, gpu_validate
from scripts import derive_task_pack as derive
from scripts.plan_harness_experiments import build_plan


PARENT = core.REPO_ROOT / "benchmark/taskpacks/development.json"
CHECKED_IN = core.REPO_ROOT / "benchmark/taskpacks/derived/starting-oracles.json"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_derived_pack_copies_exact_tasks_in_order_without_touching_parent():
    before = _sha(PARENT)
    pack, error = derive.derive_pack(PARENT, ["matmul", "add"], "test selection")
    assert error is None
    assert _sha(PARENT) == before
    parent = core.load_pack(PARENT)
    assert [task["id"] for task in pack["tasks"]] == ["matmul", "add"]
    for task in pack["tasks"]:
        original = core.load_task(parent, task["id"])
        assert task == original
        assert core.task_fingerprints(task) == core.task_fingerprints(original)
    provenance = pack["derived_from"]
    assert provenance["parent_pack"] == "benchmark/taskpacks/development.json"
    assert provenance["parent_pack_sha256"] == before
    assert provenance["selected_task_ids"] == ["matmul", "add"]
    assert provenance["selection_rule"] == "exact_parent_task_definitions_no_edits"
    assert pack["protocol_version"] == parent["protocol_version"]
    assert pack["purpose"] == "test selection"


@pytest.mark.parametrize("tasks,purpose,message", [
    (["add", "not_a_task"], "p", "unknown task ids"),
    (["add", "add"], "p", "duplicates"),
    ([], "p", "at least one"),
    (["add"], " ", "purpose"),
])
def test_invalid_selection_is_an_error(tasks, purpose, message):
    pack, error = derive.derive_pack(PARENT, tasks, purpose)
    assert pack is None and message in error


def test_cannot_derive_from_a_derived_pack():
    pack, error = derive.derive_pack(CHECKED_IN, ["add"], "nested")
    assert pack is None and "primary pack" in error


def test_checked_in_starting_pack_is_current_and_loads_everywhere(tmp_path, monkeypatch):
    provenance, error = derive.verify_derived_pack(CHECKED_IN)
    assert error is None, error
    assert provenance["selected_task_ids"] == ["add", "log_softmax", "matmul"]
    assert provenance["parent_pack_sha256"] == _sha(PARENT)
    pack = core.load_pack(CHECKED_IN)
    assert [task["id"] for task in pack["tasks"]] == ["add", "log_softmax", "matmul"]
    plan = build_plan(CHECKED_IN, model="scripted-smoke", repeats=1)
    assert len(plan["jobs"]) == 9 and plan["pack_sha256"] == _sha(CHECKED_IN)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    report = gpu_validate.validate_gpu(CHECKED_IN, output=tmp_path / "gpu.json",
                                       oracle_dir=core.REPO_ROOT / "examples/experiments/oracles")
    assert report["status"] == "blocked_no_cuda" and report["tasks"] == []
    assert report["identity"]["pack_sha256"] == _sha(CHECKED_IN)


def test_edited_or_stale_derived_pack_is_detected(tmp_path):
    pack = json.loads(CHECKED_IN.read_text())
    pack["tasks"][0]["atol"] = 1e-3
    edited = tmp_path / "edited.json"
    edited.write_text(derive.render(pack))
    provenance, error = derive.verify_derived_pack(edited)
    assert provenance is None and "stale or edited" in error
    pack = json.loads(CHECKED_IN.read_text())
    pack["derived_from"]["parent_pack_sha256"] = "0" * 64
    stale = tmp_path / "stale.json"
    stale.write_text(derive.render(pack))
    assert derive.verify_derived_pack(stale)[1] is not None
    plain = tmp_path / "plain.json"
    plain.write_text(PARENT.read_text())
    assert "provenance" in derive.verify_derived_pack(plain)[1]


def test_cli_writes_checks_and_rejects_unknown_tasks(tmp_path, capsys):
    output = tmp_path / "derived.json"
    assert derive.main(["--tasks", "add", "adam_update", "--purpose", "stateful probe pack",
                        "--output", str(output)]) == 0
    assert derive.main(["--check", "--output", str(output)]) == 0
    assert [task["id"] for task in core.load_pack(output)["tasks"]] == ["add", "adam_update"]
    with pytest.raises(SystemExit):
        derive.main(["--tasks", "nope", "--output", str(tmp_path / "bad.json")])
    assert not (tmp_path / "bad.json").exists()
    with pytest.raises(SystemExit):
        derive.main(["--tasks", "add", "--output", str(PARENT)])
    capsys.readouterr()
