"""Admission inventory: one entry per pack task, monotone evidence-backed statuses."""
import copy
import hashlib
import json

import pytest

from benchmark.taskpacks import admission, core


@pytest.fixture
def inventory():
    loaded, error = admission.load_inventory()
    assert error is None, error
    return loaded


def _task(inventory, pack_name, task_id):
    pack = next(p for p in inventory["packs"] if p["name"] == pack_name)
    return pack["tasks"][task_id]


def test_committed_inventory_is_valid_and_covers_both_packs(inventory):
    summary, error = admission.validate_inventory(inventory)
    assert error is None, error
    by_name = {row["name"]: row for row in summary["packs"]}
    assert set(by_name) == {"development", "performance"}
    assert by_name["development"]["task_count"] == 20
    assert by_name["performance"]["task_count"] == 3
    for entry in inventory["packs"]:
        pack = core.load_pack(core.REPO_ROOT / entry["path"])
        assert sorted(entry["tasks"]) == sorted(task["id"] for task in pack["tasks"])
        assert entry["pack_sha256"] == hashlib.sha256((core.REPO_ROOT / entry["path"]).read_bytes()).hexdigest()


def test_true_statuses_point_at_existing_repository_evidence(inventory):
    for pack in inventory["packs"]:
        for task in pack["tasks"].values():
            for field, entry in task["status"].items():
                if entry["value"]:
                    first = entry["evidence"].split(";")[0].split("::")[0].split()[0]
                    assert (core.REPO_ROOT / first).exists(), (field, entry["evidence"])
                elif entry["evidence"] is None:
                    assert entry.get("note"), field


def test_cpu_check_claims_match_what_ci_runs(inventory):
    # CI validates the development pack references on their actual cases; the
    # pytest suite checks only a downscaled derivation of the performance pack.
    for pack in inventory["packs"]:
        expected = pack["name"] == "development"
        assert all(task["status"]["cpu_checked"]["value"] is expected for task in pack["tasks"].values())


def test_duplicate_task_entries_are_rejected(tmp_path, inventory):
    text = json.dumps(inventory, indent=2)
    add_entry = json.dumps(_task(inventory, "performance", "add"))
    marker = '"tasks": {'
    last = text.rindex(marker) + len(marker)
    path = tmp_path / "admission.json"
    path.write_text(text[:last] + f'"add": {add_entry},' + text[last:])
    loaded, error = admission.load_inventory(path)
    assert loaded is None and "duplicate JSON keys" in error


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_task_entries_must_match_the_pack(inventory, change):
    tasks = inventory["packs"][1]["tasks"]
    if change == "missing":
        del tasks["matmul"]
    else:
        tasks["dropout"] = copy.deepcopy(tasks["add"])
    _, error = admission.validate_inventory(inventory)
    assert "must match the pack exactly" in error


def test_status_cannot_skip_an_earlier_false_status(inventory):
    status = _task(inventory, "performance", "add")["status"]
    status["gpu_reference_checked"] = {"value": True, "evidence": "reports/gpu.json"}
    _, error = admission.validate_inventory(inventory)
    assert "gpu_reference_checked: cannot be true while cpu_checked is false" in error


def test_true_status_requires_evidence(inventory):
    _task(inventory, "development", "add")["status"]["gpu_reference_checked"] = {
        "value": True, "evidence": None}
    _, error = admission.validate_inventory(inventory)
    assert "requires an evidence pointer" in error


@pytest.mark.parametrize("bad", [
    {"value": "yes", "evidence": None},
    {"value": False},
    {"value": False, "evidence": "", "note": "x"},
    {"value": False, "evidence": None, "extra": 1},
])
def test_malformed_status_entries_are_rejected(inventory, bad):
    _task(inventory, "development", "matmul")["status"]["timing_qualified"] = bad
    _, error = admission.validate_inventory(inventory)
    assert error and "development/matmul.timing_qualified" in error


def test_status_fields_must_be_complete_and_ordered(inventory):
    status = _task(inventory, "development", "add")["status"]
    reordered = dict(reversed(list(status.items())))
    _task(inventory, "development", "add")["status"] = reordered
    _, error = admission.validate_inventory(inventory)
    assert "in order" in error


def test_stale_pack_or_task_hashes_invalidate_the_inventory(inventory):
    stale_pack = copy.deepcopy(inventory)
    stale_pack["packs"][0]["pack_sha256"] = "0" * 64
    _, error = admission.validate_inventory(stale_pack)
    assert "pack_sha256 is stale" in error
    _task(inventory, "performance", "log_softmax")["task_definition_sha256"] = "0" * 64
    _, error = admission.validate_inventory(inventory)
    assert "performance/log_softmax: task_definition_sha256 is stale" in error


def test_cli_prints_table_and_fails_on_invalid_inventory(tmp_path, capsys, inventory):
    assert admission.main([]) == 0
    out = capsys.readouterr().out
    assert "performance (benchmark/taskpacks/performance.json)" in out and "blocksparse_matmul" in out
    assert admission.main(["--json"]) == 0
    assert json.loads(capsys.readouterr().out)["packs"][0]["counts"]["specified"] == 20
    inventory["status_fields"] = inventory["status_fields"][:-1]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(inventory))
    assert admission.main(["--inventory", str(path)]) == 1
    assert "status_fields" in capsys.readouterr().err
