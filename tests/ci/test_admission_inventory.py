"""Admission inventory: one entry per pack task, monotone evidence-backed statuses."""
import copy
import hashlib
import json
import re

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


def test_unproven_statuses_explain_why(inventory):
    # Pointer resolution for true statuses is enforced by validate_inventory
    # itself, so the CLI step in CI and this suite apply the same rule.
    for pack in inventory["packs"]:
        for task in pack["tasks"].values():
            for field, entry in task["status"].items():
                if not entry["value"] and entry["evidence"] is None:
                    assert entry.get("note"), field


CI_WORKFLOW = core.REPO_ROOT / ".github/workflows/ci.yml"


def _ci_step_body(name):
    lines = CI_WORKFLOW.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == f"- name: {name}")
    end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("- name:")
                or lines[i].lstrip().startswith("- uses:")), len(lines))
    return "\n".join(lines[start:end])


def test_cpu_checked_only_where_a_ci_step_validates_the_actual_cases(inventory):
    # Invariant, not a snapshot: cpu_checked may be true only when its evidence
    # cites a ci.yml step that validates that pack on CPU without downscaling.
    for pack in inventory["packs"]:
        for task_id, task in pack["tasks"].items():
            entry = task["status"]["cpu_checked"]
            if not entry["value"]:
                assert entry.get("note"), (pack["name"], task_id)
                continue
            steps = re.findall(r"\.github/workflows/ci\.yml step '([^']+)'", entry["evidence"])
            assert steps, (pack["name"], task_id, entry["evidence"])
            body = "\n".join(_ci_step_body(step) for step in steps)
            assert "benchmark.taskpacks.cli validate" in body and pack["path"] in body, (pack["name"], steps)
            assert "--device cpu" in body


def test_both_packs_have_a_full_size_ci_cpu_step():
    for name, path in [("Check and validate expanded development cases", "development.json"),
                       ("Check and validate public performance cases", "performance.json")]:
        body = _ci_step_body(name)
        assert f"benchmark/taskpacks/{path}" in body and "--device cpu" in body


def test_documented_performance_promotion_is_accepted(inventory):
    # The documented next update must pass both the validator and the invariant.
    step = ".github/workflows/ci.yml step 'Check and validate public performance cases'"
    for task in next(p for p in inventory["packs"] if p["name"] == "performance")["tasks"].values():
        task["status"]["cpu_checked"] = {
            "value": True,
            "evidence": f"{step}; https://github.com/yil384/TritonGym/actions/runs/1 (commit 0123abc)"}
    _, error = admission.validate_inventory(inventory)
    assert error is None, error
    test_cpu_checked_only_where_a_ci_step_validates_the_actual_cases(inventory)


@pytest.mark.parametrize("evidence, message", [
    ("reports/handoff/performance-gpu-reference.json (commit c83d514)", "gitignored output directory"),
    ("benchmark/taskpacks/evidence/missing.json", "neither an https:// URL nor an existing"),
    ("/etc/passwd", "neither an https:// URL nor an existing"),
    ("../outside.json", "neither an https:// URL nor an existing"),
    (".github/workflows/ci.yml step 'No such step'", "does not define"),
    ("benchmark/taskpacks/development.json;", "empty pointer"),
])
def test_validator_rejects_pointers_absent_on_a_clean_checkout(inventory, evidence, message):
    _task(inventory, "development", "add")["status"]["gpu_reference_checked"] = {
        "value": True, "evidence": evidence}
    _, error = admission.validate_inventory(inventory)
    assert error and "development/add.gpu_reference_checked" in error and message in error


def test_reports_dir_is_really_gitignored():
    # UNTRACKED_OUTPUT_DIRS must track .gitignore; reports there never reach CI.
    ignored = {line.strip().lstrip("/") for line in (core.REPO_ROOT / ".gitignore").read_text().splitlines()}
    assert set(admission.UNTRACKED_OUTPUT_DIRS) <= ignored


def test_committed_or_url_evidence_is_accepted(inventory):
    _task(inventory, "development", "add")["status"]["gpu_reference_checked"] = {
        "value": True,
        "evidence": "benchmark/taskpacks/admission.json; https://github.com/yil384/TritonGym/actions/runs/1"}
    _, error = admission.validate_inventory(inventory)
    assert error is None, error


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
    for name in ("cpu_checked", "gpu_oracle_checked", "timing_qualified", "final_evaluation_ready"):
        status[name] = {"value": False, "evidence": None, "note": "test precondition"}
    status["gpu_reference_checked"] = {"value": True, "evidence": "benchmark/taskpacks/performance.json"}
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
