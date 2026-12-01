"""KernelBench transfer adapter: conversion, pinning, overlap, and CPU checks.

Fixture problems in tests/ci/fixtures/kernelbench_level1 were written for these
tests in KernelBench's format; they are not KernelBench content. Tests on the
committed pack use the vendored, pinned upstream problem files and run only on
CPU at reduced sizes. Nothing here validates GPU execution, KernelBench-size
inputs, or timing.
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import json
import math
from pathlib import Path
import shutil

import pytest
import torch

from benchmark.taskpacks import core
from benchmark.transfer import kernelbench as kb
from benchmark.transfer.kernelbench_overlap_review import REVIEW
from scripts import build_kernelbench_pack

FIXTURES = Path(__file__).parent / "fixtures/kernelbench_level1"
OUT = core.REPO_ROOT / "benchmark/transfer/kernelbench"
REDUCED = OUT / "level1_reduced.json"
ACTUAL = OUT / "level1_actual.json"
MANIFEST = OUT / "manifest.json"
OVERLAP = OUT / "overlap.json"
FAKE_COMMIT = "0123456789abcdef0123456789abcdef01234567"
EXPECTED_SUBSET = [1, 2, 3, 19, 20, 21, 23, 24, 36, 37, 38, 41, 42, 43, 47, 48, 49, 89, 90, 91, 97]


@pytest.fixture(autouse=True)
def _bounded_cpu_threads():
    """In-process reference runs share the machine; keep torch to a few threads."""
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 4))
    yield
    torch.set_num_threads(previous)


def _fake_checkout(tmp_path, names=None, *, packed=False):
    root = tmp_path / "KernelBench"
    level1 = root / "KernelBench/level1"
    level1.mkdir(parents=True)
    for path in sorted(FIXTURES.glob("*.py")):
        if names is None or path.name in names:
            shutil.copy(path, level1 / path.name)
    (root / "LICENSE").write_text("Fixture license line\n")
    git = root / ".git"
    git.mkdir()
    (git / "HEAD").write_text("ref: refs/heads/main\n")
    if packed:
        (git / "packed-refs").write_text(f"# pack-refs\n{FAKE_COMMIT} refs/heads/main\n")
    else:
        (git / "refs/heads").mkdir(parents=True)
        (git / "refs/heads/main").write_text(FAKE_COMMIT + "\n")
    return root


def _fixture_bundle(tmp_path, **kwargs):
    bundle, error = kb.build_bundle(_fake_checkout(tmp_path, **kwargs), expected_commit=FAKE_COMMIT)
    assert error is None, error
    return bundle


def _rows(bundle):
    return {row["problem_file"]: row for row in bundle["rows"]}


def _load_reference_text(text, tmp_path, name):
    path = tmp_path / f"{name}.py"
    path.write_text(text)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- pins

def test_rule_is_pinned_in_every_output():
    rule, error = kb.load_rule()
    assert error is None
    for path in (REDUCED, ACTUAL, MANIFEST):
        assert json.loads(path.read_text())["selection_rule_sha256"] == rule["sha256"]
    assert rule["rule"]["selection"]["per_category_cap"] == 3
    assert rule["rule"]["reduced_size"]["budget_input_elements_per_case"] == 262_144


def test_manifest_pins_commit_license_and_protocol():
    manifest = json.loads(MANIFEST.read_text())
    assert manifest["source"]["commit"] == kb.PINNED_COMMIT
    assert manifest["source"]["repository"] == kb.KERNELBENCH_URL
    assert manifest["source"]["license"] == "MIT License"
    assert manifest["source"]["level1_problem_count"] == 100
    protocol = manifest["kernelbench_protocol"]
    assert protocol["tolerance"]["fp32"] == 1e-4 and protocol["tolerance"]["historical_v0_and_v0.1_fp32"] == 1e-2
    assert protocol["correctness"]["num_correct_trials"] == 5
    assert protocol["timing"]["num_perf_trials"] == 100 and protocol["timeout_seconds"]["value"] == 180
    # KernelBench's metric and ours never share a name.
    assert "fast_p" in protocol and "fast_p" not in manifest["tritongym_protocol"]["threshold_metric_name"]
    assert manifest["status_fields"]["gpu_reference_checked"] is False
    assert manifest["status_fields"]["timing_qualified"] is False


def test_every_level1_problem_is_accounted_for():
    manifest = json.loads(MANIFEST.read_text())
    rows = manifest["problems"]
    assert sorted(r["problem_id"] for r in rows) == list(range(1, 101))
    assert sorted(r["problem_id"] for r in rows if r["status"] == "selected") == EXPECTED_SUBSET
    for row in rows:
        assert row["status"] in {"selected", "eligible_not_selected_by_cap", "excluded"}
        assert (row["status"] == "excluded") == bool(row["reasons"])
    counts = manifest["counts"]
    assert counts["selected"] + counts["eligible_not_selected_by_cap"] + counts["excluded"] == 100
    taken = {}
    for row in rows:
        if row["status"] == "selected":
            taken[row["category"]] = taken.get(row["category"], 0) + 1
    assert max(taken.values()) <= 3


def test_reference_files_are_unmodified_upstream_bytes_plus_wrapper():
    manifest = {r["problem_file"]: r for r in json.loads(MANIFEST.read_text())["problems"]}
    pack = core.load_pack(REDUCED)
    files = sorted((OUT / "level1").glob("*.py"))
    assert len(files) == len(pack["tasks"]) == len(EXPECTED_SUBSET)
    for task in pack["tasks"]:
        meta = task["kernelbench"]
        text = (core.REPO_ROOT / task["reference"]["path"]).read_bytes().decode("utf-8")
        prefix = kb.upstream_prefix(text)
        assert prefix is not None
        assert kb.sha256_bytes(prefix) == meta["upstream_sha256"]
        assert manifest[Path(meta["problem_file"]).name]["sha256"] == meta["upstream_sha256"]
        tree = ast.parse(text)
        assert kb.REFERENCE_SYMBOL in {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}


def test_reduced_and_actual_packs_share_task_semantics():
    reduced, actual = core.load_pack(REDUCED), core.load_pack(ACTUAL)
    assert reduced["protocol_version"] == kb.REDUCED_PROTOCOL and actual["protocol_version"] == kb.ACTUAL_PROTOCOL
    assert [t["id"] for t in reduced["tasks"]] == [t["id"] for t in actual["tasks"]]
    for small, full in zip(reduced["tasks"], actual["tasks"]):
        for key in ("reference", "entry_point", "atol", "rtol", "observe_args", "family"):
            assert small[key] == full[key]
        assert small["atol"] == small["rtol"] == 1e-4
        assert len(small["cases"]) == len(full["cases"]) == 5
        assert [c["seed"] for c in small["cases"]] == [c["seed"] for c in full["cases"]]
        shapes = [a["shape"] for a in full["cases"][0]["args"]]
        assert shapes == full["kernelbench"]["actual_input_shapes"]
        for case in small["cases"]:
            assert sum(math.prod(a["shape"]) for a in case["args"]) <= 262_144
            assert all(a["dtype"] == "float32" for a in case["args"])


def test_actual_size_cases_are_refused_by_the_unchanged_default_limit():
    pack = core.load_pack(ACTUAL)
    for task in pack["tasks"]:
        assert task["kernelbench"]["actual_input_elements"] > kb.TRITONGYM_DEFAULT_MAX_INPUT_ELEMENTS
        with pytest.raises(core.PackError, match="exceeds limit"):
            core.materialize_case(task["cases"][0], "cpu")


# --------------------------------------------------------------------- conversion

def test_fixture_conversion_eligibility_and_reasons(tmp_path):
    bundle = _fixture_bundle(tmp_path)
    rows = _rows(bundle)
    assert rows["1_Fixture_matmul.py"]["status"] == "selected"
    assert rows["2_Fixture_scaled_ReLU.py"]["status"] == "selected"
    assert rows["3_Fixture_linear.py"]["reasons"] == ["E2_parameter_free:init_call:nn.Linear"]
    assert rows["4_Fixture_masked_softmax.py"]["reasons"][0].startswith("E3_inputs_expressible:input_1")
    assert rows["5_Fixture_uses_shape_constant.py"]["reasons"] == ["E6_shape_constants_private_to_inputs:batch_size"]
    assert all(row["status"] == "excluded" for name, row in rows.items() if name[0] in "345")


def test_fixture_reduced_shapes_follow_the_rule(tmp_path):
    rows = _rows(_fixture_bundle(tmp_path))
    matmul = rows["1_Fixture_matmul.py"]
    assert matmul["actual_input_shapes"] == [[2048, 999], [999, 64]]
    (m, k), (k2, n) = matmul["reduced_input_shapes"]
    assert k == k2 and k % 2 == 1 and n == 64 and m <= 2048
    assert matmul["reduced_input_elements"] <= 262_144
    relu = rows["2_Fixture_scaled_ReLU.py"]
    # dim is an init input, so it never scales; tuple symbols scale elementwise; odd stays odd.
    assert "dim" not in relu["scaled_symbols"]
    assert relu["scaled_symbols"]["input_shape"]["actual"] == [3001]
    assert relu["scaled_symbols"]["input_shape"]["reduced"][0] % 2 == 1
    assert relu["reduced_input_elements"] <= 262_144


def test_fixture_task_and_reference_wrapper(tmp_path, monkeypatch):
    bundle = _fixture_bundle(tmp_path)
    reduced = json.loads(bundle["files"]["benchmark/transfer/kernelbench/level1_reduced.json"])
    task = next(t for t in reduced["tasks"] if t["kernelbench"]["problem_id"] == 2)
    assert task["entry_point"] == kb.ENTRY_POINT
    assert task["kernelbench"]["init_inputs"] == [1]
    for case in task["cases"]:
        core.validate_case(case)
        assert case["kwargs"] == {"scale": 0.5}
        assert case["args"][0]["distribution"] == "normal"
    assert len({c["seed"] for c in task["cases"]}) == 5
    text = bundle["files"][task["reference"]["path"]]
    assert kb.sha256_bytes(kb.upstream_prefix(text)) == task["kernelbench"]["upstream_sha256"]
    module = _load_reference_text(text, tmp_path, "fixture_relu_ref")
    args, kwargs = core.materialize_case(task["cases"][0], "cpu")
    expected = torch.relu(args[0]).sum(dim=1) * 0.5
    torch.testing.assert_close(module.kernelbench_reference(*args, **kwargs), expected)
    # The fixture pack is valid for load_pack when its files sit in a repository root.
    for rel, content in bundle["files"].items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(content)
    monkeypatch.setattr(core, "REPO_ROOT", tmp_path)
    loaded = core.load_pack(tmp_path / "benchmark/transfer/kernelbench/level1_reduced.json")
    report = core.validate_pack(loaded, device="cpu")
    assert report["all_healthy"], report


def test_selection_is_deterministic_and_cap_records_unselected(tmp_path):
    rule = copy.deepcopy(kb.load_rule()[0]["rule"])
    rule["selection"]["per_category_cap"] = 0
    problems, error = kb.scan_problems(FIXTURES)
    assert error is None
    rows = kb.select([kb.assess(p, rule) for p in problems], rule)
    assert {r["status"] for r in rows} == {"eligible_not_selected_by_cap", "excluded"}
    first = _rows(_fixture_bundle(tmp_path))
    second = _rows(_fixture_bundle(tmp_path / "again"))
    assert first == second


def test_pinning_rejects_wrong_commit_and_reads_packed_refs(tmp_path):
    root = _fake_checkout(tmp_path)
    bundle, error = kb.build_bundle(root)  # default expects the real pinned commit
    assert bundle is None and "pinned" in error
    packed_root = _fake_checkout(tmp_path / "packed", packed=True)
    assert kb.read_git_head(packed_root) == (FAKE_COMMIT, None)
    (root / ".git/refs/heads/main").write_text("not-a-sha\n")
    assert kb.read_git_head(root)[0] is None


_E6_TEMPLATE = (b"import torch\nimport torch.nn as nn\n"
                b"class Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n"
                b"    def forward(self, x):\n        return %s\n"
                b"batch_size = 4096\ndim = 4096\n%s"
                b"def get_inputs():\n    return [torch.rand(batch_size, dim)]\n"
                b"def get_init_inputs():\n    return []\n")


@pytest.mark.parametrize("forward,extra,eligible", [
    (b"x.sum(dim=1) / total", b"total = batch_size * dim\n", False),      # derived constant
    (b"x.sum(dim=1) / helper()", b"def helper():\n    return batch_size\n", False),  # helper function
    (b"x.sum(dim=1) / outer()", b"def inner():\n    return dim\ndef outer():\n    return inner()\n", False),
    (b"x.sum(dim=1) / scale()", b"scale = lambda: batch_size\n", False),  # lambda constant
    (b"x.sum(dim=1) / Helper().n", b"class Helper:\n    n = batch_size\n", False),
    (b"x.sum(dim=1) / helper()", b"def helper(n=batch_size):\n    return n\n", False),  # default read at module scope
    (b"x.sum(dim=1) / helper(3)", b"def helper(batch_size):\n    return batch_size\n", True),  # parameter shadows
    (b"x.sum(dim=1) / eps", b"eps = 4.0\n", True),                        # unrelated constant
])
def test_e6_follows_derived_constants_and_module_helpers(forward, extra, eligible):
    rule = kb.load_rule()[0]["rule"]
    problem, error = kb.parse_problem("9_Fixture_e6.py", _E6_TEMPLATE % (forward, extra))
    assert error is None
    row = kb.assess(problem, rule)
    assert row["eligible"] is eligible, row
    if not eligible:
        assert row["reasons"][0].startswith("E6_shape_constants_private_to_inputs:")


def test_pinned_file_table_matches_committed_outputs():
    files, error = kb.load_pinned_files()
    assert error is None
    level1 = {rel: v for rel, v in files.items() if rel.startswith("KernelBench/level1/")}
    assert len(level1) == 100 and "LICENSE" in files
    manifest = json.loads(MANIFEST.read_text())
    for row in manifest["problems"]:
        assert level1[f"KernelBench/level1/{row['problem_file']}"]["sha256"] == row["sha256"]
    assert files["LICENSE"]["sha256"] == manifest["source"]["license_sha256"]
    for task in core.load_pack(REDUCED)["tasks"]:
        prefix = kb.upstream_prefix((core.REPO_ROOT / task["reference"]["path"]).read_text())
        assert kb.git_blob_sha1(prefix) == files[task["kernelbench"]["problem_file"]]["git_blob_sha1"]
    assert kb.load_pinned_files(commit=FAKE_COMMIT)[0] is None


def test_pinned_build_rejects_locally_modified_added_or_missing_files(tmp_path):
    root = _fake_checkout(tmp_path)
    table = {f"KernelBench/level1/{p.name}": {"git_blob_sha1": kb.git_blob_sha1(p.read_bytes()),
                                              "sha256": kb.sha256_bytes(p.read_bytes())}
             for p in (root / "KernelBench/level1").glob("*.py")}
    lic = (root / "LICENSE").read_bytes()
    table["LICENSE"] = {"git_blob_sha1": kb.git_blob_sha1(lic), "sha256": kb.sha256_bytes(lic)}
    bundle, error = kb.build_bundle(root, expected_commit=FAKE_COMMIT, pinned_files=table)
    assert error is None and bundle
    target = root / "KernelBench/level1/2_Fixture_scaled_ReLU.py"
    original = target.read_bytes()
    target.write_bytes(original.replace(b"torch.relu(x)", b"torch.relu(x) * 2"))
    assert target.read_bytes() != original
    bundle, error = kb.build_bundle(root, expected_commit=FAKE_COMMIT, pinned_files=table)
    assert bundle is None and "2_Fixture_scaled_ReLU.py" in error
    target.write_bytes(original)
    (root / "KernelBench/level1/9_Extra.py").write_bytes(original)
    assert "extra" in kb.build_bundle(root, expected_commit=FAKE_COMMIT, pinned_files=table)[1]
    (root / "KernelBench/level1/9_Extra.py").unlink()
    (root / "LICENSE").write_text("edited\n")
    assert "LICENSE" in kb.build_bundle(root, expected_commit=FAKE_COMMIT, pinned_files=table)[1]
    # At the real pinned commit the committed table is applied by default.
    (root / ".git/refs/heads/main").write_text(kb.PINNED_COMMIT + "\n")
    bundle, error = kb.build_bundle(root)
    assert bundle is None and "level-1 file set differs" in error


def test_parsing_never_executes_problem_code():
    source = b"raise SystemExit('executed')\nimport torch\nimport torch.nn as nn\n" \
             b"class Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n" \
             b"    def forward(self, x):\n        return x\nn = 4\n" \
             b"def get_inputs():\n    return [torch.rand(n)]\ndef get_init_inputs():\n    return []\n"
    problem, error = kb.parse_problem("7_Fixture_exec.py", source)
    assert error is None and problem.issues == []
    assert kb.input_shapes(problem) == ([[4]], None)
    assert kb.parse_problem("bad name.py", source)[0] is None


# ------------------------------------------------------- CPU checks, real subset

def test_reduced_pack_cpu_reference_health():
    report = core.validate_pack(core.load_pack(REDUCED), device="cpu")
    assert report["all_healthy"], [t for t in report["tasks"] if not t["healthy"]]
    assert report["task_count"] == 21 and report["case_count"] == 105


@pytest.mark.parametrize("task_id,good,bad", [
    ("kb_l1_19_relu", "torch.relu(x)", "-x"),
    ("kb_l1_24_logsoftmax", "torch.log_softmax(x, dim=1)", "torch.log_softmax(x, dim=0)"),
    ("kb_l1_49_max_reduction_over_a_dimension", "x.amax(dim=1)", "x.amax(dim=1).double()"),
])
def test_check_candidate_on_real_tasks(task_id, good, bad):
    pack = core.load_pack(REDUCED)
    task = core.load_task(pack, task_id)
    template = "import torch\n\ndef kernelbench_forward(x):\n    return {}\n"
    ok = core.check_candidate(task, template.format(good), protocol_version=pack["protocol_version"], timeout=120)
    assert ok["all_correct"], ok
    wrong = core.check_candidate(task, template.format(bad), protocol_version=pack["protocol_version"], timeout=120)
    assert not wrong["all_correct"] and wrong["status"] == "wrong"


def test_identity_shortcut_probe_documents_weak_upstream_inputs():
    """KernelBench feeds torch.rand (nonnegative) inputs, so identity solves ReLU/LeakyReLU.

    The adapter keeps KernelBench's input distribution; this records the
    weakness (docs/tritongym2-kernelbench-transfer.md) and fails if it changes.
    """
    pack = core.load_pack(REDUCED)
    passing = set()
    for task in pack["tasks"]:
        reference = core.load_reference(task)
        if all(not core.compare_tree(args[0].clone(), reference(*args, **kwargs), atol=task["atol"], rtol=task["rtol"])
               for args, kwargs in (core.materialize_case(case) for case in task["cases"])):
            passing.add(task["id"])
    assert passing == {"kb_l1_19_relu", "kb_l1_20_leakyrelu"}


def test_cumprod_prefix_shortcut_probe_documents_weak_task():
    """torch.rand inputs make cumprod underflow: a 32-column prefix plus zeros passes.

    Recorded in docs/tritongym2-kernelbench-transfer.md as weak correctness
    evidence whose timing cannot be trusted; fails if the weakness changes.
    """
    pack = core.load_pack(REDUCED)
    task = core.load_task(pack, "kb_l1_90_cumprod")
    template = ("import torch\n\ndef kernelbench_forward(x):\n    out = torch.zeros_like(x)\n"
                "    out[:, :{k}] = torch.cumprod(x[:, :{k}], dim=1)\n    return out\n")
    shortcut = core.check_candidate(task, template.format(k=32), protocol_version=pack["protocol_version"], timeout=120)
    assert shortcut["all_correct"] and shortcut["status"] == "correct", shortcut
    too_short = core.check_candidate(task, template.format(k=8), protocol_version=pack["protocol_version"], timeout=120)
    assert not too_short["all_correct"]
    assert task["cases"][0]["args"][0]["shape"][1] == 512


def test_kernelbench_modelnew_candidate_runs_through_core():
    pack = core.load_pack(REDUCED)
    task = core.load_task(pack, "kb_l1_41_max_pooling_1d")
    candidate = (
        "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\n"
        "class ModelNew(nn.Module):\n"
        "    def __init__(self, kernel_size, stride=None, padding=0, dilation=1, return_indices=False):\n"
        "        super().__init__()\n"
        "        self.args = (kernel_size, stride, padding, dilation)\n"
        "    def forward(self, x):\n"
        "        k, s, p, d = self.args\n"
        "        return F.max_pool1d(x, k, stride=s, padding=p, dilation=d)\n")
    source, error = kb.modelnew_candidate_source(candidate, task["kernelbench"]["init_inputs"])
    assert error is None
    result = core.check_candidate(task, source, protocol_version=pack["protocol_version"], timeout=120)
    assert result["all_correct"], result
    assert kb.modelnew_candidate_source("def f(): pass\n", [])[0] is None
    assert kb.modelnew_candidate_source("class ModelNew(:\n", [])[0] is None


# -------------------------------------------------------------------- overlap

def test_committed_overlap_table_is_complete_and_reproducible():
    catalog, error = kb.tritongym_catalog()
    assert error is None
    rows = json.loads(MANIFEST.read_text())["problems"]
    table, error = kb.overlap_table(rows, REVIEW, catalog)
    assert error is None
    assert table == json.loads(OVERLAP.read_text())
    assert "needs_review" not in table["summary"]
    assert {p["problem_file"] for p in table["problems"]} == {
        r["problem_file"] for r in rows if r["status"] == "selected"}
    by_file = {p["problem_file"]: p for p in table["problems"]}
    # Known overlaps with the development/performance packs are flagged, not hidden.
    log_softmax = {m["tritongym"]: m["relation"] for m in by_file["24_LogSoftmax.py"]["matches"]}
    assert log_softmax["development:log_softmax"] == "same_contract"
    assert log_softmax["performance:log_softmax"] == "same_contract"
    matmul = {m["tritongym"]: m["relation"] for m in by_file["1_Square_matrix_multiplication_.py"]["matches"]}
    assert matmul["development:matmul"] == "same_contract"
    assert by_file["41_Max_Pooling_1D.py"]["classification"] == "disjoint"
    for problem in table["problems"]:
        if problem["classification"] == "overlapping":
            assert problem["strongest_relation"] in {"same_contract", "close_variant"}


def test_overlap_flags_unreviewed_scan_hits_and_unknown_ids():
    catalog = [{"id": "legacy_x:relu", "kind": "legacy_operator", "family": None, "text": "relu"},
               {"id": "legacy_x:pool", "kind": "legacy_operator", "family": None, "text": "maxpool"}]
    rows = [{"problem_file": "9_A.py", "status": "selected", "task_id": "kb_l1_9_a"}]
    review = {"9_A.py": {"contract": "c", "scan_patterns": ["relu"], "matches": {}}}
    table, error = kb.overlap_table(rows, review, catalog)
    assert error is None and table["problems"][0]["classification"] == "needs_review"
    review["9_A.py"]["matches"] = {"legacy_x:relu": {"relation": "reviewed_distinct", "note": ""}}
    table, _ = kb.overlap_table(rows, review, catalog)
    assert table["problems"][0]["classification"] == "disjoint"
    review["9_A.py"]["matches"]["legacy_x:missing"] = {"relation": "same_contract"}
    assert kb.overlap_table(rows, review, catalog)[0] is None
    assert kb.overlap_table(rows, {}, catalog)[0] is None


# --------------------------------------------------------------------- metrics

def test_fast_p_matches_kernelbench_definition():
    rows = [{"correct": True, "reference_ms": 2.0, "candidate_ms": 1.0},   # 2.0x
            {"correct": True, "reference_ms": 1.0, "candidate_ms": 1.0},   # 1.0x: not > 1
            {"correct": False},                                            # counts in n
            {"correct": True, "reference_ms": 3.0, "candidate_ms": 1.0}]   # 3.0x
    assert kb.fast_p(rows, 0) == (0.75, None)
    assert kb.fast_p(rows, 1) == (0.5, None)
    assert kb.fast_p(rows, 2) == (0.25, None)
    assert kb.fast_p([], 1)[0] is None
    assert kb.fast_p([{"correct": True, "reference_ms": 1.0}], 1)[0] is None


def test_kernelbench_allclose_is_kept_separate_from_tritongym_compare():
    reference = torch.tensor([0.0])
    candidate = torch.tensor([1.00005e-4])
    # torch.allclose scales rtol by |candidate|; TritonGym scales by |reference|.
    assert kb.kernelbench_allclose(reference, candidate, 1e-4) == (True, None)
    assert core.compare_tree(candidate, reference, atol=1e-4, rtol=1e-4)
    assert kb.kernelbench_allclose(reference, torch.ones(2), 1e-4) == (False, None)
    assert kb.kernelbench_allclose(reference, 1.0, 1e-4)[0] is None


# --------------------------------------------------------- external checkout

@pytest.mark.skipif(not (build_kernelbench_pack.DEFAULT_SOURCE / ".git").is_dir(),
                    reason="pinned KernelBench checkout not present on this machine")
def test_committed_files_match_a_rebuild_from_the_pinned_checkout():
    bundle, error = build_kernelbench_pack.build(build_kernelbench_pack.DEFAULT_SOURCE)
    assert error is None, error
    assert build_kernelbench_pack.check(bundle) == []


def test_transfer_pack_is_refused_for_development_and_selection_planning(tmp_path):
    """The existing planner labels every task 'development'; the guard refuses that plan."""
    from benchmark.transfer import guard
    from scripts.plan_harness_experiments import build_plan
    ids = [task["id"] for task in core.load_pack(REDUCED)["tasks"]]
    for pack_path in (REDUCED, ACTUAL):
        assert guard.is_external_transfer(pack_path) == (True, None)
    tuning = build_plan(REDUCED, model="frozen-model-placeholder", operators=ids, repeats=1)
    assert {job["split"] for job in tuning["jobs"]} == {"development"}
    ok, error = guard.check_plan_not_tuning_on_transfer(tuning, REDUCED)
    assert ok is None and "external transfer pack" in error
    selection = build_plan(REDUCED, model="m", operators=ids[:1], repeats=1,
                           validation_families=["kernelbench_pooling"])
    assert guard.check_plan_not_tuning_on_transfer(selection, REDUCED)[0] is None
    # A development pack is unaffected.
    dev_pack = core.REPO_ROOT / "benchmark/taskpacks/development.json"
    dev_plan = build_plan(dev_pack, model="m", operators=["add"], repeats=1)
    assert guard.check_plan_not_tuning_on_transfer(dev_plan, dev_pack) == (True, None)
    assert guard.check_plan_not_tuning_on_transfer(tuning, tmp_path / "missing.json")[0] is None


def test_transfer_plan_requires_frozen_policy_and_full_task_set(tmp_path):
    from benchmark.experiments import runner
    from benchmark.transfer import guard
    ids = [task["id"] for task in core.load_pack(REDUCED)["tasks"]]
    policy = tmp_path / "policy.json"
    assert guard.build_transfer_plan(REDUCED, policy_path=policy, model="m")[0] is None  # no policy file
    policy.write_text("{}")
    assert guard.build_transfer_plan(REDUCED, policy_path=policy, model="m")[0] is None  # empty policy
    policy.write_text(json.dumps({"method": "dynamic", "name": "frozen-v1"}))
    assert guard.build_transfer_plan(REDUCED, policy_path=policy, model="m", operators=ids[:3])[0] is None
    dev_pack = core.REPO_ROOT / "benchmark/taskpacks/development.json"
    assert guard.build_transfer_plan(dev_pack, policy_path=policy, model="m")[0] is None
    plan, error = guard.build_transfer_plan(REDUCED, policy_path=policy, model="m")
    assert error is None
    assert len(plan["jobs"]) == 3 * len(ids)
    assert {job["split"] for job in plan["jobs"]} == {guard.TRANSFER_SPLIT}
    assert plan["partitions"]["tuning_allowed"] is False
    assert "development" not in plan["partitions"] and "selection_validation" not in plan["partitions"]
    assert plan["frozen_policy"]["sha256"] == kb.sha256_bytes(policy.read_bytes())
    assert {job["frozen_policy_sha256"] for job in plan["jobs"]} == {plan["frozen_policy"]["sha256"]}
    assert guard.check_plan_not_tuning_on_transfer(plan, REDUCED) == (True, None)
    # The optimizer's runner accepts only development/selection plans, so it cannot consume this one.
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="development/selection"):
        runner.load_plan(path, REDUCED)
    # A different frozen policy gives a different plan identity.
    policy.write_text(json.dumps({"method": "dynamic", "name": "frozen-v2"}))
    other, _ = guard.build_transfer_plan(REDUCED, policy_path=policy, model="m")
    assert other["plan_id"] != plan["plan_id"]


def test_vendored_license_matches_pinned_upstream_license():
    """The MIT notice must travel with the vendored KernelBench reference files."""
    import hashlib
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "benchmark/transfer/kernelbench"
    manifest = json.loads((root / "manifest.json").read_text())
    license_bytes = (root / "LICENSE-KernelBench").read_bytes()
    assert hashlib.sha256(license_bytes).hexdigest() == manifest["source"]["license_sha256"]
    assert license_bytes.startswith(b"MIT License")
