"""Public performance pack: identity, source contracts, sizes, and CPU semantics.

CPU tests here check the pack definition, its relationship to development.json,
input-size accounting, deterministic inputs, a documented downscaled semantic
check, and the example oracles' host contracts on the full-size cases. They do
not validate GPU execution, kernel values, or timing. The real CUDA gate at the
end skips only without CUDA and must pass on the lab GPU before admission.
"""
import copy
import hashlib
import importlib.util
import inspect
import json
import sys
from types import ModuleType

import pytest
import torch

from benchmark.experiments import profiling, runner
from benchmark.taskpacks import core, gpu_validate, performance, scoring
from scripts import build_development_pack, build_performance_pack, profile_performance_oracles
from scripts.plan_harness_experiments import build_plan


PACK_PATH = core.REPO_ROOT / "benchmark/taskpacks/performance.json"
DEV_PATH = core.REPO_ROOT / "benchmark/taskpacks/development.json"
ORACLES = core.REPO_ROOT / "examples/experiments/oracles"
TASK_IDS = ("add", "log_softmax", "matmul")
LIMIT = 8_388_608


@pytest.fixture(scope="module")
def pack():
    return core.load_pack(PACK_PATH)


@pytest.fixture(scope="module")
def dev_pack():
    return core.load_pack(DEV_PATH)


def _cases(pack):
    return [(task, case) for task in pack["tasks"] for case in task["cases"]]


def test_committed_pack_matches_builder_and_check_mode(capsys):
    assert json.loads(PACK_PATH.read_text()) == build_performance_pack.build()
    assert PACK_PATH.read_text() == build_performance_pack.render(build_performance_pack.build())
    assert build_performance_pack.main(["--check"]) == 0
    assert "27 public cases" in capsys.readouterr().out


def test_check_mode_reports_a_stale_file(tmp_path, capsys):
    stale = tmp_path / "performance.json"
    stale.write_text(PACK_PATH.read_text().replace("square_1024_fp16", "square_1024_half"))
    assert build_performance_pack.main(["--check", "--output", str(stale)]) == 1
    assert "stale" in capsys.readouterr().out


@pytest.mark.parametrize("protected", ["development.json", "pilot.json"])
def test_builder_refuses_to_overwrite_a_source_pack(protected, capsys):
    before = (core.REPO_ROOT / "benchmark/taskpacks" / protected).read_bytes()
    with pytest.raises(SystemExit):
        build_performance_pack.main(["--output", str(core.REPO_ROOT / "benchmark/taskpacks" / protected)])
    assert (core.REPO_ROOT / "benchmark/taskpacks" / protected).read_bytes() == before


def test_development_pack_is_unchanged_and_is_the_recorded_parent(pack):
    assert json.loads(DEV_PATH.read_text()) == build_development_pack.build()
    assert pack["parent_pack"] == {
        "path": "benchmark/taskpacks/development.json",
        "protocol_version": "tritongym-2-development-v2",
        "sha256": hashlib.sha256(DEV_PATH.read_bytes()).hexdigest(),
    }
    assert pack["protocol_version"] != pack["parent_pack"]["protocol_version"]
    assert pack["status_inventory"] == "benchmark/taskpacks/admission.json"


def test_tasks_reuse_development_semantics_and_tolerances_exactly(pack, dev_pack):
    assert [task["id"] for task in pack["tasks"]] == list(TASK_IDS)
    sources = {task["id"]: task for task in dev_pack["tasks"]}
    for task in pack["tasks"]:
        source = sources[task["id"]]
        for field in ("reference", "entry_point", "atol", "rtol", "observe_args", "family", "description"):
            assert task[field] == source[field], (task["id"], field)
        assert pack["source_contracts"][task["id"]] == core.task_fingerprints(source)
        assert {"accumulation", "tolerance_rationale"} <= set(task["precision_notes"])
        assert set(task["case_rationale"]) == {case["id"] for case in task["cases"]}
    result, error = performance.check_source_contracts(pack)
    assert error is None and set(result["tasks"]) == set(TASK_IDS)


def test_source_contract_drift_is_detected(pack, tmp_path):
    changed = json.loads(DEV_PATH.read_text())
    next(t for t in changed["tasks"] if t["id"] == "add")["rtol"] = 0.5
    parent = tmp_path / "development.json"
    parent.write_text(json.dumps(changed))
    _, error = performance.check_source_contracts(pack, parent)
    assert "sha256 changed" in error

    loosened = copy.deepcopy(pack)
    loosened["tasks"][2]["atol"] = 1.0
    _, error = performance.check_source_contracts(loosened)
    assert "inherited field 'atol'" in error

    wrong_hash = copy.deepcopy(pack)
    wrong_hash["source_contracts"]["log_softmax"]["task_definition_sha256"] = "0" * 64
    _, error = performance.check_source_contracts(wrong_hash)
    assert "log_softmax" in error and "hash mismatch" in error


def test_every_case_fits_the_scorer_default_without_a_new_limit(pack):
    assert pack["limits"]["max_input_elements"] == LIMIT
    assert inspect.signature(core.check_candidate).parameters["max_input_elements"].default == LIMIT
    assert inspect.signature(scoring.profile_candidate).parameters["max_input_elements"].default == LIMIT
    profile = json.loads((core.REPO_ROOT / "examples/experiments/public-profile.json").read_text())
    assert profile["max_input_elements"] == LIMIT
    accounting, error = performance.size_accounting(pack)
    assert error is None and accounting["largest_case_input_elements"] <= LIMIT
    assert len(accounting["cases"]) == 27
    # The accounting is the same quantity core enforces before allocating inputs.
    largest = max((case for _, case in _cases(pack)), key=performance.case_input_elements)
    with pytest.raises(core.PackError, match="exceeds limit"):
        core.materialize_case(largest, max_input_elements=performance.case_input_elements(largest) - 1)
    _, error = performance.size_accounting(pack, limit=LIMIT // 2)
    assert "input elements" in error


def test_cases_cover_representative_awkward_layout_and_precision_axes(pack):
    tasks = {task["id"]: task for task in pack["tasks"]}
    for task in pack["tasks"]:
        specs = [spec for case in task["cases"] for spec in case["args"]]
        assert {spec["dtype"] for spec in specs} == {"float32", "float16", "bfloat16"}, task["id"]
        assert any(spec.get("layout") == "transposed" for spec in specs), task["id"]
        assert any(dim % 2 for spec in specs for dim in spec["shape"]), task["id"]
        assert any(performance.case_input_elements(case) >= 4_000_000 for case in task["cases"])
        for case in task["cases"]:
            assert len({spec["dtype"] for spec in case["args"]}) == 1  # no mixed-dtype operands
    for case in tasks["log_softmax"]["cases"]:
        shape, dim = case["args"][0]["shape"], case["kwargs"].get("dim", -1)
        assert shape[dim] <= 16384  # example-oracle width limit
    matmul_shapes = []
    for case in tasks["matmul"]["cases"]:
        a, b = (spec["shape"] for spec in case["args"])
        a = a[::-1] if case["kwargs"].get("transpose_a") else a
        b = b[::-1] if case["kwargs"].get("transpose_b") else b
        assert a[1] == b[0], case["id"]
        matmul_shapes.append((a[0], a[1], b[1]))
    assert {(n, n, n) for n in (1024, 2048)} <= set(matmul_shapes)
    assert any(m < 64 for m, _, _ in matmul_shapes)  # decode-like skinny product
    assert any(k % 32 for _, k, _ in matmul_shapes)  # partial reduction tile


def test_same_seed_gives_same_inputs_on_a_cheap_full_size_case(pack):
    case = pack["tasks"][0]["cases"][0]
    first, error = performance.input_sha256(case)
    assert error is None
    assert performance.input_sha256(copy.deepcopy(case))[0] == first
    reseeded = dict(copy.deepcopy(case), seed=case["seed"] + 1)
    assert performance.input_sha256(reseeded)[0] != first


def test_downscale_policy_preserves_case_definition(pack):
    for task, case in _cases(pack):
        result, error = performance.downscale_case(case)
        assert error is None, error
        small = result["case"]
        assert small["id"] == f"{case['id']}__cpu_downscaled"
        assert performance.case_input_elements(small) <= performance.DEFAULT_DOWNSCALE_BUDGET
        assert small["seed"] == case["seed"] and small["kwargs"] == case["kwargs"]
        mapping = {}
        for full, scaled in zip(case["args"], small["args"]):
            assert {k: v for k, v in full.items() if k != "shape"} == \
                   {k: v for k, v in scaled.items() if k != "shape"}
            for d, s in zip(full["shape"], scaled["shape"]):
                assert s % 2 or not d % 2  # odd extents stay odd
                assert mapping.setdefault(d, s) == s  # equal dimensions stay equal
    assert performance.input_sha256(performance.downscale_case(case)[0]["case"])[0] == \
        performance.input_sha256(performance.downscale_case(case)[0]["case"])[0]


def test_downscaled_cpu_references_are_healthy_and_match_float64_semantics(pack):
    small, error = performance.downscale_pack(pack)
    assert error is None
    assert small["protocol_version"].endswith("+cpu-downscaled")
    health = core.validate_pack(small)
    assert health["all_healthy"], health
    report, error = performance.semantic_check(small)
    assert error is None and report["all_agree"], report


def test_semantic_check_detects_a_reference_that_drifts(pack, monkeypatch):
    small, _ = performance.downscale_pack(pack)
    small["tasks"] = [small["tasks"][0]]
    original = core.load_reference
    monkeypatch.setattr(core, "load_reference",
                        lambda task: (lambda a, b: original(task)(a, b) + 1))
    report, error = performance.semantic_check(small)
    assert error is None and not report["all_agree"]
    assert all(row["status"] == "wrong" for row in report["tasks"][0]["cases"])


def test_unregistered_reference_semantics_is_an_error(pack):
    unknown = copy.deepcopy(pack)
    unknown["tasks"][0]["reference"]["symbol"] = "torch_dropout"
    _, error = performance.semantic_check(unknown)
    assert "no independent float64 semantics" in error


class _RecordedKernel:
    def __init__(self, fn):
        self.calls = []

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.calls.append(grid)


@pytest.fixture
def host_only_triton(monkeypatch):
    """Registration-only Triton stub: kernel bodies never run."""
    triton = ModuleType("triton")
    triton.__path__ = []
    language = ModuleType("triton.language")
    language.constexpr = object()
    triton.language = language
    triton.jit = _RecordedKernel
    triton.cdiv = lambda a, b: (a + b - 1) // b
    triton.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", language)


class _CudaMeta:
    """Shape/stride/dtype metadata labeled CUDA; no storage is allocated."""

    is_cuda = True
    device = torch.device("cuda")

    def __init__(self, tensor):
        self._tensor = tensor
        self.shape, self.ndim, self.dtype = tensor.shape, tensor.ndim, tensor.dtype

    def numel(self):
        return self._tensor.numel()

    def stride(self, dim=None):
        return self._tensor.stride() if dim is None else self._tensor.stride(dim)


def _meta_input(spec):
    shape = list(spec["shape"])
    if spec.get("layout") == "transposed":
        storage = shape[:-2] + [shape[-1], shape[-2]]
        return torch.empty(storage, dtype=core.DTYPES[spec["dtype"]], device="meta").transpose(-2, -1)
    return torch.empty(shape, dtype=core.DTYPES[spec["dtype"]], device="meta")


@pytest.fixture(scope="module")
def meta_expectations(pack):
    """Reference output metadata on the meta device, computed before Triton is stubbed."""
    expected = {}
    for task, case in _cases(pack):
        out = core.load_reference(task)(*[_meta_input(arg) for arg in case["args"]], **case["kwargs"])
        expected[task["id"], case["id"]] = (tuple(out.shape), out.dtype)
    return expected


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_example_oracle_host_contract_accepts_every_full_size_case(task_id, pack, meta_expectations,
                                                                   host_only_triton, monkeypatch):
    spec = importlib.util.spec_from_file_location(f"perf_host_{task_id}", ORACLES / f"{task_id}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    task = core.load_task(pack, task_id)
    kernel = next(v for v in vars(module).values() if isinstance(v, _RecordedKernel))
    for case in task["cases"]:
        inputs = [_meta_input(arg) for arg in case["args"]]
        expected_shape, expected_dtype = meta_expectations[task_id, case["id"]]
        empty = torch.empty
        with monkeypatch.context() as scoped:
            scoped.setattr(torch, "empty", lambda shape, *, device, dtype:
                           _CudaMeta(empty(shape, dtype=dtype, device="meta")))
            output = getattr(module, task["entry_point"])(*map(_CudaMeta, inputs), **case["kwargs"])
        assert tuple(output.shape) == expected_shape, case["id"]
        assert output.dtype == expected_dtype, case["id"]
    assert len(kernel.calls) == len(task["cases"])


def test_gpu_validate_accepts_the_performance_pack_and_blocks_without_cuda(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "gpu-reference.json"
    report = gpu_validate.validate_gpu(PACK_PATH, output=output, reference_only=True)
    assert report["status"] == "blocked_no_cuda" and report["tasks"] == []
    assert report["identity"]["pack_sha256"] == hashlib.sha256(PACK_PATH.read_bytes()).hexdigest()
    assert report["identity"]["max_input_elements"] >= LIMIT
    assert json.loads(output.read_text())["protocol_version"] == "tritongym-2-performance-v1"


def test_planner_and_runner_accept_the_performance_pack(tmp_path):
    plan = build_plan(PACK_PATH, model="planning-placeholder", repeats=1)
    assert plan["pack_sha256"] == hashlib.sha256(PACK_PATH.read_bytes()).hexdigest()
    assert plan["protocol_version"] == "tritongym-2-performance-v1"
    assert plan["reservation_totals"]["max_individual_case_checks"] == 3 * 10 * 27
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    assert runner.load_plan(path, PACK_PATH)["plan_id"] == plan["plan_id"]
    with pytest.raises(ValueError, match="does not match"):
        runner.load_plan(path, DEV_PATH)


def test_performance_profile_config_matches_public_settings_except_timeout():
    examples = core.REPO_ROOT / "examples/experiments"
    public = json.loads((examples / "public-profile.json").read_text())
    perf = json.loads((examples / "performance-profile.json").read_text())
    assert {k: v for k, v in perf.items() if k != "timeout"} == \
           {k: v for k, v in public.items() if k != "timeout"}
    assert public["timeout"] < perf["timeout"] <= 3600
    configs = profiling.load_config(examples / "performance-profile.json", set(TASK_IDS))
    for config in configs.values():
        assert profiling.prepare(config, device="cuda")["max_input_elements"] == LIMIT


def test_self_profile_without_cuda_is_blocked_and_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "self-profile.json"
    assert profile_performance_oracles.main(["--output", str(output), "--tasks", "add", "matmul"]) == 1
    report = json.loads(output.read_text())
    assert report["pack_sha256"] == hashlib.sha256(PACK_PATH.read_bytes()).hexdigest()
    assert [row["task_id"] for row in report["tasks"]] == ["add", "matmul"]
    assert all(row["status"] == "blocked_no_cuda" and not row["qualified"] and row["guard_bias"] == []
               for row in report["tasks"])
    assert report["all_qualified"] is False and report["scored_submission"] is False
    before = output.read_bytes()
    with pytest.raises(SystemExit):
        profile_performance_oracles.main(["--output", str(output)])
    assert output.read_bytes() == before


def test_self_profile_guard_bias_uses_same_source_medians():
    def timing(median):
        return {"median_ms": median, "relative_iqr": 0.01}
    rows, error = profile_performance_oracles.guard_bias_rows({"cases": [
        {"case_id": "a", "status": "profiled", "candidate_timing": timing(1.2), "oracle_timing": timing(1.0)},
        {"case_id": "b", "status": "candidate_error"},
    ]})
    assert error is None
    assert rows[0]["candidate_over_oracle_median"] == pytest.approx(1.2)
    assert rows[1]["candidate_over_oracle_median"] is None
    _, error = profile_performance_oracles.guard_bias_rows({"cases": [
        {"case_id": "z", "candidate_timing": timing(1.0), "oracle_timing": timing(0.0)}]})
    assert "nonpositive" in error


@pytest.mark.skipif(not torch.cuda.is_available(), reason="performance-pack oracle admission requires a real CUDA GPU")
@pytest.mark.parametrize("task_id", TASK_IDS)
def test_real_cuda_performance_pack_example_oracle_correctness(task_id, pack):
    """GPU correctness of the example oracles on every full-size public case.

    Missing Triton or a failing case is a failure on a CUDA host. Correctness
    only: timing qualification uses the shared scorer commands in
    docs/tritongym2-performance-pack.md.
    """
    task = core.load_task(pack, task_id)
    source = (ORACLES / f"{task_id}.py").read_text()
    checked = core.check_candidate(task, source, protocol_version=pack["protocol_version"],
                                   device="cuda", timeout=600)
    assert checked["all_correct"], checked
    assert {row["case_id"] for row in checked["cases"]} == {case["id"] for case in task["cases"]}
