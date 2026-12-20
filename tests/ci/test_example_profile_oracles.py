"""Example-oracle host contracts plus explicit real GPU admission gates.

CPU tests stub only Triton registration/launch, so they check imports, manifest,
wrapper signatures, output metadata, and case coverage. They do not establish
kernel correctness or timing. The three real CUDA gates below must pass on the
intended runtime before the example sources are admitted for profiling.
"""
import importlib.util
import inspect
import math
from pathlib import Path
import sys
from types import ModuleType

import pytest
import torch

from benchmark.experiments import profiling
from benchmark.taskpacks import core, scoring


EXAMPLES = core.REPO_ROOT / "examples/experiments"
TASK_IDS = ("add", "log_softmax", "matmul")
# Oracles for the selection tasks of the first optimizer cycle. They are not in
# the example profile manifest; the timing-qualification gate does not cover them.
SELECTION_ORACLE_IDS = ("dequantize_rowwise", "token_attn_llama2")
# Oracles added for the second optimizer cycle (development split). Same status as above.
CYCLE2_ORACLE_IDS = ("masked_softmax", "adam_update")
# A further selection-family oracle (categorical_sampling). Same status as above.
SELECTION_ADDITION_ORACLE_IDS = ("multinomial_sampling",)
ORACLE_IDS = TASK_IDS + SELECTION_ORACLE_IDS + CYCLE2_ORACLE_IDS + SELECTION_ADDITION_ORACLE_IDS
PACK = core.REPO_ROOT / "benchmark/taskpacks/development.json"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _RecordedKernel:
    def __init__(self, fn):
        self.fn = fn
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))
        return launch


@pytest.fixture
def host_only_triton(monkeypatch):
    """Registration-only stub; running any kernel body would be an error."""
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


class _CudaMetadata:
    """Metadata only: never allocates CUDA storage or computes output values."""

    is_cuda = True
    device = torch.device("cuda")

    def __init__(self, shape, dtype, strides=None):
        self.shape = torch.Size(shape)
        self.ndim = len(shape)
        self.dtype = dtype
        self._strides = (tuple(strides) if strides is not None else
                         tuple(math.prod(shape[index + 1:]) for index in range(len(shape))))

    def numel(self):
        return math.prod(self.shape)

    def stride(self, dim=None):
        return self._strides if dim is None else self._strides[dim]


def test_example_manifest_is_complete_bounded_and_does_not_import_oracles():
    configs = profiling.load_config(EXAMPLES / "public-profile.json", set(TASK_IDS))
    assert set(configs) == set(TASK_IDS)
    for task_id, config in configs.items():
        identity = profiling.prepare(config, device="cuda")
        assert identity["max_profile_calls"] == 3
        assert identity["settings"] == {"warmup_iterations": 5, "measured_iterations": 20,
                                         "max_relative_iqr": 0.25}
        assert identity["timeout"] == 120
        assert identity["oracle_sha256"] == core.code_sha256(
            (EXAMPLES / f"oracles/{task_id}.py").read_text())
        assert "unadmitted_example" in config["oracle_code"]


@pytest.mark.parametrize("task_id", ORACLE_IDS)
def test_example_import_and_host_contract_cover_all_public_cases(task_id, host_only_triton, monkeypatch):
    module = _load(EXAMPLES / f"oracles/{task_id}.py", f"host_example_{task_id}")
    assert module.ADMISSION_STATUS == "unadmitted_example"
    pack = core.load_pack(PACK)
    task = core.load_task(pack, task_id)
    fn = getattr(module, task["entry_point"])
    reference = core.load_reference(task)
    kernels = [value for value in vars(module).values() if isinstance(value, _RecordedKernel)]
    assert len(kernels) == 1
    for case in task["cases"]:
        inputs, kwargs = core.materialize_case(case, device="cpu")
        expected = reference(*core.clone_args(inputs), **kwargs)
        metadata = [_CudaMetadata(tensor.shape, tensor.dtype, tensor.stride()) for tensor in inputs]
        inspect.signature(fn).bind(*metadata, **kwargs)
        with monkeypatch.context() as scoped:
            scoped.setattr(torch, "empty", lambda shape, *, device, dtype:
                           _CudaMetadata(shape, dtype))
            output = fn(*metadata, **kwargs)
        assert output.shape == expected.shape and output.dtype == expected.dtype
    assert len(kernels[0].calls) == len(task["cases"])
    assert all(all(type(size) is int and size > 0 for size in grid)
               for grid, _, _ in kernels[0].calls)


@pytest.mark.parametrize("task_id", ORACLE_IDS)
def test_examples_reject_cpu_inputs_instead_of_silent_torch_fallback(task_id, host_only_triton):
    module = _load(EXAMPLES / f"oracles/{task_id}.py", f"reject_cpu_example_{task_id}")
    pack = core.load_pack(PACK)
    task = core.load_task(pack, task_id)
    args, kwargs = core.materialize_case(task["cases"][0], device="cpu")
    with pytest.raises(ValueError, match="CUDA"):
        getattr(module, task["entry_point"])(*args, **kwargs)


def test_log_softmax_host_contract_rejects_unsupported_axis_or_width(host_only_triton):
    module = _load(EXAMPLES / "oracles/log_softmax.py", "log_softmax_host_limits")
    x = _CudaMetadata((2, 3), torch.float32)
    for dim in (-3, 2, True, 1.0):
        with pytest.raises(ValueError, match="dimension"):
            module.triton_log_softmax(x, dim=dim)
    with pytest.raises(ValueError, match="widths"):
        module.triton_log_softmax(_CudaMetadata((2, 16385), torch.float32))


def _real_cuda_example_profile(task_id):
    pack = core.load_pack(PACK)
    task = core.load_task(pack, task_id)
    source = (EXAMPLES / f"oracles/{task_id}.py").read_text()
    checked = core.check_candidate(task, source, protocol_version=pack["protocol_version"],
                                   device="cuda", timeout=120)
    assert checked["all_correct"], checked
    report = scoring.profile_candidate(
        task, source, source, protocol_version=pack["protocol_version"], device="cuda",
        timeout=120, settings={"warmup_iterations": 1, "measured_iterations": 5,
                               "max_relative_iqr": 1.0},
    )
    return task, report


def _assert_unqualified_timing_withholds_speedup(report):
    """Unstable timing is retained raw evidence and must never yield a speedup."""
    assert report["status"] == "timing_unstable" and report["qualified"] is False, report
    assert report["timing_status"] == "unstable"
    assert report["speedup_vs_oracle"] is None
    assert any(row["status"] == "timing_unstable" for row in report["cases"])
    for row in report["cases"]:
        assert row["status"] in {"profiled", "timing_unstable"}, row
        if row["status"] == "timing_unstable":
            assert row["speedup_vs_oracle"] is None, row
        else:
            assert math.isfinite(row["speedup_vs_oracle"]) and row["speedup_vs_oracle"] > 0, row


@pytest.mark.skipif(not torch.cuda.is_available(), reason="example oracle admission requires a real CUDA GPU")
@pytest.mark.parametrize("task_id", ORACLE_IDS)
def test_real_cuda_example_oracle_admission(task_id):
    """Correctness, actual Triton evidence, and bounded profiling on all cases.

    CUDA hosts must have Triton/CUPTI; missing runtime support, an incorrect
    output on any warmup/measured/final invocation, or missing kernel evidence
    is a failure. Timing *stability* is not asserted here: on a shared host the
    synchronized-invocation interval includes host scheduling gaps, and the
    first lab run (2026-12-01, load average ~180 on 256 threads) produced
    bimodal 0.1/4.8 ms samples for a 16x16 add. Stability is a separate gate,
    ``test_real_cuda_example_oracle_timing_qualification``. An unstable result
    must still withhold every speedup. No speedup threshold or SOTA claim is
    inferred from these deliberately small public contract cases.
    """
    task, report = _real_cuda_example_profile(task_id)
    assert report["status"] in {"profiled", "timing_unstable"}, report
    assert report["candidate_correctness"] is True
    assert report["triton_eligibility"] == "eligible_under_runtime_policy_v1"
    assert {row["case_id"] for row in report["cases"]} == {case["id"] for case in task["cases"]}
    assert all(row["eligibility"]["eligible"] and row["eligibility"]["cuda_kernel_events"]
               for row in report["cases"])
    settings = report["settings"]
    for row in report["cases"]:
        for role in ("candidate", "oracle"):
            samples = row[role + "_timing"]["samples_ms"]
            assert len(samples) == settings["measured_iterations"]
            assert all(math.isfinite(value) and value > 0 for value in samples)
    if report["status"] == "profiled":
        assert report["qualified"] is True
        assert math.isfinite(report["speedup_vs_oracle"]) and report["speedup_vs_oracle"] > 0
    else:
        _assert_unqualified_timing_withholds_speedup(report)
    # Candidate-only guard overhead is included in this diagnostic metric, so
    # even self-profiling need not produce a ratio of exactly one.
    assert report["scored_submission"] is False and report["leaderboard_ready"] is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="example oracle timing gate requires a real CUDA GPU")
@pytest.mark.parametrize("task_id", TASK_IDS)
def test_real_cuda_example_oracle_timing_qualification(task_id):
    """Stable diagnostic timing under the permissive smoke threshold.

    This fails, rather than skips, on a CUDA host whose timing is not stable
    enough, e.g. when other users saturate the host CPUs. Run it on a
    controlled host before any timing qualification; a failure is
    environment evidence to record, not a reason to loosen the threshold.
    """
    _, report = _real_cuda_example_profile(task_id)
    assert report["status"] == "profiled" and report["qualified"], report
    assert math.isfinite(report["speedup_vs_oracle"]) and report["speedup_vs_oracle"] > 0
