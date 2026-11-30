"""Task-pack tests exercise incorrect submissions, not only happy-path references."""
import copy
import json

import pytest
import torch

from benchmark.taskpacks.core import (
    DEFAULT_PACK, PackError, _check_inline, compare_tree, load_pack, load_task,
    materialize_case, public_task, validate_case, validate_pack,
)


@pytest.fixture(scope="module")
def pack():
    return load_pack()


def test_all_public_cases_have_repeatable_nontrivial_references(pack):
    report = validate_pack(pack)
    assert report["all_healthy"], report
    assert report["task_count"] == 10
    assert report["case_count"] == 40
    assert report["oracle_validation"] == "not_run"


def test_input_materialization_is_local_repeatable_and_preserves_layout():
    case = {"id": "layout", "seed": 85, "args": [
        {"shape": [3, 7], "dtype": "float32", "distribution": "normal", "layout": "transposed"},
        {"shape": [100], "dtype": "int8", "distribution": "randint", "low": -127, "high": 128},
        {"shape": [100], "dtype": "bool", "distribution": "bernoulli", "p": 0.5},
    ]}
    before = torch.get_rng_state().clone()
    first, _ = materialize_case(case)
    second, _ = materialize_case(case)
    assert torch.equal(before, torch.get_rng_state())
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    assert first[0].shape == (3, 7) and not first[0].is_contiguous()
    assert first[1].dtype == torch.int8 and int(first[1].min()) >= -127
    assert first[2].dtype == torch.bool and first[2].any() and (~first[2]).any()


@pytest.mark.parametrize("out", [
    torch.full((2, 3), float("nan")),
    torch.full((2, 3), float("inf")),
    torch.ones(1, 2, 3),
    torch.ones(2, 1),
    torch.complex(torch.ones(2, 3), torch.ones(2, 3)),
    torch.ones(2, 3, dtype=torch.float64),
])
def test_bad_tensor_shapes_values_and_types_fail(out):
    assert compare_tree(out, torch.ones(2, 3), atol=1e-3, rtol=1e-3)


def test_integer_comparison_does_not_lose_low_bits():
    out = torch.tensor([2**53 + 1], dtype=torch.int64)
    ref = torch.tensor([2**53], dtype=torch.int64)
    assert compare_tree(out, ref, atol=1.0, rtol=1.0)[0]["reason"] == "discrete_values"
    assert not compare_tree(ref.clone(), ref, atol=0, rtol=0)


def test_complex_reference_comparison_keeps_imaginary_values():
    ref = torch.tensor([1 + 2j], dtype=torch.complex64)
    bad = torch.tensor([1 + 3j], dtype=torch.complex64)
    assert compare_tree(bad, ref, atol=0, rtol=0)
    assert not compare_tree(ref.clone(), ref, atol=0, rtol=0)


def test_multi_output_requires_every_output_and_correct_container():
    ref = (torch.tensor([1.]), torch.tensor([2], dtype=torch.int8))
    assert compare_tree((ref[0],), ref, atol=0, rtol=0)
    assert compare_tree(list(ref), ref, atol=0, rtol=0)
    errors = compare_tree((ref[0], torch.tensor([3], dtype=torch.int8)), ref, atol=0, rtol=0)
    assert errors[0]["path"] == "output[1]"


def run_inline(pack, task_id, code):
    task = load_task(pack, task_id)
    return _check_inline(task, code, task["cases"], "cpu", 8_388_608)


def test_correct_add_and_complex_false_positive(pack):
    good = run_inline(pack, "add", "def triton_add(a,b):\n    return a+b\n")
    assert good["all_correct"], good
    bad = run_inline(pack, "add", "import torch\ndef triton_add(a,b):\n    return torch.complex((a+b).float(), torch.ones_like(a).float())\n")
    assert not bad["all_correct"]
    assert all(row["status"] == "wrong" for row in bad["cases"])


def test_returning_correct_values_but_mutating_readonly_input_fails(pack):
    report = run_inline(pack, "add", "def triton_add(a,b):\n    out=a+b\n    a.zero_()\n    return out\n")
    assert not report["all_correct"]
    assert any(m["reason"] == "modified_readonly_input" for row in report["cases"] for m in row.get("mismatches", []))


def test_adam_must_update_momentum_as_well_as_return_value(pack):
    code = """
from benchmark.taskpacks.references import torch_adam_update
def triton_adam_update(p, grad, exp_avg, **kwargs):
    return torch_adam_update(p, grad, exp_avg.clone(), **kwargs)
"""
    report = run_inline(pack, "adam_update", code)
    assert not report["all_correct"]
    assert any("state.2" in m["path"] for row in report["cases"] for m in row.get("mismatches", []))
    good = run_inline(pack, "adam_update", "from benchmark.taskpacks.references import torch_adam_update as triton_adam_update\n")
    assert good["all_correct"], good


@pytest.mark.parametrize("task_id", ["dropout", "dequantize_rowwise", "per_block_int8"])
def test_previously_weak_tasks_reject_zero_return(pack, task_id):
    code = f"""
import torch
from benchmark.taskpacks.references import torch_{task_id}
def zero(x):
    return tuple(zero(y) for y in x) if isinstance(x, tuple) else torch.zeros_like(x)
def triton_{task_id}(*args, **kwargs):
    return zero(torch_{task_id}(*args, **kwargs))
"""
    report = run_inline(pack, task_id, code)
    assert not report["all_correct"], report


def test_public_contract_is_an_independent_copy(pack):
    task = load_task(pack, "add")
    contract = public_task(task, pack["protocol_version"])
    assert "reference_source" in contract
    assert "hidden" not in contract and "cases_file" not in contract
    contract["cases"].clear()
    assert len(task["cases"]) == 4


@pytest.mark.parametrize("edit", [
    lambda c: c.update(seed=True),
    lambda c: c["args"][0].update(dtype="float17"),
    lambda c: c["args"][0].update(shape=[-1]),
    lambda c: c["args"][0].update(distribution="randint", dtype="int8", low=0, high=300),
])
def test_invalid_case_declarations_fail(edit, pack):
    case = copy.deepcopy(pack["tasks"][0]["cases"][0])
    edit(case)
    with pytest.raises(PackError):
        validate_case(case)


def test_duplicate_case_and_nonfinite_tolerance_fail(pack, tmp_path):
    bad = copy.deepcopy(pack)
    bad["tasks"][0]["cases"].append(copy.deepcopy(bad["tasks"][0]["cases"][0]))
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(PackError, match="duplicate case"):
        load_pack(path)
    bad = copy.deepcopy(pack)
    bad["tasks"][0]["atol"] = float("nan")
    path.write_text(json.dumps(bad))
    with pytest.raises(PackError, match="atol"):
        load_pack(path)


def test_input_limit_is_explicit(pack):
    with pytest.raises(PackError, match="exceeds limit"):
        materialize_case(pack["tasks"][0]["cases"][0], max_input_elements=1)
