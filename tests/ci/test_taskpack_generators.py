import pytest
import torch

from benchmark.taskpacks.core import PackError, materialize_case, validate_case


def case(spec):
    return {"id": "explicit_indices", "seed": 63, "args": [spec]}


def test_permutation_is_unique_repeatable_and_in_range():
    spec = {"shape": [3, 4], "dtype": "int32", "distribution": "permutation", "low": 5, "high": 25}
    a, _ = materialize_case(case(spec))
    b, _ = materialize_case(case(spec))
    assert torch.equal(a[0], b[0])
    assert a[0].unique().numel() == 12
    assert int(a[0].min()) >= 5 and int(a[0].max()) < 25


def test_arange_negative_step_and_reshape():
    spec = {"shape": [2, 3], "dtype": "int64", "distribution": "arange", "low": 10, "step": -2}
    args, _ = materialize_case(case(spec))
    assert torch.equal(args[0], torch.tensor([[10, 8, 6], [4, 2, 0]]))


def test_literal_exact_integer_and_boolean_values():
    spec = {"shape": [2], "dtype": "int64", "distribution": "literal", "values": [2**53, 2**53 + 1]}
    args, _ = materialize_case(case(spec))
    assert int(args[0][1] - args[0][0]) == 1
    mask = {"shape": [2, 2], "dtype": "bool", "distribution": "literal", "values": [1, 0, True, False]}
    args, _ = materialize_case(case(mask))
    assert torch.equal(args[0], torch.tensor([[True, False], [True, False]]))


@pytest.mark.parametrize("distribution", ["literal", "arange", "permutation"])
def test_explicit_values_keep_logical_order_under_transposed_storage(distribution):
    spec = {"shape": [2, 3], "dtype": "int64", "distribution": distribution}
    if distribution == "literal":
        spec["values"] = [1, 2, 3, 4, 5, 6]
    contiguous, _ = materialize_case(case(spec))
    strided, _ = materialize_case(case({**spec, "layout": "transposed"}))
    assert torch.equal(contiguous[0], strided[0])
    assert not strided[0].is_contiguous()


@pytest.mark.parametrize("spec", [
    {"shape": [3], "dtype": "int8", "distribution": "permutation", "low": 1, "high": 3},
    {"shape": [3], "dtype": "int8", "distribution": "arange", "low": 127, "step": 1},
    {"shape": [3], "dtype": "int64", "distribution": "arange", "step": 0},
    {"shape": [1], "dtype": "int32", "distribution": "literal", "values": [1.5]},
    {"shape": [1], "dtype": "int8", "distribution": "literal", "values": [128]},
    {"shape": [1], "dtype": "bool", "distribution": "literal", "values": [2]},
    {"shape": [2], "dtype": "float32", "distribution": "literal", "values": [1]},
])
def test_invalid_explicit_generators_fail_closed(spec):
    with pytest.raises(PackError):
        validate_case(case(spec))


def test_permutation_population_limit_and_float_overflow():
    spec = {"shape": [2], "dtype": "int64", "distribution": "permutation", "high": 10**9}
    with pytest.raises(PackError, match="allocation limit"):
        materialize_case(case(spec), max_input_elements=100)
    overflow = {"shape": [1], "dtype": "float16", "distribution": "literal", "values": [1e10]}
    with pytest.raises(PackError, match="overflow"):
        materialize_case(case(overflow))
