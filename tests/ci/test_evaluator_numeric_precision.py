"""Regression cases that lossy numeric casts can otherwise accept."""
import math

import pytest
import torch

from benchmark.eval.correctness import TOLERANCE, compare_outputs


def accepted(out, ref):
    result = compare_outputs(out, ref)
    return "mismatch" not in result and result["max_abs"] <= TOLERANCE


@pytest.mark.parametrize("imaginary", [0.0, 1.0, float("nan"), float("inf")])
def test_complex_outputs_cannot_satisfy_a_real_contract(imaginary):
    ref = torch.tensor([2.0])
    out = torch.complex(ref, torch.full_like(ref, imaginary))
    assert not accepted(out, ref)


def test_real_output_does_not_drop_a_complex_reference_component():
    assert not accepted(torch.tensor([2.0]), torch.tensor([2 + 1j]))


def test_complex_error_uses_both_components_and_magnitude():
    ref = torch.tensor([0j], dtype=torch.complex128)
    assert accepted(torch.tensor([0.006 + 0.006j], dtype=torch.complex128), ref)
    out = torch.tensor([0.008 + 0.008j], dtype=torch.complex128)
    result = compare_outputs(out, ref)
    assert result["max_abs"] == pytest.approx(math.hypot(0.008, 0.008))
    assert not accepted(out, ref)


@pytest.mark.parametrize("ref,out", [
    (complex(float("nan"), 2), complex(float("nan"), 3)),
    (complex(float("inf"), 2), complex(float("inf"), 3)),
    (complex(2, float("nan")), complex(3, float("nan"))),
    (complex(float("nan"), 2), complex(2, float("nan"))),
    (complex(float("inf"), 2), complex(float("-inf"), 2)),
], ids=["nan_real_finite_imaginary", "inf_real_finite_imaginary",
        "finite_real_nan_imaginary", "nan_in_other_component", "opposite_infinity"])
def test_complex_nonfinite_components_do_not_mask_other_errors(ref, out):
    assert not accepted(torch.tensor([out], dtype=torch.complex128),
                        torch.tensor([ref], dtype=torch.complex128))


def test_matching_complex_nonfinite_components_preserve_legacy_policy():
    ref = torch.tensor([complex(float("nan"), 2), complex(3, float("inf")),
                        complex(float("nan"), float("-inf"))], dtype=torch.complex128)
    assert accepted(ref.clone(), ref)


def test_noncontiguous_conjugated_complex_views_are_compared_by_value():
    base = torch.tensor([[1 + 2j, 3 + 4j], [5 + 6j, 7 + 8j]], dtype=torch.complex128)
    ref = base.t().conj()
    assert not ref.is_contiguous() and ref.is_conj()
    assert accepted(ref.resolve_conj(), ref)
    assert not accepted(ref + 1j, ref)


@pytest.mark.parametrize("ref,out", [
    (2**53, 2**53 + 1),
    (2**63 - 1, 2**63 - 2),
    (-2**63, -2**63 + 1),
])
def test_adjacent_int64_values_never_collapse_to_the_same_answer(ref, out):
    reference = torch.tensor([ref], dtype=torch.int64)
    assert accepted(reference.clone(), reference)
    assert not accepted(torch.tensor([out], dtype=torch.int64), reference)


def test_integer_widths_can_differ_without_losing_values():
    assert accepted(torch.tensor([-2, 0, 4], dtype=torch.int32),
                    torch.tensor([-2, 0, 4], dtype=torch.int64))


def test_integer_and_floating_categories_are_not_interchangeable():
    assert not accepted(torch.tensor([2**53], dtype=torch.float64),
                        torch.tensor([2**53 + 1], dtype=torch.int64))
    assert not accepted(torch.tensor([2**53 + 1], dtype=torch.int64),
                        torch.tensor([2**53], dtype=torch.float64))


def test_boolean_and_integer_categories_are_not_interchangeable():
    assert not accepted(torch.tensor([1]), torch.tensor([True]))
    assert not accepted(torch.tensor([True]), torch.tensor([1]))


def test_uint64_values_remain_exact_without_signed_aliases():
    ref = torch.tensor([2**64 - 1], dtype=torch.uint64)
    assert accepted(ref.clone(), ref)
    assert not accepted(torch.tensor([2**64 - 2], dtype=torch.uint64), ref)
    assert not accepted(torch.tensor([-1], dtype=torch.int64), ref)
    assert not accepted(ref, torch.tensor([-1], dtype=torch.int64))
    assert accepted(torch.tensor([2**63 - 1], dtype=torch.uint64),
                    torch.tensor([2**63 - 1], dtype=torch.int64))


def test_empty_numeric_outputs_are_well_defined():
    for dtype in (torch.float32, torch.complex64, torch.int64, torch.bool):
        ref = torch.empty((0, 3), dtype=dtype)
        assert accepted(ref.clone(), ref)
