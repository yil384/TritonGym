"""Small independent semantic checks for the 2.0 development references."""

import math

import pytest
import torch

from benchmark.taskpacks import references as ref


def test_add_supports_noncontiguous_inputs_without_mutating_them():
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]).T
    b = torch.tensor([[10.0, 20.0, 30.0], [-1.0, -2.0, -3.0]])
    before = a.clone()
    assert not a.is_contiguous()
    assert torch.equal(ref.torch_add(a, b), torch.tensor([[11.0, 23.0, 35.0], [1.0, 2.0, 3.0]]))
    assert torch.equal(a, before)


def test_log_softmax_has_the_requested_axis_and_expected_probabilities():
    x = torch.tensor([[0.0, 0.0], [math.log(3.0), 0.0]])
    expected = torch.tensor([[0.25, 0.5], [0.75, 0.5]])
    torch.testing.assert_close(ref.torch_log_softmax(x, dim=0).exp(), expected)


def test_matmul_transpose_flags_and_output_dtype():
    a = torch.tensor([[1.0, 3.0], [2.0, 4.0]])
    b = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    actual = ref.torch_matmul(a, b, transpose_a=True, transpose_b=True)
    expected = torch.tensor([[1.0, 4.0, 3.0], [3.0, 8.0, 7.0]], dtype=torch.float16)
    assert actual.dtype == torch.float16
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.int32])
def test_dropout_uses_the_supplied_mask_and_scale(mask_dtype):
    x = torch.tensor([-2.0, 3.0, 4.0, -1.0])
    keep = torch.tensor([1, 0, 1, 0], dtype=mask_dtype)
    assert torch.equal(ref.torch_dropout(x, keep, p=0.75), torch.tensor([-8.0, 0.0, 16.0, 0.0]))


@pytest.mark.parametrize("p", [-0.1, 1.0])
def test_dropout_rejects_invalid_probabilities(p):
    with pytest.raises(ValueError, match="p must"):
        ref.torch_dropout(torch.ones(2), torch.ones(2, dtype=torch.bool), p=p)


def test_dequantize_rowwise_uses_signed_integer_values_and_individual_scales():
    x = torch.tensor([[-127, 0, 127], [127, 0, -127]], dtype=torch.int8)
    scales = torch.tensor([2.0, 0.5])
    expected = torch.tensor([[-2.0, 0.0, 2.0], [0.5, 0.0, -0.5]], dtype=torch.float16)
    assert torch.equal(ref.torch_dequantize_rowwise(x, scales), expected)


def test_adam_update_exposes_both_mutations_and_preserves_gradient():
    p = torch.tensor([1.0, -2.0, 3.0])
    grad = torch.tensor([2.0, -2.0, 0.0])
    exp_avg = torch.zeros(3)
    before_grad = grad.clone()
    out = ref.torch_adam_update(p, grad, exp_avg, lr=0.1, wd=0.1, beta1=0.5, beta2=0.25)
    assert out.data_ptr() == p.data_ptr()
    torch.testing.assert_close(p, torch.tensor([0.89, -1.88, 2.97]))
    torch.testing.assert_close(exp_avg, torch.tensor([1.5, -1.5, 0.0]))
    assert torch.equal(grad, before_grad)


def test_block_quantization_returns_integer_values_and_both_scales():
    x = torch.tensor([127.0, 63.5, 0.0, -63.5, -127.0]).reshape(1, 5, 1)
    q_int8, q_scale, k_int8, k_scale = ref.torch_per_block_int8(x, x, BLKQ=5, BLKK=5)
    expected = torch.tensor([127, 64, 0, -64, -127], dtype=torch.int8).reshape(1, 5, 1)
    assert torch.equal(q_int8, expected)
    assert torch.equal(k_int8, expected)
    assert q_scale.dtype == k_scale.dtype == torch.float32
    torch.testing.assert_close(q_scale, torch.tensor([[[math.log2(math.e)]]]))
    assert torch.equal(k_scale, torch.ones(1, 1, 1))


def test_block_quantization_supports_different_lengths_and_partial_blocks():
    q = torch.tensor([127.0, 0.0, 2.0]).reshape(1, 3, 1)
    k = torch.tensor([0.0, 1.0, 3.0, -3.0]).reshape(1, 4, 1)
    q_int8, q_scale, k_int8, k_scale = ref.torch_per_block_int8(q, k, BLKQ=2, BLKK=3)
    assert torch.equal(q_int8, torch.tensor([127, 0, 127], dtype=torch.int8).reshape(1, 3, 1))
    assert torch.equal(k_int8, torch.tensor([0, 42, 127, -127], dtype=torch.int8).reshape(1, 4, 1))
    assert q_scale.shape == k_scale.shape == (1, 2, 1)
    torch.testing.assert_close(q_scale[0, :, 0], torch.tensor([math.log2(math.e), 2 * math.log2(math.e) / 127]))
    torch.testing.assert_close(k_scale[0, :, 0], torch.tensor([3 / 127, 3 / 127]))


def test_block_quantization_has_defined_finite_zero_blocks():
    outputs = ref.torch_per_block_int8(torch.zeros(2, 5, 3), torch.zeros(2, 7, 3), BLKQ=4, BLKK=4)
    assert len(outputs) == 4
    for output in outputs:
        assert torch.isfinite(output).all()
        assert torch.count_nonzero(output) == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_bias_gelu_matches_scalar_erf_definition(dtype):
    x = torch.tensor([[-1.0, 0.0, 2.0], [1.0, -2.0, 0.0]], dtype=dtype)
    bias = torch.tensor([1.0, 0.0, -1.0], dtype=dtype)
    # Values after adding bias are exactly representable in each input dtype.
    expected = torch.tensor(
        [[0.0, 0.0, 0.5 * (1 + math.erf(1 / math.sqrt(2)))],
         [1 + math.erf(math.sqrt(2)), -(1 + math.erf(-math.sqrt(2))),
          -0.5 * (1 + math.erf(-1 / math.sqrt(2)))]],
        dtype=dtype,
    )
    actual = ref.torch_fused_bias_gelu(x, bias)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected)


def test_masked_softmax_ignores_large_masked_values_and_defines_empty_rows():
    x = torch.tensor([[0.0, math.log(3.0), 1000.0], [1000.0, -1000.0, 42.0]])
    keep = torch.tensor([[True, True, False], [False, False, False]])
    actual = ref.torch_masked_softmax(x, keep)
    torch.testing.assert_close(actual, torch.tensor([[0.25, 0.75, 0.0], [0.0, 0.0, 0.0]]))
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
def test_segmented_sum_handles_unsorted_ids_and_missing_segments(id_dtype):
    values = torch.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
    ids = torch.tensor([2, 0, 2, 0], dtype=id_dtype)
    expected = torch.tensor([[6.0, 60.0], [0.0, 0.0], [4.0, 40.0], [0.0, 0.0]])
    assert torch.equal(ref.torch_segmented_sum(values, ids, num_segments=4), expected)


@pytest.mark.parametrize("ids", [
    torch.tensor([0.0, 1.0]),
    torch.tensor([-1, 0]),
    torch.tensor([0, 2]),
])
def test_segmented_sum_rejects_invalid_ids(ids):
    with pytest.raises(ValueError, match="segment_ids"):
        ref.torch_segmented_sum(torch.ones(2, 3), ids, num_segments=2)
