"""Known-answer checks for explicit state, locations, lengths, and sparse masks."""
import math

import pytest
import torch

from benchmark.taskpacks import references_stateful as ref
from benchmark.taskpacks.core import _check_inline, load_pack, load_task


def test_cache_updates_both_outputs_and_preserves_other_slots():
    k = torch.tensor([[[10., 11.]], [[20., 21.]]])
    v = torch.tensor([[[30., 31., 32.]], [[40., 41., 42.]]])
    kc = torch.full((2, 1, 2, 2), -1.)
    vc = torch.full((2, 1, 2, 3), -2.)
    inputs = (k.clone(), v.clone())
    out_k, out_v = ref.torch_paged_kv_cache_update(k, v, kc, vc, torch.tensor([3, 0]))
    assert out_k.data_ptr() == kc.data_ptr() and out_v.data_ptr() == vc.data_ptr()
    assert torch.equal(kc[:, 0], torch.tensor([[[20., 21.], [-1., -1.]], [[-1., -1.], [10., 11.]]]))
    assert torch.equal(vc[:, 0], torch.tensor([[[40., 41., 42.], [-2., -2., -2.]], [[-2., -2., -2.], [30., 31., 32.]]]))
    assert torch.equal(k, inputs[0]) and torch.equal(v, inputs[1])


@pytest.mark.parametrize("slots", [torch.tensor([0, 0]), torch.tensor([-1, 0]), torch.tensor([0, 4]), torch.tensor([0., 1.])])
def test_cache_rejects_invalid_destinations_before_writing(slots):
    cache = torch.full((2, 1, 2, 2), 7.)
    other = torch.full_like(cache, 9.)
    with pytest.raises(ValueError, match="slot_mapping"):
        ref.torch_paged_kv_cache_update(torch.ones(2, 1, 2), torch.ones(2, 1, 2), cache, other, slots)
    assert torch.all(cache == 7) and torch.all(other == 9)


def test_cache_supports_noncontiguous_cache_storage():
    base_k = torch.zeros(2, 1, 3, 2)
    base_v = torch.zeros(2, 1, 3, 2)
    cache_k, cache_v = base_k.transpose(-2, -1), base_v.transpose(-2, -1)
    assert not cache_k.is_contiguous()
    ref.torch_paged_kv_cache_update(torch.tensor([[[1., 2., 3.]]]), torch.tensor([[[4., 5., 6.]]]), cache_k, cache_v, torch.tensor([2], dtype=torch.int32))
    assert torch.equal(base_k[1, 0, :, 0], torch.tensor([1., 2., 3.]))
    assert torch.equal(base_v[1, 0, :, 0], torch.tensor([4., 5., 6.]))


def test_decode_merge_uses_lengths_and_preserves_output_identity():
    mid = torch.tensor([[[[2., 4.], [10., 20.], [999., 999.]]], [[[3., 5.], [7., 9.], [11., 13.]]]])
    lse = torch.tensor([[[0., math.log(3.), 1000.]], [[1000., 2000., 3000.]]])
    out = torch.full((2, 1, 2), -17.)
    result = ref.torch_flash_decode2(mid, lse, out, torch.tensor([5, 0]), block_seq=4)
    assert result.data_ptr() == out.data_ptr()
    torch.testing.assert_close(out, torch.tensor([[[8., 16.]], [[0., 0.]]]))


def test_decode_merge_is_stable_under_a_large_common_log_offset():
    mid = torch.tensor([[[[1.], [3.], [5.]]]], dtype=torch.float16)
    lse = torch.tensor([[[10000., 10000., 10000.]]])
    out = torch.empty(1, 1, 1, dtype=torch.float16)
    assert torch.equal(ref.torch_flash_decode2(mid, lse, out, torch.tensor([6], dtype=torch.int32), block_seq=2), torch.tensor([[[3.]]], dtype=torch.float16))


@pytest.mark.parametrize("lengths", [torch.tensor([-1]), torch.tensor([7]), torch.tensor([1.])])
def test_decode_rejects_invalid_lengths(lengths):
    with pytest.raises(ValueError, match="seq_lengths"):
        ref.torch_flash_decode2(torch.zeros(1, 1, 3, 2), torch.zeros(1, 1, 3), torch.ones(1, 1, 2), lengths, block_seq=2)


def test_decode_rejects_invalid_block_size():
    with pytest.raises(ValueError, match="block_seq"):
        ref.torch_flash_decode2(torch.zeros(1, 1, 1, 2), torch.zeros(1, 1, 1), torch.zeros(1, 1, 2), torch.tensor([0]), block_seq=0)


def test_quantization_returns_truncated_values_and_scattered_fp32_scales():
    values = torch.tensor([[[127., 63.5, -127.]], [[254., 0., -127.]]], dtype=torch.float16)
    before = values.clone()
    quantized, scales = ref.torch_quantize_kv_transform(values, torch.tensor([1, 0]))
    assert torch.equal(quantized, torch.tensor([[[127, 0, -63]], [[127, 63, -127]]], dtype=torch.int8))
    assert scales.dtype == torch.float32
    assert torch.equal(scales, torch.tensor([[[2.]], [[1.]]]))
    assert torch.equal(values, before)


def test_quantization_defines_zero_heads_without_nonfinite_values():
    values = torch.tensor([[[0., 0.], [127., -127.]], [[254., 0.], [0., 0.]]])
    quantized, scales = ref.torch_quantize_kv_transform(values, torch.tensor([1, 0], dtype=torch.int32))
    assert torch.equal(scales[:, :, 0], torch.tensor([[2., 0.], [0., 1.]]))
    assert torch.equal(quantized[0, 1], torch.zeros(2, dtype=torch.int8))
    assert torch.equal(quantized[1, 0], torch.zeros(2, dtype=torch.int8))
    assert torch.isfinite(scales).all()


@pytest.mark.parametrize("destinations", [torch.tensor([0, 0]), torch.tensor([0, 2]), torch.tensor([-1, 1]), torch.tensor([0., 1.])])
def test_quantization_rejects_incomplete_or_colliding_locations(destinations):
    with pytest.raises(ValueError, match="dest_locations"):
        ref.torch_quantize_kv_transform(torch.ones(2, 1, 3), destinations)


def test_block_sparse_mask_crops_partial_output_tiles():
    a = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
    b = torch.tensor([[1., 0., 1., 2., -1.], [0., 1., 1., -1., 2.]])
    mask = torch.tensor([[True, False], [False, True]])
    actual = ref.torch_blocksparse_matmul(a, b, mask, BLOCK_M=2, BLOCK_N=3)
    expected = torch.tensor([[1., 2., 3., 0., 0.], [3., 4., 7., 0., 0.], [0., 0., 0., 4., 7.]])
    assert torch.equal(actual, expected)


def test_block_sparse_matmul_accumulates_in_fp32_and_preserves_low_precision_dtype():
    a = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.bfloat16).T
    b = torch.tensor([[1., -1.], [2., 0.]], dtype=torch.bfloat16)
    result = ref.torch_blocksparse_matmul(a, b, torch.ones(1, 1, dtype=torch.bool), BLOCK_M=3, BLOCK_N=3)
    assert result.dtype == torch.bfloat16
    assert torch.equal(result, torch.tensor([[7., -1.], [10., -2.]], dtype=torch.bfloat16))


@pytest.mark.parametrize("mask", [torch.ones(1, 1), torch.ones(2, 2, dtype=torch.bool)])
def test_block_sparse_rejects_wrong_mask_type_or_shape(mask):
    with pytest.raises(ValueError, match="block_mask"):
        ref.torch_blocksparse_matmul(torch.ones(2, 3), torch.ones(3, 2), mask, BLOCK_M=2, BLOCK_N=2)


@pytest.fixture(scope="module")
def stateful_pack():
    return load_pack("benchmark/taskpacks/repairs_stateful.json")


def _check(pack, task_id, code):
    task = load_task(pack, task_id)
    return _check_inline(task, code, task["cases"], "cpu", 8_388_608)


def test_cache_noop_is_rejected_on_public_cases(stateful_pack):
    result = _check(stateful_pack, "paged_kv_cache_update", "def triton_paged_kv_cache_update(k,v,k_cache,v_cache,slot_mapping):\n    return k_cache,v_cache\n")
    assert not result["all_correct"]
    assert all(row["status"] == "wrong" for row in result["cases"])


def test_cache_returning_correct_values_without_updating_v_state_is_rejected(stateful_pack):
    code = """
from benchmark.taskpacks.references_stateful import torch_paged_kv_cache_update
def triton_paged_kv_cache_update(k,v,k_cache,v_cache,slot_mapping):
    return torch_paged_kv_cache_update(k,v,k_cache,v_cache.clone(),slot_mapping)
"""
    result = _check(stateful_pack, "paged_kv_cache_update", code)
    assert not result["all_correct"]
    assert all(any(m["path"] == "output.state.3" for m in row["mismatches"]) for row in result["cases"])


def test_decode_returning_correct_values_without_out_mutation_is_rejected(stateful_pack):
    code = """
from benchmark.taskpacks.references_stateful import torch_flash_decode2
def triton_flash_decode2(mid_out,mid_out_logexpsum,out,seq_lengths,block_seq=8):
    return torch_flash_decode2(mid_out,mid_out_logexpsum,out.clone(),seq_lengths,block_seq)
"""
    result = _check(stateful_pack, "flash_decode2", code)
    assert not result["all_correct"]
    assert all(any(m["path"] == "output.state.2" for m in row["mismatches"]) for row in result["cases"])


def test_quantization_zero_return_shortcut_is_rejected(stateful_pack):
    code = """
import torch
from benchmark.taskpacks.references_stateful import torch_quantize_kv_transform
def triton_quantize_kv_transform(K,dest_locations):
    q,s=torch_quantize_kv_transform(K,dest_locations)
    return torch.zeros_like(q),torch.zeros_like(s)
"""
    result = _check(stateful_pack, "quantize_kv_transform", code)
    assert not result["all_correct"]
    assert sum(row["status"] == "wrong" for row in result["cases"]) == 3


def test_sparse_candidate_must_apply_the_mask(stateful_pack):
    code = """
def triton_blocksparse_matmul(a,b,block_mask,BLOCK_M=8,BLOCK_N=8):
    return (a.float() @ b.float()).to(a.dtype)
"""
    result = _check(stateful_pack, "blocksparse_matmul", code)
    assert not result["all_correct"]
    assert any(row["status"] == "wrong" for row in result["cases"])
