"""Explicit-input repairs for cache, decode, quantization, and sparse tasks.

These are versioned task contracts, not byte-for-byte replacements of the
legacy wrappers. In particular, no reference invents locations or lengths,
unused cache slots remain observable, and quantization returns its data.
"""
from __future__ import annotations

import torch


def _positive_integer(value, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _integer_vector(value: torch.Tensor, size: int, name: str, device) -> None:
    if value.dtype not in (torch.int32, torch.int64) or value.shape != (size,):
        raise ValueError(f"{name} must be an int32/int64 vector of length {size}")
    if value.device != device:
        raise ValueError(f"{name} must be on the input device")


def torch_paged_kv_cache_update(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Write [tokens, heads, width] K/V to explicit unique physical cache slots.

    Cache layouts are [blocks, heads, block_size, width]. A flat slot ``s``
    addresses block ``s // block_size`` and offset ``s % block_size``. K and V
    may have different widths. Both caches are modified and returned; every
    unselected location must retain its original value. Duplicate destinations
    are outside this task's domain, avoiding parallel-write ambiguity.
    """
    if k.ndim != 3 or v.ndim != 3 or k.shape[:2] != v.shape[:2]:
        raise ValueError("k and v must be [tokens, heads, width] with matching tokens and heads")
    if k_cache.ndim != 4 or v_cache.ndim != 4 or k_cache.shape[:3] != v_cache.shape[:3]:
        raise ValueError("caches must have matching [blocks, heads, block_size] dimensions")
    if (k_cache.shape[1] != k.shape[1] or k_cache.shape[3] != k.shape[2]
            or v_cache.shape[3] != v.shape[2]):
        raise ValueError("cache heads and widths must match the K/V inputs")
    if k_cache.shape[0] <= 0 or k_cache.shape[2] <= 0:
        raise ValueError("cache blocks and block_size must be positive")
    if not k.is_floating_point() or not v.is_floating_point():
        raise ValueError("K/V inputs must be floating point")
    if k_cache.dtype != k.dtype or v_cache.dtype != v.dtype:
        raise ValueError("each cache dtype must match its source input")
    if any(tensor.device != k.device for tensor in (v, k_cache, v_cache)):
        raise ValueError("all K/V tensors must be on the same device")
    count = k.shape[0]
    _integer_vector(slot_mapping, count, "slot_mapping", k.device)
    capacity = k_cache.shape[0] * k_cache.shape[2]
    if bool(((slot_mapping < 0) | (slot_mapping >= capacity)).any()):
        raise ValueError("slot_mapping contains an out-of-range physical slot")
    if torch.unique(slot_mapping).numel() != count:
        raise ValueError("slot_mapping must contain unique physical slots")
    block_size = k_cache.shape[2]
    for token in range(count):
        slot = int(slot_mapping[token])
        block, offset = divmod(slot, block_size)
        k_cache[block, :, offset, :] = k[token]
        v_cache[block, :, offset, :] = v[token]
    return k_cache, v_cache


def torch_flash_decode2(
    mid_out: torch.Tensor,
    mid_out_logexpsum: torch.Tensor,
    out: torch.Tensor,
    seq_lengths: torch.Tensor,
    block_seq: int = 8,
) -> torch.Tensor:
    """Merge block attention outputs using explicit effective sequence lengths.

    Shapes are [B,H,T,D], [B,H,T], [B,H,D], and [B]. For batch b, use the first
    ceil(seq_lengths[b] / block_seq) blocks, weight them by softmax of their
    log-sum-exp values, and accumulate in float32. Cast once to out.dtype.
    A zero length produces zeros. ``out`` is overwritten and returned. This
    single contract covers the legacy llama/phi block-size variants.
    """
    _positive_integer(block_seq, "block_seq")
    if mid_out.ndim != 4:
        raise ValueError("mid_out must be [batch, heads, blocks, width]")
    batch, heads, blocks, width = mid_out.shape
    if blocks <= 0 or width <= 0:
        raise ValueError("mid_out must have positive blocks and width")
    if mid_out_logexpsum.shape != (batch, heads, blocks) or out.shape != (batch, heads, width):
        raise ValueError("logexpsum/out shapes do not match mid_out")
    if not mid_out.is_floating_point() or not mid_out_logexpsum.is_floating_point():
        raise ValueError("mid_out and logexpsum must be floating point")
    if out.dtype != mid_out.dtype or out.device != mid_out.device or mid_out_logexpsum.device != mid_out.device:
        raise ValueError("out must match mid_out dtype and all tensors must share its device")
    _integer_vector(seq_lengths, batch, "seq_lengths", mid_out.device)
    if bool(((seq_lengths < 0) | (seq_lengths > blocks * block_seq)).any()):
        raise ValueError("seq_lengths must fit the provided blocks")
    for b in range(batch):
        valid = (int(seq_lengths[b]) + block_seq - 1) // block_seq
        if valid == 0:
            out[b].zero_()
        else:
            weights = torch.softmax(mid_out_logexpsum[b, :, :valid].float(), dim=-1)
            merged = (weights.unsqueeze(-1) * mid_out[b, :, :valid, :].float()).sum(dim=1)
            out[b].copy_(merged.to(out.dtype))
    return out


def torch_quantize_kv_transform(
    K: torch.Tensor, dest_locations: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [sequence, heads, width] and scatter to an explicit permutation.

    Per (sequence, head), scale = max(abs(K.float())) / 127. Quantize in
    float32 with truncation toward zero and clamp to [-127,127]. A zero vector
    has zero scale and zero integer values. Return (int8 data, float32 scales)
    with shapes [S,H,D] and [S,H,1], ordered by dest_locations. A permutation is
    required so every output row is initialized and no writes collide.
    """
    if K.ndim != 3 or not K.is_floating_point() or K.shape[2] <= 0:
        raise ValueError("K must be floating point [sequence, heads, positive width]")
    sequence, heads, _ = K.shape
    _integer_vector(dest_locations, sequence, "dest_locations", K.device)
    expected = torch.arange(sequence, device=K.device, dtype=torch.int64)
    if not torch.equal(torch.sort(dest_locations.to(torch.int64)).values, expected):
        raise ValueError("dest_locations must be a permutation of [0, sequence)")
    if not bool(torch.isfinite(K).all()):
        raise ValueError("K must contain finite values")
    values = K.float()
    scales = values.abs().amax(dim=-1, keepdim=True) / 127.0
    divisor = torch.where(scales == 0, torch.ones_like(scales), scales)
    quantized = torch.trunc(values / divisor).clamp(-127, 127).to(torch.int8)
    output = torch.empty_like(K, dtype=torch.int8)
    output_scales = torch.empty((sequence, heads, 1), dtype=torch.float32, device=K.device)
    destinations = dest_locations.to(torch.int64)
    output[destinations] = quantized
    output_scales[destinations] = scales
    return output, output_scales


def torch_blocksparse_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    block_mask: torch.Tensor,
    BLOCK_M: int = 8,
    BLOCK_N: int = 8,
) -> torch.Tensor:
    """Matrix product with an explicit output-tile mask, including partial tiles.

    ``block_mask`` is Boolean [ceil(M/BLOCK_M), ceil(N/BLOCK_N)]. Keep product
    entries in true output tiles and write zero elsewhere. Accumulate the
    product in float32 and cast to a.dtype. This defines output-tile sparsity,
    not sparsity over the K/reduction dimension.
    """
    _positive_integer(BLOCK_M, "BLOCK_M")
    _positive_integer(BLOCK_N, "BLOCK_N")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("a and b must be compatible matrices")
    if not a.is_floating_point() or b.dtype != a.dtype or b.device != a.device:
        raise ValueError("matrix inputs must share a floating dtype and device")
    rows, columns = a.shape[0], b.shape[1]
    mask_shape = ((rows + BLOCK_M - 1) // BLOCK_M, (columns + BLOCK_N - 1) // BLOCK_N)
    if block_mask.dtype != torch.bool or block_mask.shape != mask_shape or block_mask.device != a.device:
        raise ValueError("block_mask must be Boolean with the exact output-tile shape and device")
    expanded = block_mask.repeat_interleave(BLOCK_M, dim=0).repeat_interleave(BLOCK_N, dim=1)
    mask = expanded[:rows, :columns]
    product = (a.float() @ b.float()).to(a.dtype)
    return torch.where(mask, product, torch.zeros_like(product))
