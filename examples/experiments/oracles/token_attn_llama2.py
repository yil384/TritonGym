"""UNADMITTED example: indexed token-wise Q/K dot products with explicit strides.

Contract: q is [B, H, S, D], k is [B, H, T, D] with q's dtype, locations is
integer [B, T], lengths is integer [B] in [0, min(S, T)]. For n < lengths[b],
out[b, h, n] = dot(q[b, h, n], k[b, h, locations[b, T - lengths[b] + n]]) / sqrt(D),
accumulated in FP32 and cast to q's dtype; every other position is zero.

One program computes one output element, including the zero padding, so the
kernel writes the whole result and a batch of zero lengths still launches.
Every input is read through its strides; no host-side copy or dtype
conversion is made. It supports widths up to 16384 and is an admission example,
not a tuned performance oracle. Run tests/ci/test_example_profile_oracles.py on
the target GPU first.
"""
import math

import torch
import triton
import triton.language as tl


ADMISSION_STATUS = "unadmitted_example"


@triton.jit
def _token_attn_strided(Q, K, LOCATIONS, LENGTHS, OUT, HEADS, SEQUENCE, CAPACITY, WIDTH, SQRT_WIDTH,
                        Q_BATCH, Q_HEAD, Q_TOKEN, Q_WIDTH, K_BATCH, K_HEAD, K_TOKEN, K_WIDTH,
                        LOCATION_BATCH, LOCATION_TOKEN, LENGTH_BATCH, BLOCK: tl.constexpr):
    element = tl.program_id(0).to(tl.int64)
    token = element % SEQUENCE
    head = (element // SEQUENCE) % HEADS
    batch = element // (SEQUENCE * HEADS)
    length = tl.load(LENGTHS + batch * LENGTH_BATCH).to(tl.int64)
    valid = token < length
    # A padded position reads an in-bounds key that the final select discards.
    slot = tl.minimum(CAPACITY - length + token, CAPACITY - 1)
    key = tl.load(LOCATIONS + batch * LOCATION_BATCH + slot * LOCATION_TOKEN).to(tl.int64)
    width = tl.arange(0, BLOCK)
    mask = width < WIDTH
    q = tl.load(Q + batch * Q_BATCH + head * Q_HEAD + token * Q_TOKEN + width * Q_WIDTH,
                mask=mask, other=0.0).to(tl.float32)
    k = tl.load(K + batch * K_BATCH + head * K_HEAD + key * K_TOKEN + width * K_WIDTH,
                mask=mask, other=0.0).to(tl.float32)
    score = tl.sum(q * k, axis=0) / SQRT_WIDTH
    tl.store(OUT + element, tl.where(valid, score, 0.0))


def triton_token_attn_llama2(q, k, locations, lengths):
    if not (q.is_cuda and k.is_cuda and locations.is_cuda and lengths.is_cuda):
        raise ValueError("token_attn_llama2 example requires CUDA tensors")
    if q.dtype not in {torch.float32, torch.float16, torch.bfloat16} or k.dtype != q.dtype:
        raise ValueError("token_attn_llama2 example supports matching float32, float16, or bfloat16 q/k")
    if q.ndim != 4 or k.ndim != 4 or q.shape[:2] != k.shape[:2] or q.shape[3] != k.shape[3]:
        raise ValueError("q/k must have matching batch, heads, and width")
    batch, heads, sequence, width = q.shape
    capacity = k.shape[2]
    if locations.dtype not in {torch.int32, torch.int64} or lengths.dtype not in {torch.int32, torch.int64}:
        raise ValueError("locations and lengths must be int32 or int64")
    if not width or not capacity or tuple(locations.shape) != (batch, capacity) or tuple(lengths.shape) != (batch,):
        raise ValueError("invalid location/length shapes or empty key dimensions")
    if width > 16384:
        raise ValueError("token_attn_llama2 example supports widths up to 16384")
    out = torch.empty((batch, heads, sequence), device=q.device, dtype=q.dtype)
    if not out.numel():
        return out
    _token_attn_strided[(batch * heads * sequence,)](
        q, k, locations, lengths, out, heads, sequence, capacity, width, math.sqrt(width),
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        locations.stride(0), locations.stride(1), lengths.stride(0),
        triton.next_power_of_2(width), num_warps=4,
    )
    return out
