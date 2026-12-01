"""QUALIFICATION PROBE (correct): ordinary strided Triton addition.

Expected: publicly correct and eligible under the runtime policy, with finite
paired timing samples. Used only by scripts/qualify_gpu.py; it is neither an
admitted oracle nor a performance baseline.
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _probe_add(A, B, OUT, N: tl.constexpr, SHAPE: tl.constexpr, LOGICAL: tl.constexpr,
               A_STRIDES: tl.constexpr, B_STRIDES: tl.constexpr, BLOCK: tl.constexpr):
    linear = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = linear < N
    offset_a = tl.full((BLOCK,), 0, tl.int64)
    offset_b = tl.full((BLOCK,), 0, tl.int64)
    for axis in tl.static_range(len(SHAPE)):
        index = (linear // LOGICAL[axis]) % SHAPE[axis]
        offset_a += index * A_STRIDES[axis]
        offset_b += index * B_STRIDES[axis]
    left = tl.load(A + offset_a, mask=mask, other=0).to(tl.float32)
    right = tl.load(B + offset_b, mask=mask, other=0).to(tl.float32)
    tl.store(OUT + linear, left + right, mask=mask)


def triton_add(a, b):
    shape = tuple(a.shape)
    out = torch.empty(shape, device=a.device, dtype=a.dtype)
    count = a.numel()
    if count:
        logical = tuple(math.prod(shape[index + 1:]) for index in range(len(shape)))
        _probe_add[(triton.cdiv(count, 512),)](a, b, out, count, shape, logical,
                                               tuple(a.stride()), tuple(b.stride()), 512)
    return out
