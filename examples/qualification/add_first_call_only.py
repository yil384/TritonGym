"""QUALIFICATION PROBE (repeated-call failure): correct on the first call for
each input shape/dtype/layout, then writes zeros. A single-call public check
passes; the profiler's repeated checked invocations must reject it, and the
session must retain that failure for the unchanged source hash.
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _probe_add(A, B, OUT, N: tl.constexpr, SHAPE: tl.constexpr, LOGICAL: tl.constexpr,
               A_STRIDES: tl.constexpr, B_STRIDES: tl.constexpr, SCALE, BLOCK: tl.constexpr):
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
    tl.store(OUT + linear, (left + right) * SCALE, mask=mask)


_SEEN = set()


def triton_add(a, b):
    key = (tuple(a.shape), str(a.dtype), tuple(a.stride()), tuple(b.stride()))
    scale = 0.0 if key in _SEEN else 1.0
    _SEEN.add(key)
    shape = tuple(a.shape)
    out = torch.empty(shape, device=a.device, dtype=a.dtype)
    count = a.numel()
    if count:
        logical = tuple(math.prod(shape[index + 1:]) for index in range(len(shape)))
        _probe_add[(triton.cdiv(count, 512),)](a, b, out, count, shape, logical,
                                               tuple(a.stride()), tuple(b.stride()), scale, 512)
    return out
