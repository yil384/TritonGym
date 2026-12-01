"""UNADMITTED example: strided, same-shape floating-point addition.

No real GPU qualification or performance result accompanies this source. Run
tests/ci/test_example_profile_oracles.py on the target CUDA/Triton environment
before using it as a profiling denominator. Empty outputs are supported for
correctness but cannot satisfy a nonempty-kernel runtime eligibility policy.

Uses Triton's documented masked load/store pattern:
https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html
"""
import math

import torch
import triton
import triton.language as tl


ADMISSION_STATUS = "unadmitted_example"


@triton.jit
def _add_strided(A, B, OUT, N: tl.constexpr, SHAPE: tl.constexpr,
                 LOGICAL_STRIDES: tl.constexpr, A_STRIDES: tl.constexpr,
                 B_STRIDES: tl.constexpr, BLOCK: tl.constexpr):
    linear = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offset_a = tl.full((BLOCK,), 0, tl.int64)
    offset_b = tl.full((BLOCK,), 0, tl.int64)
    for axis in tl.static_range(len(SHAPE)):
        index = (linear // LOGICAL_STRIDES[axis]) % SHAPE[axis]
        offset_a += index * A_STRIDES[axis]
        offset_b += index * B_STRIDES[axis]
    left = tl.load(A + offset_a, mask=linear < N, other=0).to(tl.float32)
    right = tl.load(B + offset_b, mask=linear < N, other=0).to(tl.float32)
    tl.store(OUT + linear, left + right, mask=linear < N)


def triton_add(a, b):
    if not a.is_cuda or not b.is_cuda or a.device != b.device:
        raise ValueError("add example requires tensors on the same CUDA device")
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError("add example requires the same input shape and dtype")
    if a.dtype not in {torch.float32, torch.float16, torch.bfloat16}:
        raise ValueError("add example supports float32, float16, and bfloat16")
    shape = tuple(a.shape)
    out = torch.empty(shape, device=a.device, dtype=a.dtype)
    count = a.numel()
    if count:
        logical_strides = tuple(math.prod(shape[index + 1:]) for index in range(len(shape)))
        _add_strided[(triton.cdiv(count, 256),)](
            a, b, out, count, shape, logical_strides, tuple(a.stride()), tuple(b.stride()), 256,
            num_warps=4,
        )
    return out
