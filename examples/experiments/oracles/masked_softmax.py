"""UNADMITTED example: last-axis masked softmax with explicit input strides.

Supports rank >= 1, FP32/FP16/BF16 values with a Boolean keep mask of the same
shape, and widths up to 16384. Values and mask are read through their own
strides; no host-side copy is made. Kept entries are normalized in float32 and
cast to the value dtype. Masked entries and rows with nothing kept are exactly
zero. It uses one program per row and is an admission example, not a tuned
performance oracle. Run tests/ci/test_example_profile_oracles.py on the target
GPU first. Empty tensors return empty outputs but do not qualify for timing.

Numerical stabilization/reduction follows the documented Triton primitives:
https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html
"""
import math

import torch
import triton
import triton.language as tl


ADMISSION_STATUS = "unadmitted_example"


@triton.jit
def _masked_softmax_strided(X, KEEP, OUT, WIDTH: tl.constexpr, X_AXIS_STRIDE: tl.constexpr,
                            KEEP_AXIS_STRIDE: tl.constexpr, OUTER_SHAPE: tl.constexpr,
                            OUTER_LOGICAL_STRIDES: tl.constexpr, X_OUTER_STRIDES: tl.constexpr,
                            KEEP_OUTER_STRIDES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    x_base = tl.full((), 0, tl.int64)
    keep_base = tl.full((), 0, tl.int64)
    for axis in tl.static_range(len(OUTER_SHAPE)):
        index = (row // OUTER_LOGICAL_STRIDES[axis]) % OUTER_SHAPE[axis]
        x_base += index * X_OUTER_STRIDES[axis]
        keep_base += index * KEEP_OUTER_STRIDES[axis]
    columns = tl.arange(0, BLOCK)
    inside = columns < WIDTH
    kept = tl.load(KEEP + keep_base + columns * KEEP_AXIS_STRIDE, mask=inside, other=0) != 0
    values = tl.load(X + x_base + columns * X_AXIS_STRIDE, mask=inside, other=0).to(tl.float32)
    values = tl.where(kept, values, -float("inf"))
    has_values = tl.sum(kept.to(tl.int32), axis=0) > 0
    maximum = tl.where(has_values, tl.max(values, axis=0), 0.0)
    weights = tl.where(kept, tl.exp(values - maximum), 0.0)
    denominator = tl.where(has_values, tl.sum(weights, axis=0), 1.0)
    tl.store(OUT + row * WIDTH + columns, weights / denominator, mask=inside)


def triton_masked_softmax(x, keep):
    if not x.is_cuda or not keep.is_cuda or x.device != keep.device:
        raise ValueError("masked_softmax example requires tensors on the same CUDA device")
    if x.ndim < 1:
        raise ValueError("masked_softmax example requires rank >= 1")
    if x.dtype not in {torch.float32, torch.float16, torch.bfloat16}:
        raise ValueError("masked_softmax example supports float32, float16, and bfloat16")
    if keep.dtype != torch.bool or keep.shape != x.shape:
        raise ValueError("keep must be a Boolean tensor with the same shape as x")
    shape = tuple(x.shape)
    width = shape[-1]
    if width > 16384:
        raise ValueError("masked_softmax example supports widths up to 16384")
    out = torch.empty(shape, device=x.device, dtype=x.dtype)
    if not x.numel():
        return out
    outer_shape = shape[:-1]
    outer_logical_strides = tuple(math.prod(outer_shape[index + 1:]) for index in range(len(outer_shape)))
    _masked_softmax_strided[(math.prod(outer_shape),)](
        x, keep, out, width, x.stride(-1), keep.stride(-1), outer_shape, outer_logical_strides,
        tuple(x.stride(index) for index in range(len(outer_shape))),
        tuple(keep.stride(index) for index in range(len(outer_shape))),
        triton.next_power_of_2(width), num_warps=4,
    )
    return out
