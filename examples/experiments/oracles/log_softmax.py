"""UNADMITTED example: arbitrary-axis log-softmax with explicit input strides.

Supports rank >= 1, FP32/FP16/BF16, and reduction widths up to 16384. It uses one
program per reduction row and is an admission example, not a tuned performance
oracle. Run tests/ci/test_example_profile_oracles.py on the target GPU first.
Empty tensors return empty outputs but do not qualify for kernel timing.

Numerical stabilization/reduction follows the documented Triton primitives:
https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html
"""
import math

import torch
import triton
import triton.language as tl


ADMISSION_STATUS = "unadmitted_example"


@triton.jit
def _log_softmax_strided(X, OUT, WIDTH: tl.constexpr, INPUT_AXIS_STRIDE: tl.constexpr,
                         OUTPUT_AXIS_STRIDE: tl.constexpr, OUTER_SHAPE: tl.constexpr,
                         OUTER_LOGICAL_STRIDES: tl.constexpr, INPUT_OUTER_STRIDES: tl.constexpr,
                         OUTPUT_OUTER_STRIDES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    input_base = tl.full((), 0, tl.int64)
    output_base = tl.full((), 0, tl.int64)
    for axis in tl.static_range(len(OUTER_SHAPE)):
        index = (row // OUTER_LOGICAL_STRIDES[axis]) % OUTER_SHAPE[axis]
        input_base += index * INPUT_OUTER_STRIDES[axis]
        output_base += index * OUTPUT_OUTER_STRIDES[axis]
    columns = tl.arange(0, BLOCK)
    values = tl.load(X + input_base + columns * INPUT_AXIS_STRIDE,
                     mask=columns < WIDTH, other=-float("inf")).to(tl.float32)
    shifted = values - tl.max(values, axis=0)
    log_denominator = tl.log(tl.sum(tl.exp(shifted), axis=0))
    tl.store(OUT + output_base + columns * OUTPUT_AXIS_STRIDE,
             shifted - log_denominator, mask=columns < WIDTH)


def triton_log_softmax(x, dim=-1):
    if not x.is_cuda or x.ndim < 1:
        raise ValueError("log_softmax example requires a CUDA tensor with rank >= 1")
    if x.dtype not in {torch.float32, torch.float16, torch.bfloat16}:
        raise ValueError("log_softmax example supports float32, float16, and bfloat16")
    if type(dim) is not int or not -x.ndim <= dim < x.ndim:
        raise ValueError("invalid log_softmax dimension")
    dim %= x.ndim
    shape = tuple(x.shape)
    width = shape[dim]
    if width > 16384:
        raise ValueError("log_softmax example supports reduction widths up to 16384")
    out = torch.empty(shape, device=x.device, dtype=x.dtype)
    if not x.numel():
        return out
    outer_axes = tuple(index for index in range(x.ndim) if index != dim)
    outer_shape = tuple(shape[index] for index in outer_axes)
    outer_logical_strides = tuple(math.prod(outer_shape[index + 1:]) for index in range(len(outer_shape)))
    output_strides = tuple(math.prod(shape[index + 1:]) for index in range(len(shape)))
    _log_softmax_strided[(math.prod(outer_shape),)](
        x, out, width, x.stride(dim), output_strides[dim], outer_shape, outer_logical_strides,
        tuple(x.stride(index) for index in outer_axes),
        tuple(output_strides[index] for index in outer_axes), triton.next_power_of_2(width),
        num_warps=4,
    )
    return out
