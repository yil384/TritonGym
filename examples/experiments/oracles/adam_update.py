"""UNADMITTED example: the task's sign-update rule, in place, with explicit strides.

This is the legacy rule of the task reference, not conventional Adam:

    p       <- p * (1 - lr * wd)
    diff     = exp_avg - grad
    update   = diff * beta1 + grad
    p       <- p - lr * sign(update)        (unchanged where update == 0)
    exp_avg <- diff * beta2 + grad

``p`` and ``exp_avg`` are mutated in place through their own strides, ``grad``
is only read, and ``p`` is returned. No host-side copy is made, so a
non-contiguous ``p`` or ``exp_avg`` is updated in its own storage. Supports
FP32/FP16/BF16 tensors of one shape and dtype. The three tensors must not share
memory. Arithmetic follows the reference: every product is rounded to the
tensor dtype before the next addition, and the signed step is added in float32
before the cast back. For FP16/BF16 that rounding is done on the float32 bit
pattern and assumes products inside the normal range of the dtype (no
overflow to infinity; subnormal results differ by less than one float32 ulp
of the smallest normal value). It is an admission example, not a tuned
performance oracle. Run tests/ci/test_example_profile_oracles.py on the target
GPU first. Empty tensors are returned unchanged but do not qualify for timing.

Uses Triton's documented masked load/store pattern:
https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html
"""
import math

import torch
import triton
import triton.language as tl


ADMISSION_STATUS = "unadmitted_example"


@triton.jit
def _adam_update_strided(P, GRAD, EXP_AVG, decay, lr, beta1, beta2, N: tl.constexpr, SHAPE: tl.constexpr,
                         LOGICAL_STRIDES: tl.constexpr, P_STRIDES: tl.constexpr, GRAD_STRIDES: tl.constexpr,
                         EXP_AVG_STRIDES: tl.constexpr, DROP: tl.constexpr, HALF: tl.constexpr,
                         KEEP: tl.constexpr, BLOCK: tl.constexpr):
    linear = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inside = linear < N
    offset_p = tl.full((BLOCK,), 0, tl.int64)
    offset_grad = tl.full((BLOCK,), 0, tl.int64)
    offset_avg = tl.full((BLOCK,), 0, tl.int64)
    for axis in tl.static_range(len(SHAPE)):
        index = (linear // LOGICAL_STRIDES[axis]) % SHAPE[axis]
        offset_p += index * P_STRIDES[axis]
        offset_grad += index * GRAD_STRIDES[axis]
        offset_avg += index * EXP_AVG_STRIDES[axis]
    p = tl.load(P + offset_p, mask=inside, other=0)
    grad = tl.load(GRAD + offset_grad, mask=inside, other=0)
    exp_avg = tl.load(EXP_AVG + offset_avg, mask=inside, other=0)
    # The reference rounds each product to the tensor dtype before the following
    # addition. For FP16/BF16 Triton evaluates a chain of operations in float32
    # and rounds only at the store, even across explicit casts (checked on an
    # H100 with Triton 3.6.0), so each product is rounded here on its float32
    # bit pattern: round-to-nearest-even to the DROP low mantissa bits removed.
    decayed = p.to(tl.float32) * decay
    diff = (exp_avg - grad).to(tl.float32)
    scaled = diff * beta1
    averaged = diff * beta2
    if DROP > 0:
        bits = decayed.to(tl.int32, bitcast=True)
        decayed = ((bits + (HALF + ((bits >> DROP) & 1))) & KEEP).to(tl.float32, bitcast=True)
        bits = scaled.to(tl.int32, bitcast=True)
        scaled = ((bits + (HALF + ((bits >> DROP) & 1))) & KEEP).to(tl.float32, bitcast=True)
        bits = averaged.to(tl.int32, bitcast=True)
        averaged = ((bits + (HALF + ((bits >> DROP) & 1))) & KEEP).to(tl.float32, bitcast=True)
    update = (scaled + grad.to(tl.float32)).to(p.dtype)
    step = tl.where(update > 0, -lr, lr)
    step = tl.where(update != 0, step, 0.0)
    tl.store(P + offset_p, (decayed + step).to(p.dtype), mask=inside)
    tl.store(EXP_AVG + offset_avg, (averaged + grad.to(tl.float32)).to(p.dtype), mask=inside)


def triton_adam_update(p, grad, exp_avg, lr=0.01, wd=0.01, beta1=0.9, beta2=0.999):
    tensors = (p, grad, exp_avg)
    if not all(tensor.is_cuda for tensor in tensors) or len({tensor.device for tensor in tensors}) != 1:
        raise ValueError("adam_update example requires tensors on the same CUDA device")
    if len({tuple(tensor.shape) for tensor in tensors}) != 1 or len({tensor.dtype for tensor in tensors}) != 1:
        raise ValueError("adam_update example requires one shape and dtype for p, grad, and exp_avg")
    if p.dtype not in {torch.float32, torch.float16, torch.bfloat16}:
        raise ValueError("adam_update example supports float32, float16, and bfloat16")
    shape = tuple(p.shape)
    count = p.numel()
    if count:
        logical_strides = tuple(math.prod(shape[index + 1:]) for index in range(len(shape)))
        # float32 mantissa bits that the tensor dtype cannot hold: 13 for FP16, 16 for BF16.
        drop = {torch.float32: 0, torch.float16: 13, torch.bfloat16: 16}[p.dtype]
        _adam_update_strided[(triton.cdiv(count, 256),)](
            p, grad, exp_avg, 1.0 - lr * wd, float(lr), float(beta1), float(beta2), count, shape,
            logical_strides, tuple(p.stride()), tuple(grad.stride()), tuple(exp_avg.stride()),
            drop, (1 << drop >> 1) - 1 if drop else 0, -(1 << drop), 256,
            num_warps=4,
        )
    return p
