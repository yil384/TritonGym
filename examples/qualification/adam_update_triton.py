"""QUALIFICATION PROBE (stateful, correct): in-place Triton `adam_update`.

Implements the development pack's legacy sign-update reference: mutates `p`
and `exp_avg`, leaves `grad` unchanged, and returns `p`. Intermediate values are
rounded to the storage dtype after each reference operation, matching PyTorch's
per-operation rounding for float16/bfloat16. Arbitrary input strides are used
directly; no Torch copy or arithmetic runs in the wrapper.

Used only by scripts/qualify_gpu.py as a stateful probe. It is neither an
admitted oracle nor a performance baseline.
"""
import math

import triton
import triton.language as tl


@triton.jit
def _probe_adam(P, G, E, N: tl.constexpr, SHAPE: tl.constexpr, LOGICAL: tl.constexpr,
                P_STRIDES: tl.constexpr, G_STRIDES: tl.constexpr, E_STRIDES: tl.constexpr,
                decay, lr, beta1, beta2, BLOCK: tl.constexpr):
    linear = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = linear < N
    offset_p = tl.full((BLOCK,), 0, tl.int64)
    offset_g = tl.full((BLOCK,), 0, tl.int64)
    offset_e = tl.full((BLOCK,), 0, tl.int64)
    for axis in tl.static_range(len(SHAPE)):
        index = (linear // LOGICAL[axis]) % SHAPE[axis]
        offset_p += index * P_STRIDES[axis]
        offset_g += index * G_STRIDES[axis]
        offset_e += index * E_STRIDES[axis]
    dtype = P.dtype.element_ty
    p = tl.load(P + offset_p, mask=mask, other=0).to(tl.float32)
    g = tl.load(G + offset_g, mask=mask, other=0).to(tl.float32)
    e = tl.load(E + offset_e, mask=mask, other=0).to(tl.float32)
    decayed = (p * decay).to(dtype).to(tl.float32)
    diff = (e - g).to(dtype).to(tl.float32)
    update = ((diff * beta1).to(dtype).to(tl.float32) + g).to(dtype).to(tl.float32)
    step = tl.where(update > 0, -lr, lr)
    step = tl.where(update != 0, step, 0.0)
    new_p = (decayed + step).to(dtype)
    new_e = ((diff * beta2).to(dtype).to(tl.float32) + g).to(dtype)
    tl.store(P + offset_p, new_p, mask=mask)
    tl.store(E + offset_e, new_e, mask=mask)


def triton_adam_update(p, grad, exp_avg, lr=0.01, wd=0.01, beta1=0.9, beta2=0.999):
    shape = tuple(p.shape)
    count = p.numel()
    if count:
        logical = tuple(math.prod(shape[index + 1:]) for index in range(len(shape)))
        _probe_adam[(triton.cdiv(count, 256),)](
            p, grad, exp_avg, count, shape, logical, tuple(p.stride()), tuple(grad.stride()),
            tuple(exp_avg.stride()), 1.0 - lr * wd, lr, beta1, beta2, 256)
    return p
