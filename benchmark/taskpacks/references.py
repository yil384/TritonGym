"""Deterministic, device-portable references for the 2.0 development pilot.

These functions define the *pilot* contracts. They do not replace the legacy
Standard dataset. In particular, ``per_block_int8`` returns all four outputs,
and ``adam_update`` requires both mutated inputs to be observed by the checker.
There are no hidden inputs or random draws inside a reference function.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def torch_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise addition of same-shaped tensors, preserving the input dtype."""
    return a + b


def torch_log_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Log-softmax along ``dim``, preserving shape and dtype."""
    return F.log_softmax(x, dim=dim)


def torch_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    transpose_a: bool = False,
    transpose_b: bool = False,
) -> torch.Tensor:
    """Matrix product with the legacy task's explicit float16 output contract."""
    if transpose_a:
        a = a.transpose(-2, -1)
    if transpose_b:
        b = b.transpose(-2, -1)
    # The pilot specifies float32 accumulation and a single output cast. This
    # also avoids CPU support differences for low-precision matmul inputs.
    return (a.float() @ b.float()).to(torch.float16)


def torch_dropout(x: torch.Tensor, x_keep: torch.Tensor, p: float = 0.5) -> torch.Tensor:
    """Apply an explicit Boolean/0-or-1 keep mask; no RNG is used internally."""
    if not 0.0 <= p < 1.0:
        raise ValueError("p must satisfy 0 <= p < 1")
    return torch.where(x_keep == 1, x / (1.0 - p), torch.zeros_like(x))


def torch_dequantize_rowwise(x: torch.Tensor, state_x: torch.Tensor) -> torch.Tensor:
    """Dequantize int8 [rows, cols] with positive float32 row scales to fp16."""
    return (x.float() * (state_x.float().reshape(-1, 1) / 127.0)).to(torch.float16)


def torch_adam_update(
    p: torch.Tensor,
    grad: torch.Tensor,
    exp_avg: torch.Tensor,
    lr: float = 0.01,
    wd: float = 0.01,
    beta1: float = 0.9,
    beta2: float = 0.999,
) -> torch.Tensor:
    """Preserve the legacy-named sign update; this is not conventional Adam.

    Mutate ``p`` and ``exp_avg`` and return ``p``. Both mutations are observable
    task outputs. ``grad`` must remain unchanged.
    """
    p.mul_(1.0 - lr * wd)
    diff = exp_avg - grad
    update = diff * beta1 + grad
    can_update = (update != 0).to(p.dtype)
    update_sign = torch.where(update > 0, -lr, lr)
    p.add_(update_sign * can_update)
    exp_avg.copy_(diff * beta2 + grad)
    return p


def _quantize_blocks(x: torch.Tensor, block_size: int, multiplier: float):
    """Quantize independent sequence blocks, with round-half-away-from-zero."""
    if block_size <= 0:
        raise ValueError("block sizes must be positive")
    batch, length, width = x.shape
    quantized = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty(
        (batch, (length + block_size - 1) // block_size, 1),
        dtype=torch.float32,
        device=x.device,
    )
    for start in range(0, length, block_size):
        values = x[:, start : start + block_size, :].float() * multiplier
        scale = values.abs().amax(dim=(1, 2), keepdim=True) / 127.0
        # A zero block has scale 0 and quantized values 0. Avoid 0/0 without
        # changing the scale that the task returns.
        divisor = torch.where(scale == 0, torch.ones_like(scale), scale)
        normalized = values / divisor
        rounded = torch.trunc(normalized + 0.5 * torch.sign(normalized))
        quantized[:, start : start + block_size, :] = rounded.clamp(-127, 127).to(torch.int8)
        scales[:, start // block_size, :] = scale.reshape(batch, 1)
    return quantized, scales


def torch_per_block_int8(
    q: torch.Tensor, k: torch.Tensor, BLKQ: int = 128, BLKK: int = 64
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(q_int8, q_scale, k_int8, k_scale)`` for [B, L, C] inputs.

    Q is scaled by ``C**-0.5 * log2(e)`` before quantization, as in the legacy
    reference; K is not. Q and K may have different sequence lengths. Tail and
    all-zero blocks are defined. The integer outputs must compare exactly.
    """
    if q.ndim != 3 or k.ndim != 3 or q.shape[0] != k.shape[0] or q.shape[2] != k.shape[2]:
        raise ValueError("q and k must be [B, L, C] with matching B and C")
    q_int8, q_scale = _quantize_blocks(q, BLKQ, q.shape[-1] ** -0.5 * math.log2(math.e))
    k_int8, k_scale = _quantize_blocks(k, BLKK, 1.0)
    return q_int8, q_scale, k_int8, k_scale


def torch_fused_bias_gelu(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Add a last-axis bias in fp32, apply exact-erf GELU, cast to x.dtype."""
    if bias.ndim != 1 or bias.numel() != x.shape[-1]:
        raise ValueError("bias must be a vector matching x's last dimension")
    return F.gelu(x.float() + bias.float(), approximate="none").to(x.dtype)


def torch_masked_softmax(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Last-axis softmax over Boolean kept entries; all-masked rows are zero."""
    if keep.dtype != torch.bool or keep.shape != x.shape:
        raise ValueError("keep must be a Boolean tensor with the same shape as x")
    values = x.float().masked_fill(~keep, -torch.inf)
    has_values = keep.any(dim=-1, keepdim=True)
    maximum = values.amax(dim=-1, keepdim=True)
    maximum = torch.where(has_values, maximum, torch.zeros_like(maximum))
    weights = torch.exp(values - maximum)
    denominator = weights.sum(dim=-1, keepdim=True)
    denominator = torch.where(has_values, denominator, torch.ones_like(denominator))
    return (weights / denominator).to(x.dtype)


def torch_segmented_sum(
    values: torch.Tensor, segment_ids: torch.Tensor, num_segments: int
) -> torch.Tensor:
    """Sum [N, D] rows into [num_segments, D]; absent segments produce zeros.

    Segment IDs are explicit int32/int64 inputs in [0, num_segments). The
    reference uses fixed per-segment reductions rather than atomic scatter,
    and float32 accumulation before casting to the input value dtype.
    """
    if values.ndim != 2 or segment_ids.shape != (values.shape[0],):
        raise ValueError("values must be [N, D] and segment_ids must be [N]")
    if segment_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("segment_ids must be int32 or int64")
    if num_segments <= 0 or bool(((segment_ids < 0) | (segment_ids >= num_segments)).any()):
        raise ValueError("segment_ids must be in [0, num_segments)")
    return torch.stack(
        [values[segment_ids == index].float().sum(dim=0) for index in range(num_segments)]
    ).to(values.dtype)
