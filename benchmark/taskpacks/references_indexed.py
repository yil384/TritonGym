"""Deterministic indexed references for the versioned repair task pack.

Random choices are explicit tensor arguments. These signatures and observable
outputs deliberately repair the old wrappers; they do not silently change the
legacy dataset. Every function preserves its inputs and performs no RNG calls.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _indices(value: torch.Tensor, name: str) -> None:
    if value.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must be int32 or int64")


def _real(value: torch.Tensor, name: str) -> None:
    if not value.is_floating_point() or not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must contain finite real floating-point values")


def _same_device(*values: torch.Tensor) -> None:
    if len({value.device for value in values}) != 1:
        raise ValueError("all tensor arguments must be on the same device")


def torch_cache_transform(
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    lengths: torch.Tensor,
    is_prompts: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather rotary caches with explicit sequence lengths; return both caches.

    Caches are same-shaped/dtyped [max_length, width] floating tensors. Lengths
    are a nonempty int32/int64 vector in [1, max_length]. Prompt mode concatenates
    cache[:length] for each sequence; decode mode gathers cache[length - 1].
    Unlike the legacy decode wrapper, both cosine and sine outputs are observed.
    """
    _real(cos_cache, "cos_cache")
    _real(sin_cache, "sin_cache")
    _indices(lengths, "lengths")
    _same_device(cos_cache, sin_cache, lengths)
    if cos_cache.ndim != 2 or cos_cache.shape != sin_cache.shape or cos_cache.dtype != sin_cache.dtype:
        raise ValueError("cosine/sine caches must have the same [max_length, width] shape and dtype")
    if not cos_cache.shape[0] or not cos_cache.shape[1] or lengths.ndim != 1 or not lengths.numel():
        raise ValueError("caches and the one-dimensional length vector must be nonempty")
    if bool(((lengths < 1) | (lengths > cos_cache.shape[0])).any()):
        raise ValueError("lengths must lie in [1, max_length]")
    if is_prompts:
        positions = torch.cat([
            torch.arange(int(length), device=lengths.device)
            for length in lengths.tolist()
        ])
    else:
        positions = lengths.long() - 1
    return cos_cache.index_select(0, positions), sin_cache.index_select(0, positions)


def torch_embedding(
    weight: torch.Tensor, input_ids: torch.Tensor, vocab_start: int = 0
) -> torch.Tensor:
    """Gather a local vocabulary shard, zeroing IDs outside its declared range.

    ``weight`` is [vocab_rows, width]; ``input_ids`` is an int32/int64 tensor.
    Valid global IDs are [vocab_start, vocab_start + vocab_rows). The output
    shape is ``input_ids.shape + (width,)`` and its dtype matches ``weight``.
    """
    _real(weight, "weight")
    _indices(input_ids, "input_ids")
    _same_device(weight, input_ids)
    if weight.ndim != 2 or not weight.shape[0] or not weight.shape[1] or type(vocab_start) is not int:
        raise ValueError("weight must be a nonempty matrix and vocab_start an integer")
    flat = input_ids.reshape(-1).long()
    valid = (flat >= vocab_start) & (flat < vocab_start + weight.shape[0])
    out = torch.zeros((flat.numel(), weight.shape[1]), device=weight.device, dtype=weight.dtype)
    out[valid] = weight.index_select(0, flat[valid] - vocab_start)
    return out.reshape(*input_ids.shape, weight.shape[1])


def _validate_labels(logits: torch.Tensor, labels: torch.Tensor, ignored_index: int) -> torch.Tensor:
    _real(logits, "logits")
    _indices(labels, "labels")
    _same_device(logits, labels)
    if logits.ndim != 2 or not logits.shape[1] or labels.shape != logits.shape[:1]:
        raise ValueError("logits must be [rows, classes] and labels [rows]")
    if type(ignored_index) is not int:
        raise ValueError("ignored_index must be an integer")
    valid = labels != ignored_index
    if bool((valid & ((labels < 0) | (labels >= logits.shape[1]))).any()):
        raise ValueError("non-ignored labels must index a class")
    return valid


def torch_cross_entropy_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    label_smoothing: float = 0.0,
    lse_square_scale: float = 0.0,
    ignored_index: int = -100,
) -> torch.Tensor:
    """Per-row FP32 cross entropy with explicit labels, smoothing, and LSE loss.

    Return [rows] float32. Ignored rows are zero, including an all-ignored batch.
    Smoothing mixes the target class with a uniform distribution over classes.
    LSE regularization adds ``lse_square_scale * logsumexp(logits)**2`` only
    to non-ignored rows. Inputs are never changed.
    """
    valid = _validate_labels(logits, labels, ignored_index)
    if not math.isfinite(label_smoothing) or not 0 <= label_smoothing <= 1:
        raise ValueError("label_smoothing must be in [0, 1]")
    if not math.isfinite(lse_square_scale) or lse_square_scale < 0:
        raise ValueError("lse_square_scale must be finite and nonnegative")
    values = logits.float()
    log_probs = F.log_softmax(values, dim=-1)
    safe_labels = torch.where(valid, labels, torch.zeros_like(labels)).long()
    nll = -log_probs.gather(1, safe_labels[:, None]).squeeze(1)
    # Do not evaluate an unused smoothing term: finite extreme logits can
    # produce an infinite alternate-class log loss, and 0 * inf is NaN.
    if label_smoothing == 0.0:
        losses = nll
    elif label_smoothing == 1.0:
        losses = -log_probs.mean(dim=1)
    else:
        uniform = -log_probs.mean(dim=1)
        losses = (1.0 - label_smoothing) * nll + label_smoothing * uniform
    if lse_square_scale:
        losses = losses + lse_square_scale * torch.logsumexp(values, dim=1).square()
    return torch.where(valid, losses, torch.zeros_like(losses))


def torch_fast_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    logit_softcapping: float = 0.0,
    logit_scaling: float = 0.0,
    n_items: float | None = None,
    ignored_index: int = -100,
) -> torch.Tensor:
    """Scalar FP32 mean CE for [batch, sequence, classes] and explicit labels.

    A nonzero scaling factor is applied before positive softcapping. Zero
    disables either option. By default divide by the number of non-ignored
    labels; return scalar zero if that number is zero. A supplied ``n_items``
    must be finite and positive and replaces the default denominator.
    """
    _real(logits, "logits")
    if logits.ndim != 3 or not logits.shape[-1] or labels.shape != logits.shape[:2]:
        raise ValueError("logits must be [batch, sequence, classes] and labels [batch, sequence]")
    if not math.isfinite(logit_scaling):
        raise ValueError("logit_scaling must be finite")
    if not math.isfinite(logit_softcapping) or logit_softcapping < 0:
        raise ValueError("logit_softcapping must be finite and nonnegative")
    if n_items is not None and (not math.isfinite(n_items) or n_items <= 0):
        raise ValueError("n_items must be finite and positive when supplied")
    values = logits.float().reshape(-1, logits.shape[-1])
    if logit_scaling:
        values = values * logit_scaling
    if logit_softcapping:
        values = logit_softcapping * torch.tanh(values / logit_softcapping)
    labels_flat = labels.reshape(-1)
    losses = torch_cross_entropy_loss(values, labels_flat, ignored_index=ignored_index)
    denominator = float(n_items) if n_items is not None else int((labels_flat != ignored_index).sum())
    if denominator == 0:
        return torch.zeros((), dtype=torch.float32, device=logits.device)
    return losses.sum() / denominator


def torch_token_attn_llama2(
    q: torch.Tensor, k: torch.Tensor, locations: torch.Tensor, lengths: torch.Tensor
) -> torch.Tensor:
    """Indexed token-wise Q/K dots with explicit locations and valid lengths.

    q is [B,H,S,D], k is [B,H,T,D], locations is integer [B,T], and lengths
    is integer [B] in [0,min(S,T)]. For valid n, key index is
    locations[b,T-lengths[b]+n]; output[b,h,n] is dot(q[b,h,n], key)/sqrt(D).
    The [B,H,S] result has q's dtype; remaining positions are zero. Accumulation
    is FP32. This is the indexed-dot task, not full softmax attention.
    """
    _real(q, "q")
    _real(k, "k")
    _indices(locations, "locations")
    _indices(lengths, "lengths")
    _same_device(q, k, locations, lengths)
    if q.ndim != 4 or k.ndim != 4 or q.shape[:2] != k.shape[:2] or q.shape[-1] != k.shape[-1] or q.dtype != k.dtype:
        raise ValueError("q/k must have matching batch, heads, width, and dtype")
    batch, heads, sequence, width = q.shape
    capacity = k.shape[2]
    if not width or not capacity or locations.shape != (batch, capacity) or lengths.shape != (batch,):
        raise ValueError("invalid location/length shapes or empty key dimensions")
    if bool(((locations < 0) | (locations >= capacity)).any()):
        raise ValueError("locations must index keys")
    if bool(((lengths < 0) | (lengths > min(sequence, capacity))).any()):
        raise ValueError("lengths must lie in [0, min(S, T)]")
    out = torch.zeros((batch, heads, sequence), device=q.device, dtype=q.dtype)
    for batch_index, length in enumerate(lengths.tolist()):
        length = int(length)
        if length:
            selected = locations[batch_index, capacity - length :].long()
            keys = k[batch_index].index_select(1, selected).float()
            dots = (q[batch_index, :, :length, :].float() * keys).sum(dim=-1)
            out[batch_index, :, :length] = (dots / math.sqrt(width)).to(q.dtype)
    return out


def torch_multinomial_sampling(scores: torch.Tensor, uniform_draws: torch.Tensor) -> torch.Tensor:
    """Categorical sample from logits using one explicit uniform draw per row.

    scores is finite real [B,V], uniform_draws is finite real [B] in [0,1).
    FP32 softmax and cumulative sum define the CDF; its last entry is exactly
    one. Choose the first CDF entry strictly greater than the draw and return
    int64 [B]. Independent uniform inputs preserve categorical sampling while
    keeping each fixed-input correctness target deterministic.
    """
    _real(scores, "scores")
    _real(uniform_draws, "uniform_draws")
    _same_device(scores, uniform_draws)
    if scores.ndim != 2 or not scores.shape[1] or uniform_draws.shape != scores.shape[:1]:
        raise ValueError("scores must be [B,V] and uniform_draws [B]")
    if bool(((uniform_draws < 0) | (uniform_draws >= 1)).any()):
        raise ValueError("uniform_draws must lie in [0,1)")
    probabilities = F.softmax(scores.float(), dim=-1)
    cdf = probabilities.cumsum(dim=-1)
    cdf[:, -1] = 1.0
    return (uniform_draws[:, None] >= cdf).sum(dim=-1).to(torch.int64)
