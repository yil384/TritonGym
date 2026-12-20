"""UNADMITTED example: inverse-CDF categorical sampling with explicit input strides.

Supports scores [B,V] in FP32/FP16/BF16 with V from 1 to 16384 and one explicit
uniform draw per row in FP32/FP16/BF16. Scores and draws are read through their
own strides; no host-side copy is made. Each row computes a float32 softmax and
its running sum, sets the last CDF entry to exactly one, and returns the number
of CDF entries that are less than or equal to the draw, which is the index of
the first entry strictly greater than it. The result is int64 [B]. It uses one
program per row and is an admission example, not a tuned performance oracle.
Run tests/ci/test_example_profile_oracles.py on the target GPU first. Empty
batches return empty outputs but do not qualify for timing.

The target has zero tolerance, and a draw that lies within rounding of a CDF
boundary can select a neighbouring index when the running sum is associated
differently from the reference. The public cases are checked on the target GPU.

Reduction and scan primitives follow the Triton language reference:
https://triton-lang.org/main/python-api/triton.language.html
"""
import torch
import triton
import triton.language as tl


ADMISSION_STATUS = "unadmitted_example"
_REAL = {torch.float32, torch.float16, torch.bfloat16}


@triton.jit
def _multinomial_sampling_strided(SCORES, DRAWS, OUT, WIDTH: tl.constexpr, ROW_STRIDE: tl.constexpr,
                                  COLUMN_STRIDE: tl.constexpr, DRAW_STRIDE: tl.constexpr,
                                  BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    inside = columns < WIDTH
    scores = tl.load(SCORES + row * ROW_STRIDE + columns * COLUMN_STRIDE, mask=inside,
                     other=-float("inf")).to(tl.float32)
    weights = tl.exp(scores - tl.max(scores, axis=0))
    probabilities = weights / tl.sum(weights, axis=0)
    cdf = tl.cumsum(probabilities, axis=0)
    cdf = tl.where(columns == WIDTH - 1, 1.0, cdf)
    draw = tl.load(DRAWS + row * DRAW_STRIDE).to(tl.float32)
    passed = inside & (draw >= cdf)
    tl.store(OUT + row, tl.sum(passed.to(tl.int64), axis=0))


def triton_multinomial_sampling(scores, uniform_draws):
    if not scores.is_cuda or not uniform_draws.is_cuda or scores.device != uniform_draws.device:
        raise ValueError("multinomial_sampling example requires tensors on the same CUDA device")
    if scores.dtype not in _REAL or uniform_draws.dtype not in _REAL:
        raise ValueError("multinomial_sampling example supports float32, float16, and bfloat16")
    if scores.ndim != 2 or not scores.shape[1] or tuple(uniform_draws.shape) != tuple(scores.shape[:1]):
        raise ValueError("scores must be [B,V] and uniform_draws [B]")
    batch, width = scores.shape
    if width > 16384:
        raise ValueError("multinomial_sampling example supports widths up to 16384")
    out = torch.empty((batch,), device=scores.device, dtype=torch.int64)
    if not batch:
        return out
    _multinomial_sampling_strided[(batch,)](
        scores, uniform_draws, out, width, scores.stride(0), scores.stride(1), uniform_draws.stride(0),
        triton.next_power_of_2(width), num_warps=4,
    )
    return out
