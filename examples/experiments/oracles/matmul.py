"""UNADMITTED example: 2D strided matrix product, FP32 accumulation, FP16 output.

The conservative IEEE-FP32 dot product deliberately avoids TF32 approximation.
This source supports both transpose flags and noncontiguous storage. It is not
a tuned baseline or a performance claim. Run the real GPU admission tests in
tests/ci/test_example_profile_oracles.py before using it as a denominator.

Uses the documented masked tile/dot primitives, with fixed small tiles:
https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html
https://triton-lang.org/main/python-api/generated/triton.language.dot.html
"""
import torch
import triton
import triton.language as tl


ADMISSION_STATUS = "unadmitted_example"


@triton.jit
def _matmul_ieee(A, B, OUT, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                 A_M: tl.constexpr, A_K: tl.constexpr, B_K: tl.constexpr, B_N: tl.constexpr,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    reduction = tl.arange(0, BLOCK_K)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for chunk in range(tl.cdiv(K, BLOCK_K)):
        k = chunk * BLOCK_K + reduction
        left = tl.load(A + rows[:, None] * A_M + k[None, :] * A_K,
                       mask=(rows[:, None] < M) & (k[None, :] < K), other=0).to(tl.float32)
        right = tl.load(B + k[:, None] * B_K + columns[None, :] * B_N,
                        mask=(k[:, None] < K) & (columns[None, :] < N), other=0).to(tl.float32)
        accumulator = tl.dot(left, right, accumulator, input_precision="ieee")
    tl.store(OUT + rows[:, None] * N + columns[None, :], accumulator.to(tl.float16),
             mask=(rows[:, None] < M) & (columns[None, :] < N))


def triton_matmul(a, b, transpose_a=False, transpose_b=False):
    if not a.is_cuda or not b.is_cuda or a.device != b.device or a.ndim != 2 or b.ndim != 2:
        raise ValueError("matmul example requires two 2D tensors on the same CUDA device")
    if type(transpose_a) is not bool or type(transpose_b) is not bool:
        raise ValueError("transpose flags must be booleans")
    if a.dtype not in {torch.float32, torch.float16, torch.bfloat16} or b.dtype not in {
        torch.float32, torch.float16, torch.bfloat16
    }:
        raise ValueError("matmul example supports float32, float16, and bfloat16 inputs")
    a_shape = tuple(reversed(a.shape)) if transpose_a else tuple(a.shape)
    b_shape = tuple(reversed(b.shape)) if transpose_b else tuple(b.shape)
    a_strides = tuple(reversed(a.stride())) if transpose_a else tuple(a.stride())
    b_strides = tuple(reversed(b.stride())) if transpose_b else tuple(b.stride())
    m, k = a_shape
    k_other, n = b_shape
    if k != k_other:
        raise ValueError("incompatible matrix dimensions")
    out = torch.empty((m, n), device=a.device, dtype=torch.float16)
    if m and n:
        _matmul_ieee[(triton.cdiv(m, 16), triton.cdiv(n, 16))](
            a, b, out, m, n, k, *a_strides, *b_strides, 16, 16, 32, num_warps=4,
        )
    return out
