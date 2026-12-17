"""UNADMITTED example: row-wise int8 dequantization with explicit input strides.

Contract: x is int8 [R, C], state_x is positive float32 [R]; the result is
float16(x.float() * (state_x[:, None] / 127)). One program handles one block of
columns of one row, so any row width is supported. The input and the row scales
are read through their strides; no host-side copy is made. It is an admission
example, not a tuned performance oracle. Run
tests/ci/test_example_profile_oracles.py on the target GPU first.
"""
import torch
import triton
import triton.language as tl


ADMISSION_STATUS = "unadmitted_example"


@triton.jit
def _dequantize_rowwise_strided(X, STATE, OUT, COLUMNS, X_ROW_STRIDE, X_COLUMN_STRIDE, STATE_STRIDE,
                                BLOCK: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = columns < COLUMNS
    values = tl.load(X + row * X_ROW_STRIDE + columns * X_COLUMN_STRIDE, mask=mask, other=0).to(tl.float32)
    scale = tl.load(STATE + row * STATE_STRIDE).to(tl.float32) / 127.0
    tl.store(OUT + row * COLUMNS + columns, (values * scale).to(tl.float16), mask=mask)


def triton_dequantize_rowwise(x, state_x):
    if not x.is_cuda or not state_x.is_cuda:
        raise ValueError("dequantize_rowwise example requires CUDA tensors")
    if x.dtype != torch.int8 or x.ndim != 2:
        raise ValueError("dequantize_rowwise example expects int8 [rows, columns]")
    if state_x.dtype != torch.float32 or state_x.ndim != 1 or state_x.shape[0] != x.shape[0]:
        raise ValueError("dequantize_rowwise example expects one float32 scale per row")
    rows, columns = x.shape
    out = torch.empty((rows, columns), device=x.device, dtype=torch.float16)
    if not x.numel():
        return out
    block = min(1024, triton.next_power_of_2(columns))
    _dequantize_rowwise_strided[(rows, triton.cdiv(columns, block))](
        x, state_x, out, columns, x.stride(0), x.stride(1), state_x.stride(0), block, num_warps=4,
    )
    return out
