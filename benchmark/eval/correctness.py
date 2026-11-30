"""Shared output comparison for the benchmark evaluator.

Used by both the agent-facing tools (``benchmark/eval/tools.py``) and the scoring command
(``benchmark/cli.py``) so that feedback and final scores apply the same rule.
"""
from __future__ import annotations

from typing import Any, Dict

import torch

TOLERANCE = 1e-2
_INTEGER_DTYPES = {
    getattr(torch, name) for name in
    ("uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64")
    if hasattr(torch, name)
}


def _mismatch(reason: str) -> Dict[str, Any]:
    return {"max_abs": float("inf"), "max_rel": float("inf"), "mismatch": reason}


def compare_outputs(out: Any, ref: torch.Tensor) -> Dict[str, Any]:
    """Compare one generated output with one reference output.

    Returns ``max_abs`` and ``max_rel``. When the output cannot be a correct answer whatever
    the tolerance (a different shape or numeric category, an inexact integer/boolean
    answer, or a different non-finite pattern), both are infinity and ``mismatch``
    explains why. Floating precision may differ; integer and boolean values are exact.
    """
    if not torch.is_tensor(out):
        return _mismatch(f"expected a tensor, got {type(out).__name__}")
    # Subtraction broadcasts, so shapes must be compared before any arithmetic.
    if tuple(out.shape) != tuple(ref.shape):
        return _mismatch(f"output shape {tuple(out.shape)} differs from reference shape {tuple(ref.shape)}")
    with torch.no_grad():
        if ref.dtype == torch.bool:
            if out.dtype != torch.bool:
                return _mismatch("a boolean reference requires a boolean output")
            return ({"max_abs": 0.0, "max_rel": 0.0} if torch.equal(out, ref)
                    else _mismatch("boolean outputs require exact equality"))
        if ref.dtype in _INTEGER_DTYPES:
            if out.dtype not in _INTEGER_DTYPES:
                return _mismatch("an integer reference requires an integer output")
            # Never pass integers through float64: adjacent int64 values above
            # 2**53 collapse. Integer casts preserve equality, including uint64
            # bit patterns, as long as a signed/unsigned pair cannot alias -1.
            out_int, ref_int = out.to(torch.int64), ref.to(torch.int64)
            out_unsigned64 = out.dtype == getattr(torch, "uint64", None)
            ref_unsigned64 = ref.dtype == getattr(torch, "uint64", None)
            if out_unsigned64 != ref_unsigned64:
                signed = ref_int if out_unsigned64 else out_int
                if bool((signed < 0).any()):
                    return _mismatch("negative integers cannot equal unsigned integers")
            return ({"max_abs": 0.0, "max_rel": 0.0} if torch.equal(out_int, ref_int)
                    else _mismatch("integer outputs require exact equality"))
        if out.is_complex() != ref.is_complex():
            return _mismatch("output and reference must have the same complex/real category")
        if not ref.is_complex() and not (out.is_floating_point() and ref.is_floating_point()):
            return _mismatch("a floating-point reference requires a floating-point output")
        dtype = torch.complex128 if ref.is_complex() else torch.float64
        out64, ref64 = out.to(dtype), ref.to(dtype)
        # A complex tensor's isfinite/isnan combines both components. Compare
        # components separately so a matching NaN cannot hide a wrong finite
        # imaginary component, or a NaN in the other component.
        out_parts = torch.view_as_real(out64.resolve_conj()) if ref.is_complex() else out64
        ref_parts = torch.view_as_real(ref64.resolve_conj()) if ref.is_complex() else ref64
        ref_finite = torch.isfinite(ref_parts)
        # A non-finite value is only acceptable where the reference has the same one.
        same_nonfinite = (torch.isnan(out_parts) & torch.isnan(ref_parts)) | (out_parts == ref_parts)
        bad = (torch.isfinite(out_parts) != ref_finite) | (~ref_finite & ~same_nonfinite)
        if bool(bad.any()):
            return _mismatch(
                f"{int(bad.sum())} of {bad.numel()} values are NaN or infinity where the reference "
                "is not, or the reverse"
            )
        if not bool(ref_finite.any()):
            return {"max_abs": 0.0, "max_rel": 0.0}
        if ref.is_complex():
            # Matching non-finite components contribute no error; finite
            # components at those same positions must still be compared.
            clean_out = torch.view_as_complex(torch.where(ref_finite, out_parts, 0.0))
            clean_ref = torch.view_as_complex(torch.where(ref_finite, ref_parts, 0.0))
            diff = (clean_out - clean_ref).abs()
            rel = diff / clean_ref.abs().clamp_min(1e-8)
        else:
            diff = (out64 - ref64).abs()[ref_finite]
            rel = diff / ref64[ref_finite].abs().clamp_min(1e-8)
        return {"max_abs": diff.max().item(), "max_rel": rel.max().item()}


def mismatch_reason(metrics: Dict[str, Any]) -> str:
    """Return the first ``mismatch`` reason in single- or multi-output metrics, or ''."""
    if metrics.get("mismatch"):
        return str(metrics["mismatch"])
    for index, per_output in enumerate(metrics.get("per_output") or []):
        if isinstance(per_output, dict) and per_output.get("mismatch"):
            return f"output {index}: {per_output['mismatch']}"
    return ""
