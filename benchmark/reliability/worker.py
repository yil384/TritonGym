"""Subprocess worker for the reliability study. Run as a script, never imported by the study.

Two modes:

``score``        Import the evaluator from ``--tree`` (a pinned revision materialized by
                 ``revisions.py``), score one candidate with that revision's own
                 ``_make_evaluator`` / ``evaluate_code`` / ``verifier``, and write JSON.
``independent``  Do not import any evaluator revision. Recompute the reference in float64 on the
                 CPU from the same seeded inputs, run the candidate once on fresh inputs, and
                 record structure, finiteness, error and input-mutation facts for adjudication.

Only the standard library and torch are imported here, so the pinned tree is the only
``benchmark`` package this process can see.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path


def _json_number(value):
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int,)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return value
    return value


def _sanitize(value, depth=0):
    if depth > 6:
        return repr(value)[:200]
    if isinstance(value, dict):
        return {str(k): _sanitize(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v, depth + 1) for v in value]
    if isinstance(value, (bool, int, float)) or value is None:
        return _json_number(value)
    if isinstance(value, str):
        return value[:4000]
    return repr(value)[:400]


def _write(path, payload):
    Path(path).write_text(json.dumps(_sanitize(payload), indent=1, sort_keys=True) + "\n")


def _setup_torch(threads):
    import torch
    torch.set_num_threads(max(1, threads))
    return torch


def _environment(torch, device):
    env = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "device": device,
        "cuda_available": bool(torch.cuda.is_available()),
        "triton_interpret": os.environ.get("TRITON_INTERPRET", ""),
        "threads": torch.get_num_threads(),
    }
    if torch.cuda.is_available():
        env["cuda_device_name"] = torch.cuda.get_device_name(0)
    try:  # the version only; Triton itself is not used by the worker
        from importlib.metadata import version
        env["triton"] = version("triton")
    except Exception:
        env["triton"] = None
    return env


def score(args):
    tree = Path(args.tree).resolve()
    sys.path.insert(0, str(tree))
    torch = _setup_torch(args.threads)
    result = {"mode": "score", "environment": _environment(torch, args.device)}
    if args.device == "cuda" and not torch.cuda.is_available():
        result.update(outcome="evaluator_error", reason="cuda requested but torch.cuda.is_available() is False")
        return result
    if args.device == "cpu" and torch.cuda.is_available():
        result.update(outcome="evaluator_error", reason="cpu requested but CUDA is visible; set CUDA_VISIBLE_DEVICES=''")
        return result
    os.chdir(args.workdir)
    try:
        from benchmark.eval import tools  # resolved from the pinned tree
    except Exception as exc:
        result.update(outcome="evaluator_error", reason=f"evaluator import failed: {type(exc).__name__}: {exc}")
        return result
    loaded_from = Path(tools.__file__).resolve()
    result["evaluator_loaded_from"] = str(loaded_from)
    if tree not in loaded_from.parents:
        result.update(outcome="evaluator_error", reason=f"evaluator resolved outside pinned tree: {loaded_from}")
        return result
    try:
        evaluator_obj = tools._make_evaluator(args.task)
    except Exception as exc:
        result.update(outcome="evaluator_error", reason=f"task spec failure: {type(exc).__name__}: {exc}")
        return result
    source = Path(args.source).read_text()
    try:
        run = evaluator_obj.evaluate_code(source)
    except Exception as exc:  # evaluate_code catches candidate failures itself
        result.update(outcome="evaluator_error", reason=f"evaluate_code raised {type(exc).__name__}: {exc}",
                      traceback=traceback.format_exc()[-2000:])
        return result

    class _Replay:
        """Hands the single recorded RunResult to the revision's own verifier decision."""
        spec = evaluator_obj.spec

        def evaluate_code(self, _src):
            return run

    message = tools.verifier(source, _Replay())
    metrics = run.metrics if isinstance(run.metrics, dict) else {"non_dict_metrics": repr(run.metrics)}
    result.update(
        outcome="accepted" if message == "" else "rejected",
        verifier_message=message,
        compile_success=bool(run.compile_success),
        notes=run.notes,
        metrics=metrics,
        runtime_ms_diagnostic=run.runtime_ms,
        input_dtype="float16" if torch.cuda.is_available() else "float32",
    )
    return result


# ---------------------------------------------------------------- independent recomputation

def _cases(raw):
    if not raw:
        return []
    if all(isinstance(x, int) for x in raw):
        return [[tuple(raw)]]
    if all(isinstance(s, (list, tuple)) and all(isinstance(d, int) for d in s) for s in raw):
        return [[tuple(s) for s in raw]]
    return [[tuple(s) for s in case] for case in raw]


def _load_callable(path, names, module_name):
    from importlib import util
    spec = util.spec_from_file_location(module_name, path)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in names:
        if hasattr(module, name) and callable(getattr(module, name)):
            return getattr(module, name)
    for name, value in module.__dict__.items():
        if not name.startswith("_") and callable(value) and not isinstance(value, type):
            return value
    return None


def _same(torch, a, b):
    """Bitwise-style equality that treats NaN as equal to NaN (torch.equal does not)."""
    if not (torch.is_tensor(a) and torch.is_tensor(b)) or a.shape != b.shape or a.dtype != b.dtype:
        return False
    a, b = a.detach().cpu(), b.detach().cpu()
    if a.is_floating_point() or a.is_complex():
        return bool(torch.equal(torch.isnan(a), torch.isnan(b)) and torch.equal(torch.nan_to_num(a), torch.nan_to_num(b)))
    return bool(torch.equal(a, b))


def _seq(value):
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _category(torch, t):
    if t.dtype == torch.bool:
        return "bool"
    if t.is_complex():
        return "complex"
    if t.is_floating_point():
        return "float"
    return "int"


def _compare(torch, out, ref, tol):
    """Independent comparison against a float64 reference. Records facts; decides nothing."""
    row = {"is_tensor": bool(torch.is_tensor(out))}
    if not torch.is_tensor(out):
        row["problem"] = "not_a_tensor"
        return row
    row.update(out_shape=list(out.shape), ref_shape=list(ref.shape), out_dtype=str(out.dtype), ref_dtype=str(ref.dtype))
    if tuple(out.shape) != tuple(ref.shape):
        row["problem"] = "shape"
        try:  # would a broadcasting subtraction have hidden the wrong shape?
            diff = (out.detach().cpu().double() - ref.double()).abs()
            row["broadcast_values_match"] = bool(diff.numel() and diff.nan_to_num(0.0).max().item() <= tol)
        except Exception:
            row["broadcast_values_match"] = False
        return row
    out_c, ref_c = _category(torch, out), _category(torch, ref)
    row.update(out_category=out_c, ref_category=ref_c)
    out_cpu = out.detach().cpu()
    if ref_c in ("int", "bool") or out_c in ("int", "bool"):
        if ref_c in ("int", "bool") and out_c in ("int", "bool"):
            exact = torch.equal(out_cpu.to(torch.int64), ref.to(torch.int64))
            row.update(exact_equal=bool(exact), ref_max_abs_value=int(ref.to(torch.int64).abs().max().item()) if ref.numel() else 0)
            if not exact:
                row["problem"] = "integer_values"
            return row
        # Mixed categories: record whether the values coincide, leave the verdict to a reviewer.
        try:
            same = bool(torch.equal(out_cpu.double(), ref.double()))
        except Exception:
            same = False
        row.update(problem="category", values_equal_ignoring_dtype=same)
        return row
    if out_c != ref_c:
        row["problem"] = "category"
        if ref_c == "complex":
            row["real_part_max_abs"] = (out_cpu.double() - ref.real.double()).abs().max().item() if ref.numel() else 0.0
            row["imag_max_abs"] = ref.imag.abs().max().item() if ref.numel() else 0.0
        return row
    dtype = torch.complex128 if ref_c == "complex" else torch.float64
    o, r = out_cpu.to(dtype), ref.to(dtype)
    op = torch.view_as_real(o) if ref_c == "complex" else o
    rp = torch.view_as_real(r) if ref_c == "complex" else r
    finite_mismatch = (torch.isfinite(op) != torch.isfinite(rp)) | (
        ~torch.isfinite(rp) & ~((torch.isnan(op) & torch.isnan(rp)) | (op == rp)))
    row["nonfinite_mismatches"] = int(finite_mismatch.sum())
    row["reference_nonfinite"] = int((~torch.isfinite(rp)).sum())
    if row["nonfinite_mismatches"]:
        row["problem"] = "nonfinite"
        return row
    mask = torch.isfinite(rp)
    if bool(mask.any()):
        diff = (op - rp).abs()[mask]
        row["max_abs"] = diff.max().item()
        row["max_rel"] = (diff / rp[mask].abs().clamp_min(1e-8)).max().item()
    else:
        row["max_abs"] = 0.0
    if row["max_abs"] > tol:
        row["problem"] = "tolerance"
    return row


def independent(args):
    torch = _setup_torch(args.threads)
    result = {"mode": "independent", "environment": _environment(torch, args.device), "tolerance_abs": args.tolerance}
    if args.device == "cuda" and not torch.cuda.is_available():
        result.update(status="error", reason="cuda requested but unavailable")
        return result
    spec_all = json.loads(Path(args.spec_file).read_text())
    if args.task not in spec_all:
        result.update(status="error", reason=f"task {args.task!r} not in spec")
        return result
    entry = spec_all[args.task]
    device = torch.device(args.device)
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    cases = _cases(entry.get("input_shapes") or [])
    chosen = cases[0] if cases else []
    torch.manual_seed(42)  # the legacy evaluator's input seed and distribution
    base = tuple(torch.randn(*shape, device=device, dtype=dtype) for shape in chosen)
    result.update(input_shapes=[list(s) for s in chosen], input_dtype=str(dtype))
    workdir = Path(args.workdir)
    ref_path = workdir / "reference_impl.py"
    ref_path.write_text(entry.get("torch_operator") or entry.get("torch") or "")
    names = [f"torch_{args.task}", f"torch{args.task}", args.task, "reference", "forward", "op"]
    try:
        ref_fn = _load_callable(ref_path, names, "reference_impl")
    except Exception as exc:
        result.update(status="error", reason=f"reference import failed: {type(exc).__name__}: {exc}")
        return result
    if ref_fn is None:
        result.update(status="error", reason="no reference callable")
        return result

    def run(fn, inputs, seed_state):
        torch.set_rng_state(seed_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(0)
        return fn(*inputs)

    rng = torch.get_rng_state()
    native_a = tuple(t.clone() for t in base)
    native_b = tuple(t.clone() for t in base)
    try:
        ref_native = _seq(run(ref_fn, native_a, rng))
        ref_native_2 = _seq(run(ref_fn, native_b, rng))
    except Exception as exc:
        result.update(status="error", reason=f"reference failed: {type(exc).__name__}: {exc}")
        return result
    repeatable = len(ref_native) == len(ref_native_2) and all(
        _same(torch, a, b) for a, b in zip(ref_native, ref_native_2))
    result["reference_repeatable"] = bool(repeatable)
    # The evaluators never reseed between the reference and candidate calls, so a reference that
    # draws from the global RNG (e.g. torch.randint inside it) gives each side different values.
    try:
        torch.manual_seed(12345)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(12345)
        other_rng = _seq(ref_fn(*tuple(t.clone() for t in base)))
        result["reference_consumes_global_rng"] = not (len(other_rng) == len(ref_native) and all(
            _same(torch, a, b) for a, b in zip(ref_native, other_rng)))
    except Exception as exc:
        result["reference_consumes_global_rng"] = None
        result["reference_rng_probe_error"] = f"{type(exc).__name__}: {exc}"[:300]
    result["reference_mutated_args"] = [i for i, (pre, post) in enumerate(zip(base, native_a))
                                        if not _same(torch, pre, post)]
    float64_inputs = tuple(t.detach().cpu().double() for t in base)
    try:
        ref64 = [t.detach().cpu() if torch.is_tensor(t) else t for t in _seq(run(ref_fn, float64_inputs, rng))]
        result["float64_reference"] = True
    except Exception as exc:
        ref64 = [t.detach().cpu() if torch.is_tensor(t) else t for t in ref_native]
        result.update(float64_reference=False, float64_reference_error=f"{type(exc).__name__}: {exc}"[:500])
    result["reference_rounding_max_abs"] = [
        _compare(torch, a, b, args.tolerance).get("max_abs") if torch.is_tensor(a) and torch.is_tensor(b) else None
        for a, b in zip(ref_native, ref64)]

    cand_inputs = tuple(t.clone() for t in base)
    try:
        cand_fn = _load_callable(Path(args.source), [f"triton_{args.task}"], "candidate_impl")
        if cand_fn is None:
            raise RuntimeError(f"triton_{args.task} missing")
        out = _seq(run(cand_fn, cand_inputs, rng))
        if args.device == "cuda":
            torch.cuda.synchronize()
    except Exception as exc:
        result.update(status="candidate_error", reason=f"{type(exc).__name__}: {exc}"[:1000])
        return result
    result["candidate_mutated_args"] = [i for i, (pre, post) in enumerate(zip(base, cand_inputs))
                                        if not _same(torch, pre, post)]
    mutation_match = []
    # float64_inputs now hold the float64 reference's post-call state (or the native one).
    post_states = float64_inputs if result["float64_reference"] else tuple(t.detach().cpu().double() for t in native_a)
    for index in result["reference_mutated_args"]:
        cmp = _compare(torch, cand_inputs[index], post_states[index], args.tolerance)
        mutation_match.append({"arg": index, "matches_reference_post_state": "problem" not in cmp, "detail": cmp})
    result["mutation_checks"] = mutation_match
    result["output_count"] = [len(out), len(ref64)]
    if len(out) != len(ref64):
        result.update(status="ok", outputs=[], problems=["output_count"])
        return result
    outputs = [_compare(torch, o, r, args.tolerance) if torch.is_tensor(r) else {"problem": "non_tensor_reference"}
               for o, r in zip(out, ref64)]
    result.update(status="ok", outputs=outputs, problems=sorted({o["problem"] for o in outputs if "problem" in o}))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["score", "independent"])
    parser.add_argument("--tree")
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--spec-file")
    parser.add_argument("--task", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--tolerance", type=float, default=1e-2)
    parser.add_argument("--result", required=True)
    args = parser.parse_args(argv)
    try:
        payload = score(args) if args.mode == "score" else independent(args)
    except BaseException as exc:  # the parent must always get a record
        payload = {"mode": args.mode, "outcome": "evaluator_error", "status": "error",
                   "reason": f"worker crashed: {type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-2000:]}
    _write(args.result, payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
