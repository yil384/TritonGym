#!/usr/bin/env python3
"""Audit legacy reference/input health without running a model or changing scores.

Every operator gets a report row. Each executable probe has its own subprocess,
fresh reference/candidate inputs, a time limit, and a bounded input allocation.
The legacy random input distribution is deliberately retained: this diagnoses
the published setup rather than silently repairing its semantics.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from collections import Counter


ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "standard": "benchmark/data_v2/benchmark.json",
    "ood": "benchmark/data_ood_v2/benchmark.json",
    "dsl": "benchmark/data_dsl_v2/benchmark.json",
}
AUDIT_VERSION = "reference-health-v1"
PASS_STATUS = "reference_ok"


def first_case(raw):
    """Match GenericEvaluator's supported shape encodings, selecting case zero."""
    if not raw:
        return []
    if all(isinstance(x, int) for x in raw):
        return [raw]
    if all(isinstance(s, (list, tuple)) and all(isinstance(d, int) for d in s) for s in raw):
        return list(raw)
    return raw[0]


def input_elements(shapes):
    total = 0
    for shape in shapes:
        if not isinstance(shape, (list, tuple)) or any(
            not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in shape
        ):
            raise ValueError(f"invalid input shape: {shape!r}")
        total += math.prod(shape)
    return total


def source_warnings(source):
    """These are review hints, never proof that an operator is invalid."""
    warnings = []
    if any(token in source for token in ("torch.rand", ".uniform_(", ".normal_(", "torch.multinomial")):
        warnings.append("reference_contains_random_sampling")
    if any(token in source for token in ("index", "indices", "mask", "prob", "int8", "int32", "int64")):
        warnings.append("inspect_input_domains_for_indices_masks_or_quantization")
    return warnings


def _torch_equal(a, b, torch):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if torch.equal(a, b):
        return True
    if a.is_floating_point() or a.is_complex():
        return bool(((a == b) | (torch.isnan(a) & torch.isnan(b))).all())
    return False


def _outputs(value, torch):
    values = list(value) if isinstance(value, (tuple, list)) else [value]
    if not values or any(not torch.is_tensor(v) for v in values):
        raise TypeError("legacy evaluator requires a tensor or a nonempty flat list/tuple of tensors")
    return [v.detach().clone() for v in values]


def probe_reference(request):
    """Called only in a disposable worker (also directly by focused CPU tests)."""
    import torch

    torch.set_num_threads(1)
    device = request["device"]
    if device == "cuda" and not torch.cuda.is_available():
        return {"status": "skipped_device", "reason": "CUDA is not available"}
    if device == "cpu" and request.get("max_memory_mb", 0):
        try:
            import resource
            budget = request["max_memory_mb"] * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (budget, budget))
        except (ImportError, AttributeError, ValueError, OSError):
            pass
    namespace = {"__name__": "_benchmark_health_reference"}
    try:
        exec(compile(request["source"], "<benchmark_reference>", "exec"), namespace)
    except Exception as exc:
        return {"status": "reference_error", "phase": "import", "reason": f"{type(exc).__name__}: {exc}"[:2000]}
    fn = namespace.get("torch_" + request["operator"])
    if not callable(fn):
        return {"status": "reference_error", "phase": "entrypoint", "reason": "missing callable torch_" + request["operator"]}
    dtype = torch.float16 if device == "cuda" else torch.float32
    # Seed once, exactly as the legacy input materializer. Do not reseed between
    # reference calls: internal random choices must be visible to this audit.
    torch.manual_seed(request.get("seed", 42))
    try:
        args = tuple(torch.randn(*shape, device=device, dtype=dtype) for shape in request["shapes"])
        first_args = tuple(a.clone() for a in args)
        with torch.no_grad():
            out1 = _outputs(fn(*first_args), torch)
            mutated = [i for i, (before, after) in enumerate(zip(args, first_args)) if not _torch_equal(before, after, torch)]
            second_args = tuple(a.clone() for a in args)
            out2 = _outputs(fn(*second_args), torch)
        if device == "cuda":
            torch.cuda.synchronize()
    except Exception as exc:
        return {"status": "reference_error", "phase": "execute", "reason": f"{type(exc).__name__}: {exc}"[:2000]}
    finite = all(bool(torch.isfinite(v).all()) for v in out1 + out2)
    repeated_equal = len(out1) == len(out2) and all(_torch_equal(a, b, torch) for a, b in zip(out1, out2))
    states_equal = all(_torch_equal(a, b, torch) for a, b in zip(first_args, second_args))
    # The old scorer checks returned values only, and uses max_abs <= .01.
    # This observation describes test strength; legitimate zero-valued results
    # can exist and require human interpretation rather than automatic removal.
    max_abs_output = max((
        float(v.to(torch.complex128 if v.is_complex() else torch.float64).abs().max())
        if v.numel() else 0.0
    ) for v in out1)
    zero_accepted = finite and max_abs_output <= 0.01
    issues = []
    if not finite:
        issues.append("nonfinite_reference_output")
    if not repeated_equal or not states_equal:
        issues.append("reference_changes_on_identical_inputs")
    if zero_accepted:
        issues.append("all_zeros_within_legacy_absolute_tolerance")
    status = (
        "reference_nonfinite" if not finite else
        "reference_nondeterministic" if not repeated_equal or not states_equal else
        "reference_degenerate" if zero_accepted else PASS_STATUS
    )
    return {
        "status": status,
        "issues": issues,
        "outputs_finite": finite,
        "repeated_outputs_equal": repeated_equal,
        "repeated_mutated_state_equal": states_equal,
        "zero_output_within_legacy_tolerance": zero_accepted,
        "max_abs_output": max_abs_output if math.isfinite(max_abs_output) else None,
        "mutated_arg_indices": mutated,
        "returned_output_count": len(out1),
        "outputs": [{"shape": list(v.shape), "dtype": str(v.dtype), "numel": v.numel()} for v in out1],
    }


def run_probe(request, timeout):
    """Keep torch/CUDA failures and process-local changes out of later probes."""
    with tempfile.TemporaryDirectory(prefix="tritongym-health-") as directory:
        target = Path(directory) / "result.json"
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        if request["device"] == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        command = [sys.executable, str(Path(__file__).resolve()), "--worker-result", str(target)]
        start = time.monotonic()
        try:
            result = subprocess.run(
                command, input=json.dumps(request), text=True, capture_output=True,
                timeout=timeout, cwd=ROOT, env=env,
            )
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "reason": f"worker exceeded {timeout:g}s (including startup)", "elapsed_seconds": round(time.monotonic() - start, 3)}
        if not target.exists():
            reason = (result.stderr or result.stdout or f"worker exit code {result.returncode}")[-2000:]
            return {"status": "worker_error", "reason": reason, "exit_code": result.returncode}
        try:
            value = json.loads(target.read_text())
        except (OSError, ValueError) as exc:
            return {"status": "worker_error", "reason": f"invalid worker result: {exc}"}
        value["elapsed_seconds"] = round(time.monotonic() - start, 3)
        return value


def summarize(rows):
    return {
        "operators": len(rows),
        "by_status": dict(sorted(Counter(row["status"] for row in rows).items())),
        "by_dataset": {
            name: dict(sorted(Counter(row["status"] for row in rows if row["dataset"] == name).items()))
            for name in sorted({row["dataset"] for row in rows})
        },
        "interpretation": "reference_ok means only this reference/input probe passed; it does not certify an oracle, verifier, GPU result, or all shapes",
    }


def audit(args):
    chosen = DATASETS if args.dataset == "all" else {args.dataset: DATASETS[args.dataset]}
    rows, requests, datasets = [], [], {}
    for name, relative in chosen.items():
        path = ROOT / relative
        raw_bytes = path.read_bytes()
        datasets[name] = {"path": relative, "sha256": hashlib.sha256(raw_bytes).hexdigest()}
        for operator, entry in json.loads(raw_bytes).items():
            source = entry.get("torch_operator") or entry.get("torch") or ""
            row = {"dataset": name, "operator": operator, "shape_index": 0, "source_warnings": source_warnings(source)}
            rows.append(row)
            disk_source = path.parent / "torch" / (operator + ".py")
            row["embedded_reference_matches_file"] = disk_source.exists() and disk_source.read_text().strip() == source.strip()
            try:
                shapes = first_case(entry.get("input_shapes") or [])
                count = input_elements(shapes)
                row.update(input_shapes=shapes, input_elements=count)
            except (TypeError, ValueError, IndexError) as exc:
                row.update(status="reference_error", phase="spec", reason=str(exc))
                continue
            if count > args.max_input_elements:
                row.update(status="skipped_size", reason=f"{count} input elements exceed limit {args.max_input_elements}")
                continue
            request = {"operator": operator, "source": source, "shapes": shapes, "device": args.device, "seed": args.seed, "max_memory_mb": args.max_memory_mb}
            requests.append((row, request))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [(row, pool.submit(run_probe, request, args.timeout)) for row, request in requests]
        for row, future in futures:
            row.update(future.result())
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    import torch
    return {
        "schema_version": 1,
        "audit_version": AUDIT_VERSION,
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_commit": commit,
            "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "datasets": datasets,
            "device": args.device,
            "torch_version": torch.__version__,
            "input_dtype": "float16" if args.device == "cuda" else "float32",
            "input_distribution": "legacy torch.randn, seed set once before materialization",
            "seed": args.seed,
            "shape_index": 0,
            "timeout_seconds": args.timeout,
            "max_input_elements": args.max_input_elements,
            "max_memory_mb": args.max_memory_mb,
            "oracle_validation_performed": False,
            "gpu_timing_performed": False,
        },
        "summary": summarize(rows),
        "operators": rows,
    }


def markdown_report(report):
    m, summary = report["metadata"], report["summary"]
    lines = [
        "# Legacy benchmark reference health audit", "",
        f"Source commit: `{m['source_commit']}`. Device: `{m['device']}`; PyTorch: `{m['torch_version']}`.", "",
        "This is a diagnostic of the published reference functions and legacy random inputs. "
        "It does not validate Triton oracles, reproduce Yogya's H100 counts, or establish benchmark scores.", "",
        f"Coverage: **{summary['operators']} operators inventoried**, first published shape, seed {m['seed']}. "
        f"Workers have a {m['timeout_seconds']:g}s limit including startup and a {m['max_input_elements']:,}-element input limit.", "",
        "| Dataset | Status | Operators |", "| --- | --- | ---: |",
    ]
    for dataset, counts in summary["by_dataset"].items():
        lines.extend(f"| {dataset} | {status} | {count} |" for status, count in counts.items())
    lines.extend(["", "## How to interpret and follow up", "",
        "- `reference_ok`: this one reference/input probe passed. Other shapes, GPU precision, oracle correctness, input domains, and verifier strength remain unvalidated.",
        "- `reference_error`: inspect the recorded import, entrypoint, spec, or execution error. CPU-incompatible references can require GPU validation rather than a semantic repair.",
        "- `reference_nonfinite`: inspect whether the declared domain permits NaN/infinity; otherwise repair inputs or the reference before scoring agents.",
        "- `reference_nondeterministic`: put random choices in explicit inputs or define and test a statistical contract. Repeating identical tensor inputs must not silently change the target.",
        "- `reference_degenerate`: an all-zero output meets the old absolute tolerance on this case. Check input domains and tolerances; this alone does not prove the operation is invalid.",
        "- `skipped_size`, `skipped_device`, `timeout`, and `worker_error`: no passing result is inferred. Run them in a suitable environment with reviewed limits.",
        "- `source_warnings` are textual heuristics, not confirmed defects. `mutated_arg_indices` identifies observable state that needs an explicit task contract.", "",
        "## Cases needing review", "", "| Dataset / operator | Status | Observation |", "| --- | --- | --- |",
    ])
    for row in report["operators"]:
        if row["status"] == PASS_STATUS:
            continue
        detail = row.get("reason") or ", ".join(row.get("issues", []))
        detail = detail.replace("|", "\\|").replace("\n", " ")[:400]
        lines.append(f"| `{row['dataset']}/{row['operator']}` | {row['status']} | {detail} |")
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", *DATASETS], default="all")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--max-input-elements", type=int, default=2_097_152)
    parser.add_argument("--max-memory-mb", type=int, default=2048, help="per-worker CPU address-space limit on supported platforms; 0 disables")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("reports/benchmark_health/legacy_cpu.json"))
    parser.add_argument("--strict", action="store_true", help="exit nonzero for any unvalidated or flagged operator")
    parser.add_argument("--worker-result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker_result:
        try:
            result = probe_reference(json.load(sys.stdin))
        except Exception as exc:
            result = {"status": "worker_error", "reason": f"{type(exc).__name__}: {exc}"[:2000]}
        args.worker_result.write_text(json.dumps(result, allow_nan=False))
        return 0
    if args.timeout <= 0 or args.workers < 1 or args.max_input_elements < 0 or args.max_memory_mb < 0:
        parser.error("limits must be nonnegative, timeout positive, and workers at least one")
    report = audit(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    args.output.with_suffix(".md").write_text(markdown_report(report))
    print(json.dumps(report["summary"], indent=2))
    return int(args.strict and any(row["status"] != PASS_STATUS for row in report["operators"]))


if __name__ == "__main__":
    raise SystemExit(main())
