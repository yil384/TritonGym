"""Versioned public cases and correctness checks for the TritonGym 2 pilot.

This module does not time kernels or replace the legacy scorer. It supplies the
case/input/output contract that an agent adapter and a shared scorer can reuse.
Candidate execution should go through ``check_candidate`` (a fresh process).
Process isolation recovers from crashes; it is not a security sandbox.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import tempfile
from collections.abc import Sequence
from typing import Any

import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PACK = REPO_ROOT / "benchmark/taskpacks/pilot.json"
DTYPES = {name: getattr(torch, name) for name in (
    "float32", "float16", "bfloat16", "int8", "int32", "int64", "bool"
)}
FLOAT_DTYPES = {"float32", "float16", "bfloat16"}
DISTRIBUTIONS = {
    "normal", "uniform", "randint", "bernoulli", "zeros", "ones",
    "arange", "permutation", "literal",
}
CREDENTIAL_ENV_NAMES = frozenset({
    "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "DEEPSEEK_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY",
    "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "GITHUB_TOKEN", "GH_TOKEN",
    "WANDB_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
    "AWS_WEB_IDENTITY_TOKEN_FILE", "AZURE_CLIENT_SECRET", "AZURE_FEDERATED_TOKEN_FILE",
    "GOOGLE_APPLICATION_CREDENTIALS",
})
CREDENTIAL_ENV_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET")


class PackError(ValueError):
    """An invalid task or case declaration; never a candidate failure."""


def code_sha256(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def task_fingerprints(task: dict[str, Any]) -> dict[str, str]:
    return {
        "task_definition_sha256": hashlib.sha256(
            json.dumps(task, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest(),
        "reference_sha256": hashlib.sha256(
            (REPO_ROOT / task["reference"]["path"]).read_bytes()
        ).hexdigest(),
    }


def _case_error(condition: bool, message: str) -> None:
    if condition:
        raise PackError(message)


def validate_case(case: dict[str, Any]) -> None:
    _case_error(not isinstance(case, dict), "case must be an object")
    _case_error(not isinstance(case.get("id"), str) or not case["id"], "case needs an id")
    _case_error(type(case.get("seed")) is not int or not 0 <= case["seed"] < 2**63,
                f"{case['id']}: seed must be an integer in [0, 2**63)")
    _case_error(not isinstance(case.get("args"), list) or not case["args"],
                f"{case['id']}: args must be a nonempty list")
    for spec in case["args"]:
        _case_error(not isinstance(spec, dict), "tensor specification must be an object")
        shape = spec.get("shape")
        _case_error(not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape),
                    "shape must be a list of nonnegative integers")
        _case_error(spec.get("dtype") not in DTYPES, "unsupported input dtype")
        distribution = spec.get("distribution")
        _case_error(distribution not in DISTRIBUTIONS, "unsupported input distribution")
        count = math.prod(shape)
        layout = spec.get("layout", "contiguous")
        _case_error(layout not in {"contiguous", "transposed"}, "unsupported input layout")
        _case_error(layout == "transposed" and len(shape) < 2, "transposed layout needs rank >= 2")
        if distribution in {"normal", "uniform"}:
            _case_error(spec["dtype"] not in FLOAT_DTYPES, "continuous distributions require a floating dtype")
        if distribution in {"randint", "uniform"}:
            low, high = spec.get("low", 0), spec.get("high", 1)
            _case_error(type(low) not in {int, float} or type(high) not in {int, float}
                        or not math.isfinite(low) or not math.isfinite(high) or low >= high,
                        "distribution requires finite low < high")
            if distribution == "randint":
                _case_error(type(low) is not int or type(high) is not int, "randint bounds must be integers")
                _case_error(spec["dtype"] in FLOAT_DTYPES, "randint requires an integer or bool dtype")
                if spec["dtype"] == "bool":
                    _case_error(low < 0 or high > 2, "boolean randint bounds must fit [0, 2)")
                else:
                    info = torch.iinfo(DTYPES[spec["dtype"]])
                    _case_error(low < info.min or high - 1 > info.max, "randint bounds exceed dtype range")
        if distribution == "bernoulli":
            p = spec.get("p", 0.5)
            _case_error(type(p) not in {int, float} or not 0 <= p <= 1, "bernoulli p must be in [0, 1]")
        if distribution in {"arange", "permutation"}:
            _case_error(spec["dtype"] in FLOAT_DTYPES or spec["dtype"] == "bool",
                        f"{distribution} requires an integer dtype")
            low = spec.get("low", 0)
            _case_error(type(low) is not int, f"{distribution} low must be an integer")
            if distribution == "arange":
                step = spec.get("step", 1)
                _case_error(type(step) is not int or step == 0, "arange step must be a nonzero integer")
                last = low + max(0, count - 1) * step
                smallest, largest = min(low, last), max(low, last)
            else:
                high = spec.get("high", low + count)
                _case_error(type(high) is not int or high < low or count > high - low,
                            "permutation needs at least as many distinct values as requested elements")
                smallest, largest = low, high - 1
            info = torch.iinfo(DTYPES[spec["dtype"]])
            _case_error(count > 0 and (smallest < info.min or largest > info.max),
                        f"{distribution} values exceed dtype range")
        if distribution == "literal":
            values = spec.get("values")
            _case_error(not isinstance(values, list) or len(values) != count,
                        "literal values must be a flat list matching the shape")
            for value in values:
                _case_error(type(value) not in {int, float, bool} or not math.isfinite(value),
                            "literal values must be finite numbers or booleans")
                if spec["dtype"] == "bool":
                    _case_error(value not in (0, 1), "boolean literals must be zero or one")
                elif spec["dtype"] not in FLOAT_DTYPES:
                    info = torch.iinfo(DTYPES[spec["dtype"]])
                    _case_error(type(value) is not int or value < info.min or value > info.max,
                                "integer literal is fractional or out of range")
    kwargs = case.get("kwargs", {})
    _case_error(not isinstance(kwargs, dict), "kwargs must be an object")
    for key, value in kwargs.items():
        _case_error(not isinstance(key, str) or type(value) not in {str, int, float, bool, type(None)},
                    "kwargs must contain named JSON scalars")
        _case_error(isinstance(value, float) and not math.isfinite(value), "kwargs must be finite")


def load_pack(path: str | Path = DEFAULT_PACK) -> dict[str, Any]:
    pack = json.loads(Path(path).read_text())
    _case_error(not isinstance(pack, dict) or type(pack.get("schema_version")) is not int
                or pack["schema_version"] != 1, "unsupported pack schema")
    _case_error(not isinstance(pack.get("protocol_version"), str) or not pack["protocol_version"],
                "pack requires a protocol version")
    tasks = pack.get("tasks")
    _case_error(not isinstance(tasks, list) or not tasks, "pack requires tasks")
    seen = set()
    for task in tasks:
        _case_error(not isinstance(task, dict), "task must be an object")
        name = task.get("id")
        _case_error(not isinstance(name, str) or not name.isidentifier() or name in seen, "invalid or duplicate task id")
        seen.add(name)
        _case_error(not isinstance(task.get("entry_point"), str) or not task["entry_point"].isidentifier(),
                    f"{name}: invalid entry point")
        reference = task.get("reference", {})
        _case_error(not isinstance(reference, dict) or not isinstance(reference.get("path"), str)
                    or not isinstance(reference.get("symbol"), str), f"{name}: invalid reference")
        ref_path = (REPO_ROOT / reference["path"]).resolve()
        _case_error(not ref_path.is_relative_to(REPO_ROOT) or not ref_path.is_file(),
                    f"{name}: reference must be a repository file")
        for key in ("atol", "rtol"):
            value = task.get(key)
            _case_error(type(value) not in {int, float} or not math.isfinite(value) or value < 0,
                        f"{name}: {key} must be finite and nonnegative")
        cases = task.get("cases")
        _case_error(not isinstance(cases, list) or not cases, f"{name}: no public cases")
        case_ids = set()
        for case in cases:
            validate_case(case)
            _case_error(case["id"] in case_ids, f"{name}: duplicate case id")
            case_ids.add(case["id"])
        observed = task.get("observe_args", [])
        _case_error(not isinstance(observed, list) or any(type(i) is not int for i in observed),
                    f"{name}: invalid observe_args")
        _case_error(len(observed) != len(set(observed)), f"{name}: duplicate observe_args")
        for index in observed:
            _case_error(type(index) is not int or index < 0 or any(index >= len(c["args"]) for c in cases),
                        f"{name}: observed argument index out of range")
    return pack


def load_task(pack: dict[str, Any], task_id: str) -> dict[str, Any]:
    for task in pack["tasks"]:
        if task["id"] == task_id:
            return copy.deepcopy(task)
    raise PackError(f"unknown task: {task_id}")


def materialize_case(case: dict[str, Any], device: str = "cpu", *,
                     max_input_elements: int = 8_388_608) -> tuple[tuple[torch.Tensor, ...], dict[str, Any]]:
    validate_case(case)
    size = sum(math.prod(spec["shape"]) for spec in case["args"])
    if size > max_input_elements:
        raise PackError(f"{case['id']}: {size} input elements exceeds limit {max_input_elements}")
    if device not in {"cpu", "cuda"}:
        raise PackError("device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise PackError("CUDA was requested but is unavailable")
    generator = torch.Generator(device="cpu").manual_seed(case["seed"])
    tensors = []
    for spec in case["args"]:
        shape = list(spec["shape"])
        transpose = spec.get("layout", "contiguous") == "transposed"
        distribution = spec["distribution"]
        explicit_values = distribution in {"literal", "arange", "permutation"}
        if transpose and not explicit_values:
            shape[-2], shape[-1] = shape[-1], shape[-2]
        dtype = DTYPES[spec["dtype"]]
        if distribution == "normal":
            tensor = torch.randn(shape, generator=generator)
        elif distribution == "uniform":
            low, high = spec.get("low", 0), spec.get("high", 1)
            tensor = torch.rand(shape, generator=generator) * (high - low) + low
        elif distribution == "randint":
            tensor = torch.randint(spec.get("low", 0), spec.get("high", 1), shape, generator=generator, dtype=torch.int64)
        elif distribution == "bernoulli":
            tensor = torch.rand(shape, generator=generator) < spec.get("p", 0.5)
        elif distribution == "zeros":
            tensor = torch.zeros(shape)
        elif distribution == "ones":
            tensor = torch.ones(shape)
        elif distribution == "arange":
            tensor = (torch.arange(math.prod(shape), dtype=torch.int64) * spec.get("step", 1)
                      + spec.get("low", 0)).reshape(shape)
        elif distribution == "permutation":
            count = math.prod(shape)
            low = spec.get("low", 0)
            span = spec.get("high", low + count) - low
            if span > max_input_elements:
                raise PackError("permutation population exceeds the allocation limit")
            tensor = (torch.randperm(span, generator=generator)[:count] + low).reshape(shape)
        else:  # literal
            tensor = torch.tensor(spec["values"], dtype=dtype).reshape(shape)
        tensor = tensor.to(dtype=dtype, device=device)
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise PackError(f"{case['id']}: input values overflow the declared dtype")
        if transpose:
            if explicit_values:
                # A layout change must not permute declared literal/index values.
                tensor = tensor.transpose(-2, -1).contiguous().transpose(-2, -1)
            else:
                tensor = tensor.transpose(-2, -1)
        tensors.append(tensor)
    return tuple(tensors), copy.deepcopy(case.get("kwargs", {}))


def clone_args(args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    return tuple(x.clone(memory_format=torch.preserve_format) for x in args)


def _leaves(value: Any, path: str = "output"):
    if torch.is_tensor(value):
        yield path, value
    elif isinstance(value, (tuple, list)):
        for i, item in enumerate(value):
            yield from _leaves(item, f"{path}[{i}]")
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _leaves(item, f"{path}.{key}")
    else:
        raise PackError(f"{path}: reference outputs must be tensors or tensor containers")


def compare_tree(out: Any, ref: Any, *, atol: float, rtol: float, path: str = "output") -> list[dict[str, Any]]:
    """Return mismatches. Shapes/dtypes/structure are exact; integers never cast to float."""
    def error(reason: str, **values):
        return [{"path": path, "reason": reason, **values}]
    if torch.is_tensor(ref):
        if not torch.is_tensor(out):
            return error("expected_tensor")
        if tuple(out.shape) != tuple(ref.shape):
            return error("shape", expected=list(ref.shape), actual=list(out.shape))
        if out.dtype != ref.dtype:
            return error("dtype", expected=str(ref.dtype), actual=str(out.dtype))
        if out.device != ref.device:
            return error("device", expected=str(ref.device), actual=str(out.device))
        if ref.is_floating_point() or ref.is_complex():
            if not bool(torch.isfinite(ref).all()):
                return error("nonfinite_reference")
            if not bool(torch.isfinite(out).all()):
                return error("nonfinite_output")
            if not ref.numel():
                return []
            dtype = torch.complex128 if ref.is_complex() else torch.float64
            out_wide, ref_wide = out.to(dtype), ref.to(dtype)
            delta = (out_wide - ref_wide).abs()
            bad = delta > atol + rtol * ref_wide.abs()
            if bool(bad.any()):
                return error("values", count=int(bad.sum()), max_abs=float(delta.max()))
        elif not torch.equal(out, ref):
            return error("discrete_values", count=int((out != ref).sum()))
        return []
    if type(out) is not type(ref):
        return error("output_structure", expected=type(ref).__name__, actual=type(out).__name__)
    if isinstance(ref, (tuple, list)):
        if len(out) != len(ref):
            return error("output_count", expected=len(ref), actual=len(out))
        mismatches = []
        for i, (a, b) in enumerate(zip(out, ref)):
            mismatches.extend(compare_tree(a, b, atol=atol, rtol=rtol, path=f"{path}[{i}]"))
        return mismatches
    if isinstance(ref, dict):
        if set(out) != set(ref):
            return error("output_keys")
        mismatches = []
        for key in ref:
            mismatches.extend(compare_tree(out[key], ref[key], atol=atol, rtol=rtol, path=f"{path}.{key}"))
        return mismatches
    return error("unsupported_reference_output")


def load_reference(task: dict[str, Any]):
    path = (REPO_ROOT / task["reference"]["path"]).resolve()
    if not path.is_relative_to(REPO_ROOT):
        raise PackError("reference must be a repository file")
    spec = importlib.util.spec_from_file_location("_taskpack_reference", path)
    if spec is None or spec.loader is None:
        raise PackError("could not load reference")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, task["reference"]["symbol"], None)
    if not callable(fn):
        raise PackError("reference symbol is not callable")
    return fn


def public_task(task: dict[str, Any], protocol_version: str) -> dict[str, Any]:
    """Agent-facing contract: this function has no access to a private case file."""
    result = copy.deepcopy(task)
    result["protocol_version"] = protocol_version
    result["reference_source"] = (REPO_ROOT / task["reference"]["path"]).read_text()
    result.update(task_fingerprints(task))
    return result


def _observables(result, args, task):
    return {"return": result, "state": {str(i): args[i] for i in task.get("observe_args", [])}}


def _reference_case(task, case, reference, device, max_input_elements):
    args, kwargs = materialize_case(case, device, max_input_elements=max_input_elements)
    first_args, second_args = clone_args(args), clone_args(args)
    with torch.no_grad():
        first = _observables(reference(*first_args, **kwargs), first_args, task)
        second = _observables(reference(*second_args, **kwargs), second_args, task)
    leaves = list(_leaves(first))
    if not leaves:
        raise PackError("reference has no tensor outputs")
    for name, tensor in leaves:
        if (tensor.is_floating_point() or tensor.is_complex()) and not bool(torch.isfinite(tensor).all()):
            raise PackError(f"{name}: nonfinite reference output")
    errors = compare_tree(first, second, atol=task["atol"], rtol=task["rtol"])
    if errors:
        raise PackError("reference is not repeatable on identical inputs")
    for index, original in enumerate(args):
        if index not in task.get("observe_args", []) and not torch.equal(first_args[index], original):
            raise PackError(f"reference modifies undeclared argument {index}")
    return args, kwargs, first


def _check_inline(task, code, cases, device, max_input_elements):
    rows = []
    try:
        reference = load_reference(task)
    except Exception as exc:
        return {"status": "reference_error", "all_correct": False, "cases": [], "message": str(exc)}
    with tempfile.TemporaryDirectory(prefix="tritongym-candidate-") as directory:
        path = Path(directory) / "candidate.py"
        path.write_text(code)
        try:
            spec = importlib.util.spec_from_file_location("_taskpack_candidate", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            candidate = getattr(module, task["entry_point"])
            if not callable(candidate) or isinstance(candidate, type):
                raise TypeError("entry point must be a function")
        except Exception as exc:
            return {"status": "compile_error", "all_correct": False, "cases": [], "message": str(exc)}
        for case in cases:
            try:
                args, kwargs, expected = _reference_case(task, case, reference, device, max_input_elements)
            except Exception as exc:
                rows.append({"case_id": case["id"], "status": "reference_error", "message": str(exc)})
                continue
            candidate_args = clone_args(args)
            try:
                with torch.no_grad():
                    actual = _observables(candidate(*candidate_args, **kwargs), candidate_args, task)
                if device == "cuda":
                    torch.cuda.synchronize()
                errors = compare_tree(actual, expected, atol=task["atol"], rtol=task["rtol"])
                for index, original in enumerate(args):
                    if index not in task.get("observe_args", []) and not torch.equal(candidate_args[index], original):
                        errors.append({"path": f"args[{index}]", "reason": "modified_readonly_input"})
                rows.append({"case_id": case["id"], "status": "wrong" if errors else "correct", "mismatches": errors})
            except Exception as exc:
                rows.append({"case_id": case["id"], "status": "runtime_error", "message": str(exc)})
                # In particular, an illegal CUDA access can poison this worker.
                break
    passed = bool(rows) and len(rows) == len(cases) and all(row["status"] == "correct" for row in rows)
    status = "correct" if passed else next((r["status"] for r in rows if r["status"] != "correct"), "wrong")
    return {"status": status, "all_correct": passed, "cases": rows}


def normalize_redact_env(redact_env):
    """Validate additional variable names, never their values."""
    if not isinstance(redact_env, Sequence) or isinstance(redact_env, (str, bytes)):
        raise PackError("redact_env must be a sequence of environment variable names")
    if any(not isinstance(name, str) or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None
           for name in redact_env):
        raise PackError("redact_env contains an invalid environment variable name")
    return tuple(sorted(set(redact_env)))


def _redact_worker_environment(redact_env):
    # This prevents accidental API credential inheritance in os.environ. It is
    # not a sandbox: filesystem, network, and process access require isolation
    # outside this worker. Keep compiler/CUDA/runtime configuration intact.
    additional = set(redact_env)
    for name in list(os.environ):
        upper = name.upper()
        if name in additional or upper in CREDENTIAL_ENV_NAMES or upper.endswith(CREDENTIAL_ENV_SUFFIXES):
            os.environ.pop(name, None)


def _worker(connection, task, code, cases, device, max_input_elements, redact_env):
    try:
        _redact_worker_environment(redact_env)
        torch.set_num_threads(1)
        connection.send(_check_inline(task, code, cases, device, max_input_elements))
    except BaseException as exc:
        connection.send({"status": "runtime_error", "all_correct": False, "cases": [], "message": str(exc)})
    finally:
        connection.close()


def check_candidate(task: dict[str, Any], code: str, *, protocol_version: str,
                    device: str = "cpu", timeout: float = 30,
                    max_input_elements: int = 8_388_608,
                    redact_env: Sequence[str] = ()) -> dict[str, Any]:
    """Public-case check. There is deliberately no final/hidden flag or private path."""
    return _run_cases(task, code, task["cases"], protocol_version=protocol_version,
                      device=device, timeout=timeout, max_input_elements=max_input_elements,
                      redact_env=redact_env)


def _run_cases(task, code, cases, *, protocol_version, device, timeout, max_input_elements, redact_env=()):
    redact_env = normalize_redact_env(redact_env)
    if timeout <= 0:
        raise PackError("timeout must be positive")
    if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
        raise PackError("requested device is unavailable or unsupported")
    for case in cases:
        validate_case(case)
    if not cases:
        raise PackError("evaluation needs at least one case")
    context = multiprocessing.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(send, task, code, cases, device, max_input_elements, redact_env))
    process.start()
    send.close()
    try:
        if receive.poll(timeout):
            try:
                result = receive.recv()
            except EOFError:
                result = {"status": "runtime_error", "all_correct": False, "cases": [], "message": "worker exited without a result"}
        else:
            result = {"status": "timeout", "all_correct": False, "cases": [], "message": f"evaluation exceeded {timeout}s"}
    finally:
        receive.close()
        process.join(timeout=0.2)
        if process.is_alive():
            process.terminate()
            process.join(timeout=1)
        if process.is_alive():
            process.kill()
            process.join()
    result.update({"task_id": task["id"], "protocol_version": protocol_version,
                   "candidate_sha256": code_sha256(code), "device": device,
                   "torch_version": torch.__version__,
                   "case_count": len(cases), "latency_ms": None,
                   "timing_status": "not_measured", "triton_eligibility": "not_checked"})
    result.update(task_fingerprints(task))
    return result


def shape_signature(case):
    return tuple(tuple(arg["shape"]) for arg in case["args"])


def final_check(task: dict[str, Any], code: str, *, cases_file: str | Path,
                expected_sha256: str, protocol_version: str, device: str = "cpu",
                timeout: float = 30, max_input_elements: int = 8_388_608) -> dict[str, Any]:
    """Outer-runner operation, never an agent tool. The caller enforces access control.

    A hash pins the selected artifact; this is not a global one-submission service.
    Private case files must be outside the agent's accessible filesystem in a real
    evaluation deployment. Repeated CLI calls alone cannot enforce that boundary.
    """
    if code_sha256(code) != expected_sha256:
        raise PackError("candidate changed after it was frozen")
    path = Path(cases_file).resolve()
    if path.is_relative_to(REPO_ROOT):
        raise PackError("private cases must be outside the repository")
    manifest_bytes = path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int \
            or manifest["schema_version"] != 1 or manifest.get("task_id") != task["id"]:
        raise PackError("invalid private-case schema or task id")
    cases = manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        raise PackError("no private cases")
    public_shapes = {shape_signature(case) for case in task["cases"]}
    ids = set()
    for case in cases:
        validate_case(case)
        if case["id"] in ids or case["id"] in {c["id"] for c in task["cases"]}:
            raise PackError("private cases must have unique, non-public IDs")
        ids.add(case["id"])
        if shape_signature(case) in public_shapes:
            raise PackError("hidden-shape cases must use shapes absent from the public set")
    result = _run_cases(task, code, cases, protocol_version=protocol_version,
                        device=device, timeout=timeout, max_input_elements=max_input_elements)
    result["evaluation_split"] = "hidden_shapes"
    result["suite_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()
    # Case-level hidden feedback stays with the evaluator, not the normal adapter.
    result["case_results_visibility"] = "evaluator_only"
    return result


def validate_pack(pack: dict[str, Any], *, device: str = "cpu",
                  max_input_elements: int = 8_388_608) -> dict[str, Any]:
    """Reference health plus a zero-return sensitivity check, without running an LLM."""
    if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
        raise PackError("requested device is unavailable or unsupported")
    tasks = []
    for task in pack["tasks"]:
        rows = []
        try:
            reference = load_reference(task)
        except Exception as exc:
            tasks.append({"task_id": task["id"], "healthy": False, "cases": [], "message": str(exc)})
            continue
        rejects_zero = False
        for case in task["cases"]:
            try:
                _, _, expected = _reference_case(task, case, reference, device, max_input_elements)
                zero_matches = all(not compare_tree(torch.zeros_like(tensor), tensor,
                                                     atol=task["atol"], rtol=task["rtol"])
                                   for _, tensor in _leaves(expected["return"]))
                rejects_zero = rejects_zero or not zero_matches
                rows.append({"case_id": case["id"], "status": "healthy", "zero_return_would_pass": zero_matches})
            except Exception as exc:
                rows.append({"case_id": case["id"], "status": "reference_error", "message": str(exc)})
        healthy = bool(rows) and all(row["status"] == "healthy" for row in rows) and rejects_zero
        tasks.append({"task_id": task["id"], "healthy": healthy, **task_fingerprints(task),
                      "rejects_zero_return_on_at_least_one_case": rejects_zero, "cases": rows})
    return {"protocol_version": pack["protocol_version"], "device": device,
            "torch_version": torch.__version__, "all_healthy": all(t["healthy"] for t in tasks),
            "task_count": len(tasks), "case_count": sum(len(t["cases"]) for t in tasks),
            "oracle_validation": "not_run", "performance_validation": "not_run", "tasks": tasks}
