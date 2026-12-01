"""Pinned KernelBench level-1 transfer adapter for the TritonGym task-pack core.

KernelBench problems are Python files with ``class Model(nn.Module)``,
``get_inputs()`` and ``get_init_inputs()``. This module reads those files as
*data* (``ast`` only; nothing upstream is imported or executed here), applies
the predeclared rule in ``kernelbench_selection_rule.json``, and emits:

* per-task reference files = the unmodified upstream bytes followed by a short
  generated ``kernelbench_reference`` wrapper (PyTorch eager, fp32);
* a reduced-size pack and an actual-size pack, both loadable by
  ``benchmark.taskpacks.core.load_pack`` and checkable by ``check_candidate``;
* a manifest that records every level-1 problem (selected, eligible but not
  selected, or excluded with reasons) and the pinned KernelBench protocol.

The TritonGym checker keeps its own semantics. KernelBench's own correctness
rule (``torch.allclose`` with its tolerance), timing protocol and ``fast_p``
metric are recorded separately and implemented here only as pure helpers
(``kernelbench_allclose``, ``fast_p``) so the two definitions never mix.

Recoverable failures return ``(None, "message")``; success ``(value, None)``.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import operator
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RULE_PATH = REPO_ROOT / "benchmark/transfer/kernelbench_selection_rule.json"
PINNED_FILES_PATH = REPO_ROOT / "benchmark/transfer/kernelbench_pinned_files.json"
OUTPUT_DIR = REPO_ROOT / "benchmark/transfer/kernelbench"
REFERENCE_DIR_REL = "benchmark/transfer/kernelbench/level1"
KERNELBENCH_URL = "https://github.com/ScalingIntelligence/KernelBench"
PINNED_COMMIT = "423217d9fda91e0c2d67e4a43bf62f96f6d104f1"
PINNED_COMMIT_DATE = "2026-03-05T00:38:15-08:00"
ENTRY_POINT = "kernelbench_forward"
REFERENCE_SYMBOL = "kernelbench_reference"
ADAPTER_MARKER = "# ---- TritonGym KernelBench adapter (generated) ----"
REDUCED_PROTOCOL = "tritongym-2-kernelbench-l1-reduced-v1"
ACTUAL_PROTOCOL = "tritongym-2-kernelbench-l1-actual-v1"
TRITONGYM_DEFAULT_MAX_INPUT_ELEMENTS = 8_388_608
ALLOWED_NN_MODULES = frozenset({
    "MaxPool1d", "MaxPool2d", "MaxPool3d", "AvgPool1d", "AvgPool2d", "AvgPool3d",
})
TENSOR_CONSTRUCTORS = {"rand": "uniform", "randn": "normal"}

# KernelBench protocol at PINNED_COMMIT, transcribed from the files named in
# each "source" field. None of these values is a TritonGym choice.
KERNELBENCH_PROTOCOL = {
    "reference_mode": {
        "value": "pytorch_eager",
        "detail": "Model(*get_init_inputs()) called eagerly in fp32; torch.compile baselines exist upstream but are not used here.",
        "source": "src/kernelbench/timing.py measure_ref_program_time(use_torch_compile=False)",
    },
    "precision": {"value": "fp32", "source": "scripts/eval_from_generations.py EvalConfig.precision"},
    "math_mode": {"value": "not configured",
                  "detail": "No TF32 or float32 matmul-precision setting in eval.py/timing.py; PyTorch defaults apply. Reference and candidate run under torch.no_grad().",
                  "source": "src/kernelbench/eval.py, src/kernelbench/timing.py (searched for allow_tf32 / set_float32_matmul_precision)"},
    "correctness": {
        "num_correct_trials": 5,
        "rule": "every trial: identical output shape and torch.allclose(reference_output, candidate_output, atol=tol, rtol=tol)",
        "trial_inputs": "torch.manual_seed(seed) then get_inputs(); trial seeds drawn from torch.randint after torch.manual_seed(42)",
        "source": "src/kernelbench/eval.py run_and_check_correctness; scripts/eval_from_generations.py",
    },
    "tolerance": {
        "fp32": 1e-4, "fp16": 1e-2, "bf16": 1e-2,
        "historical_v0_and_v0.1_fp32": 1e-2,
        "note": "atol = rtol = tol. torch.allclose(input=reference, other=candidate) scales rtol by |candidate|.",
        "source": "src/kernelbench/eval.py get_tolerance_for_precision and the comment at the allclose call",
    },
    "timing": {
        "method": "cuda_event", "num_perf_trials": 100, "num_warmup": 3, "discard_first": 1,
        "l2_cache": "cleared before every timed trial (cold cache)",
        "statistic": "mean of trials",
        "source": "src/kernelbench/timing.py time_execution_with_cuda_event; scripts/eval_from_generations.py",
    },
    "timeout_seconds": {"value": 180, "scope": "per evaluation job, including compilation",
                        "source": "scripts/eval_from_generations.py EvalConfig.timeout"},
    "excessive_speedup_flag": {"threshold": 10, "source": "src/kernelbench/eval.py eval_kernel_against_ref"},
    "fast_p": {
        "definition": "count(correct and reference_time / candidate_time > p) / n, n = all scheduled problems",
        "speedup": "PyTorch eager reference time / generated kernel time (same timing method)",
        "source": "src/kernelbench/score.py fastp; README.md 'Overall Benchmark Metric'",
    },
}

# TritonGym-side settings for this adapter. They reuse existing defaults.
TRITONGYM_PROTOCOL = {
    "checker": "benchmark.taskpacks.core.check_candidate (unchanged semantics)",
    "check_timeout_seconds": 30,
    "max_input_elements": TRITONGYM_DEFAULT_MAX_INPUT_ELEMENTS,
    "tolerance": "atol = rtol = KernelBench fp32 tolerance 1e-4; TritonGym compares |out-ref| <= atol + rtol*|ref|",
    "stricter_than_kernelbench": [
        "output dtype and device must match the reference exactly",
        "non-finite outputs fail",
        "undeclared input mutation fails (modified_readonly_input)",
        "integer outputs compare exactly",
    ],
    "speedup_metric_name": "tritongym_speedup_vs_torch_eager",
    "threshold_metric_name": "tritongym_correct_and_faster_p",
    "oracle": "none: KernelBench supplies no Triton oracle, so no Perf@1 or speedup_vs_oracle exists for these tasks",
    "allowed_tools": "the frozen policy's TritonGym tool set (public check, shared profiler when enabled) under identical caps; the agent sees the upstream problem source through public_task; no KernelBench scripts, prompts, baselines, or web access",
}


class _Unsupported(Exception):
    pass


_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}


def _static_eval(node, env):
    """Evaluate literal arithmetic over known constants; anything else is unsupported."""
    if isinstance(node, ast.Constant) and (node.value is None or type(node.value) in {int, float, bool}):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise _Unsupported(f"unknown name {node.id}")
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _static_eval(node.operand, env)
        if type(value) not in {int, float}:
            raise _Unsupported("unary operand is not numeric")
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _static_eval(node.left, env), _static_eval(node.right, env)
        if type(left) not in {int, float} or type(right) not in {int, float}:
            raise _Unsupported("binary operand is not numeric")
        if isinstance(node.op, ast.Pow) and (abs(right) > 64 or abs(left) > 2**32):
            raise _Unsupported("power is too large")
        if isinstance(node.op, (ast.FloorDiv, ast.Mod, ast.Div)) and right == 0:
            raise _Unsupported("division by zero")
        return _BINOPS[type(node.op)](left, right)
    if isinstance(node, (ast.Tuple, ast.List)):
        items = []
        for element in node.elts:
            if isinstance(element, ast.Starred):
                value = _static_eval(element.value, env)
                if not isinstance(value, (tuple, list)):
                    raise _Unsupported("starred value is not a sequence")
                items.extend(value)
            else:
                items.append(_static_eval(element, env))
        return tuple(items)
    raise _Unsupported(f"unsupported expression {type(node).__name__}")


def _names(node) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _function_free_names(stmt) -> set[str]:
    """Names a function reads from its enclosing scope (parameters and locals shadow them)."""
    args = stmt.args
    local = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
    local |= {a.arg for a in (args.vararg, args.kwarg) if a is not None}
    local |= {n.id for n in ast.walk(stmt) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    # Defaults and decorators are evaluated in the enclosing scope.
    outer = list(args.defaults) + [d for d in args.kw_defaults if d is not None] + list(stmt.decorator_list)
    free = {n for node in outer for n in _names(node)}
    free |= {n.id for n in ast.walk(stmt) if isinstance(n, ast.Name)
             and isinstance(n.ctx, ast.Load) and n.id not in local}
    return free


def _free_names(model) -> set[str]:
    """Names a class body reads from module scope (method parameters and locals shadow them)."""
    free = set()
    for stmt in model.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            free |= _function_free_names(stmt)
        else:
            free |= {n.id for n in ast.walk(stmt) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return free


def _dotted(node) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _is_docstring(stmt) -> bool:
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_rule(path: str | Path = RULE_PATH):
    try:
        raw = Path(path).read_bytes()
        rule = json.loads(raw)
    except (OSError, ValueError) as exc:
        return None, f"cannot read selection rule: {exc}"
    if rule.get("schema_version") != 1 or "categories" not in rule or "reduced_size" not in rule:
        return None, "selection rule has an unsupported schema"
    return {"rule": rule, "sha256": sha256_bytes(raw), "path": str(path)}, None


def git_blob_sha1(data: bytes) -> str:
    """The object id git gives these bytes as a blob (independent of the working tree)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def load_pinned_files(path: str | Path = PINNED_FILES_PATH, commit: str = PINNED_COMMIT):
    """Committed table of the pinned commit's LICENSE and level-1 file hashes."""
    try:
        table = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        return None, f"cannot read pinned file table: {exc}"
    if (not isinstance(table, dict) or table.get("schema_version") != 1 or table.get("commit") != commit
            or not isinstance(table.get("files"), dict) or not table["files"]):
        return None, f"pinned file table does not describe commit {commit}"
    return table["files"], None


def verify_pinned_files(root: str | Path, files: dict):
    """Fail unless the checkout's LICENSE and level-1 files are byte-identical to ``files``.

    ``files`` maps repo-relative paths to {"git_blob_sha1", "sha256"}. A HEAD that
    names the pinned commit says nothing about local edits; this does.
    """
    root = Path(root)
    expected_level1 = {rel for rel in files if rel.startswith("KernelBench/level1/")}
    present = {f"KernelBench/level1/{p.name}" for p in (root / "KernelBench/level1").glob("*.py")}
    if present != expected_level1:
        extra, missing = sorted(present - expected_level1), sorted(expected_level1 - present)
        return None, f"level-1 file set differs from the pinned table (extra {extra}, missing {missing})"
    mismatched = []
    for rel, want in sorted(files.items()):
        try:
            data = (root / rel).read_bytes()
        except OSError as exc:
            return None, f"cannot read pinned file {rel}: {exc}"
        if git_blob_sha1(data) != want.get("git_blob_sha1") or sha256_bytes(data) != want.get("sha256"):
            mismatched.append(rel)
    if mismatched:
        return None, "files differ from the pinned commit's blobs: " + ", ".join(mismatched)
    return len(files), None


def read_git_head(root: str | Path):
    """Commit of a checkout, from .git files only (no git process, no hooks)."""
    git = Path(root) / ".git"
    try:
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            commit = head
        else:
            ref = head[5:]
            ref_file = git / ref
            if ref_file.is_file():
                commit = ref_file.read_text().strip()
            else:
                commit = None
                packed = git / "packed-refs"
                for line in packed.read_text().splitlines() if packed.is_file() else ():
                    parts = line.split()
                    if len(parts) == 2 and parts[1] == ref:
                        commit = parts[0]
                if commit is None:
                    return None, f"cannot resolve {ref}"
    except OSError as exc:
        return None, f"cannot read git metadata: {exc}"
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        return None, "HEAD is not a 40-hex commit"
    return commit, None


class Problem:
    """Statically parsed KernelBench problem. Holds AST nodes; ``summary`` is JSON."""

    def __init__(self, filename: str, source: bytes):
        self.filename = filename
        self.source = source
        self.sha256 = sha256_bytes(source)
        match = re.fullmatch(r"(\d+)_(.+)\.py", filename)
        self.problem_id = int(match.group(1)) if match else None
        self.name = match.group(2) if match else filename
        self.issues: list[str] = []
        self.constants: dict[str, ast.AST] = {}
        self.constant_order: list[str] = []
        self.inputs: list[dict[str, Any]] = []
        self.init_nodes: list[ast.AST] = []
        self.forward_params: list[str] = []
        self.class_names: set[str] = set()
        # Module-level functions/classes other than Model -> names they read from module scope.
        self.module_defs: dict[str, set[str]] = {}
        self.init_calls: list[str] = []


def parse_problem(filename: str, source: bytes):
    """Parse one problem file without executing it."""
    problem = Problem(filename, source)
    if problem.problem_id is None:
        return None, f"{filename}: name must look like '<id>_<Name>.py'"
    try:
        tree = ast.parse(source.decode("utf-8"), filename=filename)
    except (SyntaxError, UnicodeDecodeError) as exc:
        return None, f"{filename}: cannot parse: {exc}"
    functions, model = {}, None
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if name in problem.constants:
                problem.issues.append(f"E1_static_parse:constant_reassigned:{name}")
            problem.constants[name] = stmt.value
            problem.constant_order.append(name)
        elif isinstance(stmt, ast.FunctionDef):
            functions[stmt.name] = stmt
            problem.module_defs[stmt.name] = _function_free_names(stmt)
        elif isinstance(stmt, ast.ClassDef) and stmt.name == "Model":
            model = stmt
        elif isinstance(stmt, ast.ClassDef):
            problem.module_defs[stmt.name] = _free_names(stmt) | {
                n for base in stmt.bases + stmt.decorator_list for n in _names(base)}
    missing = [n for n in ("get_inputs", "get_init_inputs") if n not in functions]
    if model is None or missing:
        problem.issues.append("E1_static_parse:missing_model_or_input_functions")
        return problem, None
    _parse_model(problem, model)
    _parse_inputs(problem, functions["get_inputs"])
    _parse_init(problem, functions["get_init_inputs"])
    return problem, None


def _parse_model(problem, model):
    methods = {s.name: s for s in model.body if isinstance(s, ast.FunctionDef)}
    init, forward = methods.get("__init__"), methods.get("forward")
    if forward is None:
        problem.issues.append("E1_static_parse:no_forward")
        return
    if forward.args.vararg or forward.args.kwarg or forward.args.kwonlyargs:
        problem.issues.append("E5_tensor_input:forward_variadic_or_keyword_only")
    problem.forward_params = [a.arg for a in forward.args.args[1:]]
    problem.class_names = _free_names(model)
    if init is None:
        return
    for node in ast.walk(init):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id == "super":
            continue
        if (isinstance(func, ast.Attribute) and func.attr == "__init__" and isinstance(func.value, ast.Call)
                and isinstance(func.value.func, ast.Name) and func.value.func.id == "super"):
            continue
        name = _dotted(func) or type(func).__name__
        problem.init_calls.append(name)
        short = name.split(".")[-1]
        if name.startswith(("nn.", "torch.nn.")) and short in ALLOWED_NN_MODULES:
            continue
        problem.issues.append(f"E2_parameter_free:init_call:{name}")


def _parse_inputs(problem, fn):
    local_nodes, returned = {}, None
    for stmt in fn.body:
        if _is_docstring(stmt):
            continue
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id not in local_nodes and returned is None):
            local_nodes[stmt.targets[0].id] = stmt.value
            continue
        if isinstance(stmt, ast.Return) and isinstance(stmt.value, (ast.List, ast.Tuple)) and returned is None:
            returned = stmt.value.elts
            continue
        problem.issues.append("E3_inputs_expressible:unsupported_statement_in_get_inputs")
        return
    if returned is None:
        problem.issues.append("E3_inputs_expressible:no_returned_list")
        return
    env, _ = _constant_env(problem, {})
    for position, element in enumerate(returned):
        node = local_nodes.get(element.id, element) if isinstance(element, ast.Name) else element
        if (isinstance(node, ast.Call) and _dotted(node.func) in {"torch.rand", "torch.randn"}
                and not node.keywords):
            problem.inputs.append({"kind": "tensor", "position": position,
                                   "distribution": TENSOR_CONSTRUCTORS[node.func.attr],
                                   "constructor": _dotted(node.func), "dims": list(node.args)})
            continue
        try:
            value = _static_eval(node, env)
        except _Unsupported:
            problem.issues.append(f"E3_inputs_expressible:input_{position}:{ast.unparse(element)}")
            continue
        if type(value) not in {int, float} or not math.isfinite(value):
            problem.issues.append(f"E3_inputs_expressible:input_{position}:non_numeric_scalar")
            continue
        problem.inputs.append({"kind": "scalar", "position": position, "value": value})
    kinds = [item["kind"] for item in problem.inputs]
    if "tensor" not in kinds:
        problem.issues.append("E5_tensor_input:no_tensor_input")
    elif "scalar" in kinds and kinds.index("scalar") < len(kinds) - kinds[::-1].index("tensor") - 1:
        problem.issues.append("E5_tensor_input:scalar_before_tensor")
    if len(problem.inputs) == len(returned) and len(returned) > len(problem.forward_params):
        problem.issues.append("E5_tensor_input:more_inputs_than_forward_parameters")


def _parse_init(problem, fn):
    body = [s for s in fn.body if not _is_docstring(s)]
    if len(body) != 1 or not isinstance(body[0], ast.Return) or not isinstance(body[0].value, (ast.List, ast.Tuple)):
        problem.issues.append("E4_static_init_inputs:not_a_single_returned_list")
        return
    env, _ = _constant_env(problem, {})
    for element in body[0].value.elts:
        try:
            _static_eval(element, env)
        except _Unsupported as exc:
            problem.issues.append(f"E4_static_init_inputs:{exc}")
            return
    problem.init_nodes = list(body[0].value.elts)


def _constant_env(problem, overrides):
    env, failed = {}, set()
    for name in problem.constant_order:
        if name in overrides:
            env[name] = overrides[name]
            continue
        try:
            env[name] = _static_eval(problem.constants[name], env)
        except _Unsupported:
            failed.add(name)
            env.pop(name, None)
    return env, failed


def _closure(problem, names):
    seen, stack = set(), list(names)
    while stack:
        name = stack.pop()
        if name in seen or name not in problem.constants:
            continue
        seen.add(name)
        stack.extend(_names(problem.constants[name]))
    return seen


def model_module_reads(problem) -> set[str]:
    """Module names the Model can reach: its own reads, plus everything read by
    module constants (derived constants, lambdas) and module-level functions or
    classes it reaches, transitively. Used by rule E6."""
    reads, stack = set(), list(problem.class_names)
    while stack:
        name = stack.pop()
        if name in reads:
            continue
        reads.add(name)
        if name in problem.constants:
            stack.extend(_names(problem.constants[name]))
        if name in problem.module_defs:
            stack.extend(problem.module_defs[name])
    return reads


def _leaves(problem, names):
    return {n for n in _closure(problem, names) if not _names(problem.constants[n])}


def input_shapes(problem, overrides=None):
    env, _ = _constant_env(problem, overrides or {})
    shapes = []
    for item in problem.inputs:
        if item["kind"] != "tensor":
            continue
        dims = []
        for node in item["dims"]:
            target = node.value if isinstance(node, ast.Starred) else node
            try:
                value = _static_eval(target, env)
            except _Unsupported as exc:
                return None, f"shape is not static: {exc}"
            values = list(value) if isinstance(node, ast.Starred) else [value]
            if any(type(v) is not int or v < 0 for v in values):
                return None, "shape dims must be nonnegative integers"
            dims.extend(values)
        shapes.append(dims)
    return shapes, None


def init_inputs(problem):
    env, _ = _constant_env(problem, {})
    try:
        values = [_static_eval(node, env) for node in problem.init_nodes]
    except _Unsupported as exc:
        return None, str(exc)
    return [list(v) if isinstance(v, tuple) else v for v in values], None


def scalable_symbols(problem):
    dims_names = set()
    for item in problem.inputs:
        if item["kind"] == "tensor":
            for node in item["dims"]:
                dims_names |= _names(node)
    init_names = set()
    for node in problem.init_nodes:
        init_names |= _names(node)
    fixed = _closure(problem, init_names)
    env, _ = _constant_env(problem, {})
    symbols = []
    for name in problem.constant_order:
        if name in _leaves(problem, dims_names) and name not in fixed and name in env:
            value = env[name]
            if type(value) is int or (isinstance(value, tuple) and all(type(v) is int for v in value)):
                symbols.append(name)
    return symbols


def _halve(value):
    smaller = value // 2
    if value % 2 == 1 and smaller % 2 == 0:
        smaller += 1
    return smaller


def reduce_shapes(problem, budget: int):
    """Apply the predeclared halving rule; return (overrides, shapes) or an error."""
    symbols = scalable_symbols(problem)
    env, _ = _constant_env(problem, {})
    overrides = {name: env[name] for name in symbols}
    for _ in range(10_000):
        shapes, error = input_shapes(problem, overrides)
        if error:
            return None, error
        if sum(math.prod(s) for s in shapes) <= budget:
            return {"overrides": overrides, "shapes": shapes}, None
        best = None
        for name in symbols:
            values = overrides[name] if isinstance(overrides[name], tuple) else (overrides[name],)
            for index, value in enumerate(values):
                if value > 1 and (best is None or value > best[2]):
                    best = (name, index, value)
        if best is None:
            return None, "no scalable symbol can shrink further"
        name, index, value = best
        if isinstance(overrides[name], tuple):
            items = list(overrides[name])
            items[index] = _halve(value)
            overrides[name] = tuple(items)
        else:
            overrides[name] = _halve(value)
    return None, "reduction did not converge"


def categorize(filename: str, rule: dict) -> str:
    stem = Path(filename).stem
    for category, pattern in rule["categories"]["order"]:
        if re.search(pattern, stem, flags=re.IGNORECASE):
            return category
    return "uncategorized"


def task_id_for(problem) -> str:
    slug = re.sub(r"[^0-9a-z]+", "_", problem.name.lower()).strip("_")
    return f"kb_l1_{problem.problem_id}_{slug}"


def assess(problem, rule: dict) -> dict[str, Any]:
    """Eligibility row for the manifest (JSON-serializable)."""
    reasons = list(problem.issues)
    row = {"problem_file": problem.filename, "problem_id": problem.problem_id,
           "sha256": problem.sha256, "category": categorize(problem.filename, rule)}
    actual, error = input_shapes(problem) if not reasons else (None, None)
    if error:
        reasons.append(f"E3_inputs_expressible:{error}")
    reduced = None
    if not reasons:
        symbols = scalable_symbols(problem)
        # E6: any constant the Model reaches whose value depends on a scaled
        # symbol (directly, through a derived constant, or via a module-level
        # helper) would change under reduction while the reference keeps it.
        referenced = sorted(set(symbols) & model_module_reads(problem))
        if referenced:
            reasons.append("E6_shape_constants_private_to_inputs:" + ",".join(referenced))
    if not reasons:
        reduced, error = reduce_shapes(problem, rule["reduced_size"]["budget_input_elements_per_case"])
        if error:
            reasons.append(f"E7_reduced_size_feasible:{error}")
    row["eligible"] = not reasons
    row["reasons"] = reasons
    if actual is not None:
        row["actual_input_shapes"] = actual
        row["actual_input_elements"] = sum(math.prod(s) for s in actual)
    if reduced is not None:
        row["reduced_input_shapes"] = reduced["shapes"]
        row["reduced_input_elements"] = sum(math.prod(s) for s in reduced["shapes"])
        env, _ = _constant_env(problem, {})
        row["scaled_symbols"] = {
            name: {"actual": _jsonable(env[name]), "reduced": _jsonable(value)}
            for name, value in reduced["overrides"].items() if value != env[name]}
    return row


def _jsonable(value):
    return list(value) if isinstance(value, tuple) else value


def select(rows: list[dict[str, Any]], rule: dict) -> list[dict[str, Any]]:
    """Mark status on copies of the rows by the per-category cap."""
    cap = rule["selection"]["per_category_cap"]
    rows = sorted(copy.deepcopy(rows), key=lambda r: r["problem_id"])
    taken: dict[str, int] = {}
    for row in rows:
        if not row["eligible"]:
            row["status"] = "excluded"
        elif taken.get(row["category"], 0) < cap:
            taken[row["category"]] = taken.get(row["category"], 0) + 1
            row["status"] = "selected"
        else:
            row["status"] = "eligible_not_selected_by_cap"
    return rows


def trial_seed(commit: str, filename: str, trial: int) -> int:
    digest = hashlib.sha256(f"kernelbench:{commit}:{filename}:{trial}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def reference_text(problem, commit: str) -> str:
    """Upstream bytes unchanged, then the generated wrapper."""
    upstream = problem.source.decode("utf-8")
    return (upstream + "\n\n" + ADAPTER_MARKER + "\n"
            f"# Everything above this marker is KernelBench {problem.filename} at commit\n"
            f"# {commit}, sha256 {problem.sha256}, unmodified (MIT License).\n"
            f"def {REFERENCE_SYMBOL}(*inputs, **scalars):\n"
            f"    \"\"\"Reference mode pytorch_eager: Model(*get_init_inputs()) applied to the case inputs.\"\"\"\n"
            f"    return Model(*get_init_inputs())(*inputs, **scalars)\n")


def upstream_prefix(text: str) -> bytes | None:
    """Recover the upstream bytes from a generated reference file (for pin checks)."""
    index = text.rfind("\n\n" + ADAPTER_MARKER + "\n")
    if index < 0:
        return None
    prefix = text[:index]
    return prefix.encode("utf-8")


def _tensor_arg(item, shape):
    spec = {"shape": list(shape), "dtype": "float32", "distribution": item["distribution"]}
    if item["distribution"] == "uniform":
        spec.update({"low": 0, "high": 1})
    return spec


def build_task(problem, row: dict[str, Any], commit: str, *, actual_size: bool, trials: int) -> dict[str, Any]:
    shapes = row["actual_input_shapes"] if actual_size else row["reduced_input_shapes"]
    tensors = [item for item in problem.inputs if item["kind"] == "tensor"]
    scalars = {problem.forward_params[item["position"]]: item["value"]
               for item in problem.inputs if item["kind"] == "scalar"}
    task_id = task_id_for(problem)
    init_values, _ = init_inputs(problem)
    params = ", ".join(problem.forward_params)
    cases = []
    for trial in range(trials):
        cases.append({"id": f"{'actual' if actual_size else 'reduced'}_trial{trial}",
                      "seed": trial_seed(commit, problem.filename, trial),
                      "args": [_tensor_arg(item, shape) for item, shape in zip(tensors, shapes)],
                      "kwargs": dict(scalars)})
    size_note = ("KernelBench's own input shapes" if actual_size else
                 "reduced input shapes (predeclared halving rule; KernelBench's shapes are in kernelbench.actual_input_shapes)")
    return {
        "id": task_id,
        "description": (f"{ENTRY_POINT}({params}): reproduce Model(*get_init_inputs()).forward({params}) "
                        f"from KernelBench level 1 problem {problem.problem_id} ({problem.name}); the full "
                        f"upstream program is the reference source. Inputs are float32; cases use {size_note}. "
                        "Return the same structure, shape, dtype and device as the reference and do not modify inputs."
                        + (f" Scalar inputs arrive as keyword arguments {sorted(scalars)}." if scalars else "")),
        "reference": {"path": f"{REFERENCE_DIR_REL}/{task_id}.py", "symbol": REFERENCE_SYMBOL},
        "entry_point": ENTRY_POINT,
        "atol": KERNELBENCH_PROTOCOL["tolerance"]["fp32"],
        "rtol": KERNELBENCH_PROTOCOL["tolerance"]["fp32"],
        "observe_args": [],
        "family": f"kernelbench_{row['category']}",
        "cases": cases,
        "kernelbench": {
            "repository": KERNELBENCH_URL, "commit": commit, "level": 1,
            "problem_id": problem.problem_id, "problem_file": f"KernelBench/level1/{problem.filename}",
            "upstream_sha256": problem.sha256, "category": row["category"],
            "init_inputs": init_values, "forward_parameters": problem.forward_params,
            "input_constructors": [item.get("constructor", "literal") for item in problem.inputs],
            "actual_input_shapes": row["actual_input_shapes"],
            "actual_input_elements": row["actual_input_elements"],
            "case_size": "actual" if actual_size else "reduced",
            "scaled_symbols": {} if actual_size else row.get("scaled_symbols", {}),
            "reference_mode": KERNELBENCH_PROTOCOL["reference_mode"]["value"],
            "precision": "fp32",
            "input_values_note": "Same distributions as get_inputs, generated by the TritonGym case seed; values differ from KernelBench's torch.manual_seed stream.",
        },
    }


def scan_problems(problem_dir: str | Path):
    """Read every level-1 file as bytes (sorted by problem id)."""
    directory = Path(problem_dir)
    if not directory.is_dir():
        return None, f"not a directory: {directory}"
    problems = []
    for path in sorted(directory.glob("*.py"), key=lambda p: (int(p.name.split("_")[0]) if p.name.split("_")[0].isdigit() else 10**9, p.name)):
        problem, error = parse_problem(path.name, path.read_bytes())
        if error:
            return None, error
        problems.append(problem)
    if not problems:
        return None, f"no problem files under {directory}"
    return problems, None


def build_bundle(kernelbench_root: str | Path, *, rule_path: str | Path = RULE_PATH,
                 expected_commit: str | None = PINNED_COMMIT, overlap_review: dict | None = None,
                 tritongym_catalog: list[dict] | None = None, pinned_files: dict | None = None):
    """Everything the build script writes, as in-memory text keyed by repo-relative path.

    At PINNED_COMMIT the checkout's bytes are verified against the committed
    table in ``kernelbench_pinned_files.json`` (or ``pinned_files`` if given).
    """
    root = Path(kernelbench_root)
    loaded, error = load_rule(rule_path)
    if error:
        return None, error
    rule = loaded["rule"]
    commit, error = read_git_head(root)
    if error:
        return None, error
    if expected_commit is not None and commit != expected_commit:
        return None, f"KernelBench checkout is at {commit}, pinned {expected_commit}"
    if pinned_files is None and commit == PINNED_COMMIT:
        pinned_files, error = load_pinned_files()
        if error:
            return None, error
    if pinned_files is not None:
        _, error = verify_pinned_files(root, pinned_files)
        if error:
            return None, error
    license_path = root / "LICENSE"
    if not license_path.is_file():
        return None, "KernelBench LICENSE is missing"
    license_bytes = license_path.read_bytes()
    license_head = license_bytes.decode("utf-8", "replace").strip().splitlines()[0]
    problems, error = scan_problems(root / "KernelBench/level1")
    if error:
        return None, error
    by_file = {p.filename: p for p in problems}
    rows = select([assess(p, rule) for p in problems], rule)
    trials = 5
    files: dict[str, str] = {}
    reduced_tasks, actual_tasks = [], []
    for row in rows:
        if row["status"] != "selected":
            continue
        problem = by_file[row["problem_file"]]
        row["task_id"] = task_id_for(problem)
        files[f"{REFERENCE_DIR_REL}/{row['task_id']}.py"] = reference_text(problem, commit)
        reduced_tasks.append(build_task(problem, row, commit, actual_size=False, trials=trials))
        actual_tasks.append(build_task(problem, row, commit, actual_size=True, trials=trials))
    source = {"repository": KERNELBENCH_URL, "commit": commit, "commit_date": PINNED_COMMIT_DATE
              if commit == PINNED_COMMIT else None,
              "license": license_head, "license_sha256": sha256_bytes(license_bytes),
              "level1_problem_count": len(problems)}
    common = {"schema_version": 1, "pack_kind": "external_transfer", "source": source,
              "selection_rule_sha256": loaded["sha256"],
              "kernelbench_protocol": KERNELBENCH_PROTOCOL, "tritongym_protocol": TRITONGYM_PROTOCOL,
              "family_policy": "Families are KernelBench categories; overlap with TritonGym tasks is in overlap.json."}
    reduced_pack = {"protocol_version": REDUCED_PROTOCOL, **common,
                    "purpose": "CPU-checkable reduced-size transfer cases. Not KernelBench's workload; no timing claims.",
                    "tasks": reduced_tasks}
    actual_pack = {"protocol_version": ACTUAL_PROTOCOL, **common,
                   "purpose": "KernelBench's own shapes for GPU runs. Most cases exceed TritonGym's default "
                              f"{TRITONGYM_DEFAULT_MAX_INPUT_ELEMENTS} input-element limit; raising it is a separate, recorded decision.",
                   "tasks": actual_tasks}
    files["benchmark/transfer/kernelbench/level1_reduced.json"] = _dump(reduced_pack)
    files["benchmark/transfer/kernelbench/level1_actual.json"] = _dump(actual_pack)
    manifest = {"schema_version": 1, "source": source, "selection_rule": str(Path(rule_path).relative_to(REPO_ROOT))
                if Path(rule_path).resolve().is_relative_to(REPO_ROOT) else str(rule_path),
                "selection_rule_sha256": loaded["sha256"],
                "kernelbench_protocol": KERNELBENCH_PROTOCOL, "tritongym_protocol": TRITONGYM_PROTOCOL,
                "counts": _counts(rows),
                "status_fields": {"specified": "pack builds and loads; references match pinned upstream bytes",
                                  "cpu_checked_reduced": "CPU reference health on the reduced pack (CI test)",
                                  "cpu_checked_actual_size": False, "gpu_reference_checked": False,
                                  "gpu_oracle_checked": "not_applicable (no oracle)", "timing_qualified": False,
                                  "frozen_policy_run": False},
                "problems": rows}
    files["benchmark/transfer/kernelbench/manifest.json"] = _dump(manifest)
    if overlap_review is not None and tritongym_catalog is not None:
        table, error = overlap_table(rows, overlap_review, tritongym_catalog)
        if error:
            return None, error
        files["benchmark/transfer/kernelbench/overlap.json"] = _dump(table)
    return {"files": files, "rows": rows, "commit": commit}, None


def _counts(rows):
    counts = {"total": len(rows)}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    by_reason: dict[str, int] = {}
    for row in rows:
        for reason in row["reasons"]:
            key = reason.split(":")[0]
            by_reason[key] = by_reason.get(key, 0) + 1
    counts["exclusion_rule_hits"] = dict(sorted(by_reason.items()))
    return counts


def _dump(value) -> str:
    return json.dumps(value, indent=2, allow_nan=False) + "\n"


# ---------------------------------------------------------------------------
# Overlap review
# ---------------------------------------------------------------------------

def tritongym_catalog(repo_root: str | Path = REPO_ROOT):
    """Every TritonGym task/operator that a KernelBench problem could duplicate."""
    root = Path(repo_root)
    entries = []
    for pack in ("pilot", "development", "performance"):
        path = root / f"benchmark/taskpacks/{pack}.json"
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            return None, f"cannot read {path}: {exc}"
        for task in data["tasks"]:
            entries.append({"id": f"{pack}:{task['id']}", "kind": "task_pack", "family": task.get("family"),
                            "text": "\n".join([task["id"], task["reference"]["symbol"], *task.get("legacy_sources", [])])})
    for directory in ("data_v2", "data_ood_v2", "data_dsl_v2"):
        path = root / f"benchmark/{directory}/benchmark.json"
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            return None, f"cannot read {path}: {exc}"
        for name, entry in data.items():
            torch_source = (entry.get("torch_operator") if isinstance(entry, dict) else None) or ""
            # Operator name plus the names of functions its PyTorch reference defines.
            defined = re.findall(r"^\s*(?:def|class)\s+(\w+)", torch_source, flags=re.MULTILINE)
            text = "\n".join([name, *defined])
            entries.append({"id": f"legacy_{directory}:{name}", "kind": "legacy_operator", "family": None, "text": text})
    return entries, None


def overlap_table(rows, review: dict, catalog: list[dict]):
    """Classify every selected problem against the TritonGym catalog.

    ``review`` maps KernelBench problem files to {"contract", "scan_patterns",
    "matches": {catalog_id: {"relation", "note"}}}. Relations: same_contract,
    close_variant (counted as overlapping), reviewed_distinct. A scan hit
    without a reviewed relation is ``needs_review`` and the table is incomplete.
    """
    by_id = {entry["id"]: entry for entry in catalog}
    problems, missing = [], []
    for row in rows:
        if row["status"] != "selected":
            continue
        entry = review.get(row["problem_file"])
        if entry is None:
            missing.append(row["problem_file"])
            continue
        hits = set()
        for pattern in entry["scan_patterns"]:
            regex = re.compile(pattern, flags=re.IGNORECASE)
            hits |= {c["id"] for c in catalog if regex.search(c["text"])}
        matches = []
        for cid in sorted(hits | set(entry["matches"])):
            if cid not in by_id:
                return None, f"{row['problem_file']}: reviewed id {cid} is not in the TritonGym catalog"
            reviewed = entry["matches"].get(cid)
            matches.append({"tritongym": cid, "scan_hit": cid in hits,
                            "relation": reviewed["relation"] if reviewed else "needs_review",
                            "note": reviewed.get("note", "") if reviewed else ""})
        relations = {m["relation"] for m in matches}
        if "needs_review" in relations:
            classification = "needs_review"
        elif relations & {"same_contract", "close_variant"}:
            classification = "overlapping"
        else:
            classification = "disjoint"
        strongest = next((r for r in ("needs_review", "same_contract", "close_variant") if r in relations), "none")
        problems.append({"problem_file": row["problem_file"], "task_id": row.get("task_id"),
                         "strongest_relation": strongest,
                         "contract": entry["contract"], "classification": classification,
                         "tritongym_family": entry.get("tritongym_family"),
                         "scan_patterns": entry["scan_patterns"], "matches": matches})
    if missing:
        return None, "no overlap review for selected problems: " + ", ".join(missing)
    summary = {}
    for item in problems:
        summary[item["classification"]] = summary.get(item["classification"], 0) + 1
    summary["with_same_contract_match"] = sum(1 for p in problems if p["strongest_relation"] == "same_contract")
    summary["close_variant_only"] = sum(1 for p in problems if p["strongest_relation"] == "close_variant")
    family_summary = {"shares_development_family": sum(1 for p in problems if p["tritongym_family"]),
                      "no_development_family": sum(1 for p in problems if not p["tritongym_family"])}
    return {"schema_version": 1,
            "meaning": ("overlapping = same mathematical contract or close variant of a TritonGym development/"
                        "performance task or legacy operator; such a problem is not independent transfer. "
                        "disjoint = no reviewed match among the scanned catalog; this is not a pretraining-"
                        "contamination claim."),
            "family_meaning": ("tritongym_family names the development-pack family of the same broad operator "
                               "class; a problem without one is an unseen family relative to the development pack."),
            "catalog_size": len(catalog), "summary": summary, "family_summary": family_summary,
            "problems": problems}, None


# ---------------------------------------------------------------------------
# KernelBench-format candidates and KernelBench's own metric definitions
# ---------------------------------------------------------------------------

def modelnew_candidate_source(source: str, init_values: list):
    """Wrap a KernelBench ``class ModelNew`` submission as a TritonGym entry point."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return None, f"candidate does not parse: {exc}"
    if not any(isinstance(s, ast.ClassDef) and s.name == "ModelNew" for s in tree.body):
        return None, "candidate defines no top-level class ModelNew"
    literal = repr(list(init_values))
    try:
        if ast.literal_eval(literal) != list(init_values):
            raise ValueError("round trip changed the values")
    except (ValueError, SyntaxError) as exc:
        return None, f"init inputs are not Python literals: {exc}"
    wrapper = (f"\n\n_TRITONGYM_INIT_INPUTS = {literal}\n_TRITONGYM_MODEL = None\n\n"
               f"def {ENTRY_POINT}(*inputs, **scalars):\n"
               "    global _TRITONGYM_MODEL\n"
               "    if _TRITONGYM_MODEL is None:\n"
               "        _TRITONGYM_MODEL = ModelNew(*_TRITONGYM_INIT_INPUTS)\n"
               "    device = next((x.device for x in inputs if hasattr(x, 'device')), None)\n"
               "    model = _TRITONGYM_MODEL if device is None else _TRITONGYM_MODEL.to(device)\n"
               "    return model(*inputs, **scalars)\n")
    return source + wrapper, None


def kernelbench_allclose(reference, candidate, tolerance: float):
    """KernelBench's correctness rule for one trial (shape, then torch.allclose)."""
    import torch
    if not torch.is_tensor(reference) or not torch.is_tensor(candidate):
        return None, "KernelBench compares a single tensor output"
    if reference.shape != candidate.shape:
        return False, None
    try:
        return bool(torch.allclose(reference, candidate, atol=tolerance, rtol=tolerance)), None
    except RuntimeError as exc:
        return None, f"allclose failed: {exc}"


def fast_p(rows: list[dict[str, Any]], p: float):
    """KernelBench fast_p over all scheduled problems; incorrect/failed count as misses.

    Each row needs ``correct`` (bool) and, when correct, ``reference_ms`` and
    ``candidate_ms`` measured with the same method. Rows missing timing while
    correct are an error rather than a silent miss.
    """
    if not rows:
        return None, "fast_p needs at least one scheduled problem"
    hits = 0
    for row in rows:
        if not row.get("correct"):
            continue
        ref, new = row.get("reference_ms"), row.get("candidate_ms")
        if type(ref) not in {int, float} or type(new) not in {int, float} or ref <= 0 or new <= 0:
            return None, f"correct row {row.get('problem_file')} lacks positive timings"
        hits += (ref / new) > p
    return hits / len(rows), None
