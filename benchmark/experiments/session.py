"""Public-only execution, charged attempts, and durable experiment evidence.

The session coordinates trusted harness code; it is not a security sandbox.
Candidate execution retains the taskpack checker's subprocess boundary.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import platform
import time

import torch

from benchmark.taskpacks import core
from . import profiling as profile_tools


class SessionError(RuntimeError):
    pass


class BudgetExceeded(SessionError):
    def __init__(self, resource):
        self.resource = resource
        super().__init__(f"{resource} budget exhausted")


class ModelCallError(SessionError):
    def __init__(self, kind, status_code=None):
        self.kind, self.status_code = kind, status_code
        super().__init__(f"model call failed ({kind})")


class EvaluationError(SessionError):
    pass


class IdentityChanged(SessionError):
    pass


LIMITS = ("max_model_calls", "max_evaluation_batches", "max_individual_case_checks")
SENSITIVE_KEYS = {"api_key", "apikey", "authorization", "password", "secret", "access_token"}


def _json_copy(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _reject_credentials(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key.lower().replace("-", "_") in SENSITIVE_KEYS:
                raise ValueError("backend identity must not contain credentials")
            _reject_credentials(child)
    elif isinstance(value, list):
        for child in value:
            _reject_credentials(child)


def _runtime(device):
    result = {"python": platform.python_version(), "torch": str(torch.__version__),
              "device": device, "cuda_runtime": torch.version.cuda}
    try:
        result["triton"] = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        result["triton"] = None
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        result.update(gpu=props.name, compute_capability=[props.major, props.minor],
                      gpu_memory_bytes=props.total_memory)
    return result


def _backend_redact_env(backend):
    name = getattr(backend, "api_key_env", None)
    return list(core.normalize_redact_env(()) if name is None else core.normalize_redact_env((name,)))


def _prepare(pack_path, task_id, backend, limits, run_id, *, device, timeout, metadata, profiling=None):
    if not isinstance(limits, dict) or set(limits) != set(LIMITS):
        raise ValueError("limits must specify model calls, evaluation batches, and individual case checks")
    if any(type(limits[key]) is not int or limits[key] < 1 for key in LIMITS):
        raise ValueError("limits must be positive integers")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a nonempty string")
    if type(timeout) not in {int, float} or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("requested device is unavailable or unsupported")
    pack_path = Path(pack_path).resolve()
    before = pack_path.read_bytes()
    pack = core.load_pack(pack_path)
    task = core.load_task(pack, task_id)
    public = core.public_task(task, pack["protocol_version"])
    if before != pack_path.read_bytes():
        raise IdentityChanged("pack changed while loading")
    source = inspect.getsourcefile(type(backend))
    if source is None or not Path(source).is_file():
        raise ValueError("backend must have an inspectable source file")
    backend_identity = _json_copy(backend.identity())
    if not isinstance(backend_identity, dict):
        raise ValueError("backend identity must be an object")
    _reject_credentials(backend_identity)
    metadata = {} if metadata is None else _json_copy(metadata)
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    _reject_credentials(metadata)
    files = {"pack": pack_path, "reference": core.REPO_ROOT / task["reference"]["path"],
             "checker": Path(core.__file__), "session": Path(__file__), "backend": Path(source)}
    profile_identity = profile_tools.prepare(profiling, device=device)
    if profile_identity is not None:
        files.update({"profile_" + name: path for name, path in profile_tools.source_paths().items()})
    hashes = {key: _file_hash(path) for key, path in files.items()}
    if hashes["pack"] != hashlib.sha256(before).hexdigest() or hashes["reference"] != public["reference_sha256"]:
        raise IdentityChanged("sources changed while loading")
    identity = {"schema_version": 1, "run_id": run_id, "task_id": task_id,
                "protocol_version": pack["protocol_version"],
                "public_case_ids": [case["id"] for case in task["cases"]],
                "task_definition_sha256": public["task_definition_sha256"],
                "reference_sha256": hashes["reference"], "pack_sha256": hashes["pack"],
                "checker_sha256": hashes["checker"], "session_sha256": hashes["session"],
                "backend_source_sha256": hashes["backend"], "backend": backend_identity,
                "redact_env": _backend_redact_env(backend),
                "runtime": _runtime(device), "limits": copy.deepcopy(limits),
                "timeout": timeout, "metadata": metadata}
    if profile_identity is not None:
        identity["profiling"] = profile_identity
    return identity, task, public, files, hashes


def session_identity(pack_path, task_id, backend, limits, run_id, *, device="cpu",
                     timeout=30, metadata=None, profiling=None):
    """Compute resume identity without creating files or calling the backend."""
    return _prepare(pack_path, task_id, backend, limits, run_id, device=device,
                    timeout=timeout, metadata=metadata, profiling=profiling)[0]


class ExperimentSession:
    def __init__(self, pack_path, task_id, backend, limits, output_dir, run_id, *,
                 device="cpu", timeout=30, metadata=None, profiling=None):
        prepared = _prepare(pack_path, task_id, backend, limits, run_id, device=device,
                            timeout=timeout, metadata=metadata, profiling=profiling)
        self._identity, self._task, self._public, self._files, self._hashes = prepared
        self._backend = backend
        self._limits = copy.deepcopy(limits)
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=False)
        (self.output_dir / "candidates").mkdir()
        self._trace = self.output_dir / "trace.jsonl"
        self._started = time.monotonic()
        self._ended = None
        self._sequence = 0
        self._finished = False
        self._terminal_failure = None
        self._checks = {}
        self._profiles = {}
        self._profile_config = copy.deepcopy(profiling)
        self._profile_usage = None
        if profiling is not None:
            (self.output_dir / "profiles").mkdir()
            (self.output_dir / "profiles/oracle.py").write_text(profiling["oracle_code"], encoding="utf-8")
            self._profile_usage = profile_tools.empty_usage(self._identity["profiling"], len(self._task["cases"]))
        self._usage = {key: 0 for key in (
            "model_calls", "model_calls_failed", "evaluation_batches", "individual_case_checks",
            "case_results_returned", "evaluation_failures", "known_input_tokens",
            "known_output_tokens", "known_reasoning_tokens", "input_tokens_unknown_calls",
            "output_tokens_unknown_calls", "reasoning_tokens_unknown_calls",
        )}
        self._returned_models = set()
        self._emit("session_started", identity=self.identity, identity_sha256=_digest(self._identity))

    @property
    def identity(self):
        return copy.deepcopy(self._identity)

    @property
    def profiling_enabled(self):
        return self._profile_usage is not None

    def _emit(self, event, **payload):
        record = {"sequence": self._sequence, "event": event,
                  "elapsed_seconds": time.monotonic() - self._started, **payload}
        encoded = json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
        with self._trace.open("a", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        self._sequence += 1

    def _assert_unchanged(self):
        try:
            changed = any(_file_hash(path) != self._hashes[key] for key, path in self._files.items())
        except OSError:
            changed = True
        if changed:
            raise IdentityChanged("run source files changed")
        if _json_copy(self._backend.identity()) != self._identity["backend"]:
            raise IdentityChanged("model backend configuration changed")
        if _backend_redact_env(self._backend) != self._identity["redact_env"]:
            raise IdentityChanged("backend credential environment configuration changed")
        if core.task_fingerprints(self._task)["task_definition_sha256"] != self._identity["task_definition_sha256"]:
            raise IdentityChanged("task definition changed")
        if self.profiling_enabled:
            oracle = self.output_dir / "profiles/oracle.py"
            if (not oracle.is_file() or _file_hash(oracle) != self._identity["profiling"]["oracle_sha256"]
                    or profile_tools.prepare(self._profile_config, device=self._identity["runtime"]["device"])
                    != self._identity["profiling"]):
                raise IdentityChanged("profiling configuration or oracle changed")

    def _ensure_open(self, *, allow_terminal=False):
        if self._finished:
            raise SessionError("session is already finished")
        self._assert_unchanged()
        if self._terminal_failure and not allow_terminal:
            raise EvaluationError("session has a terminal evaluator error")

    def _reserve(self, **amounts):
        for resource, amount in amounts.items():
            if self._usage[resource] + amount > self._limits["max_" + resource]:
                self._emit("budget_denied", resource=resource, required=amount)
                raise BudgetExceeded(resource)
        for resource, amount in amounts.items():
            self._usage[resource] += amount

    def task(self):
        self._ensure_open()
        return copy.deepcopy(self._public)

    def record_action(self, action, details=None):
        self._ensure_open(allow_terminal=True)
        if not isinstance(action, str) or not action:
            raise ValueError("action must be a nonempty string")
        details = {} if details is None else _json_copy(details)
        if not isinstance(details, dict):
            raise ValueError("action details must be an object")
        self._emit("action", action=action, details=details)

    def _account_tokens(self, usage):
        for key in ("input", "output", "reasoning"):
            value = usage.get(key + "_tokens")
            if value is None:
                self._usage[key + "_tokens_unknown_calls"] += 1
            else:
                self._usage["known_" + key + "_tokens"] += value

    def model(self, system, prompt, *, purpose="generate"):
        self._ensure_open()
        self._reserve(model_calls=1)
        attempt = self._usage["model_calls"]
        if not all(isinstance(value, str) for value in (system, prompt, purpose)) or not purpose:
            self._usage["model_calls_failed"] += 1
            self._emit("model_error", attempt=attempt, kind="invalid_request", backend_called=False)
            raise ModelCallError("invalid_request")
        self._emit("model_started", attempt=attempt, purpose=purpose, system=system, prompt=prompt)
        try:
            reply = self._backend.complete(system, prompt)
            if not isinstance(reply.text, str) or not isinstance(reply.usage, dict):
                raise ValueError("invalid model response")
            usage = _json_copy(reply.usage)
            for key, value in usage.items():
                if key.endswith("_tokens") and value is not None and (type(value) is not int or value < 0):
                    raise ValueError("invalid token usage")
            values = {key: getattr(reply, key) for key in ("model", "response_id", "stop_reason")}
            if any(value is not None and not isinstance(value, str) for value in values.values()):
                raise ValueError("invalid model response metadata")
        except Exception as exc:
            self._usage["model_calls_failed"] += 1
            self._account_tokens({})
            status = getattr(exc, "status_code", None)
            status = status if type(status) is int else None
            kind = getattr(exc, "kind", type(exc).__name__)
            # Error classes/status are sufficient; provider or exception bodies
            # can contain credentials, headers, or other unrelated data.
            kind = kind if isinstance(kind, str) and kind.isidentifier() else type(exc).__name__
            self._emit("model_error", attempt=attempt, kind=kind, status_code=status, backend_called=True)
            raise ModelCallError(kind, status) from None
        self._account_tokens(usage)
        if reply.model is not None:
            self._returned_models.add(reply.model)
        self._emit("model_finished", attempt=attempt, purpose=purpose, text=reply.text, usage=usage, **values)
        self._assert_unchanged()
        return reply

    def _validate_report(self, report, digest):
        if not isinstance(report, dict) or type(report.get("all_correct")) is not bool:
            raise ValueError("checker returned an invalid report")
        if report.get("status") not in {"correct", "wrong", "compile_error", "runtime_error",
                                        "timeout", "reference_error", "evaluator_error"}:
            raise ValueError("checker returned an unknown status")
        if (report["status"] == "correct") != report["all_correct"]:
            raise ValueError("inconsistent checker status")
        expected = {"task_id": self._task["id"], "candidate_sha256": digest,
                    "protocol_version": self._identity["protocol_version"],
                    "task_definition_sha256": self._identity["task_definition_sha256"],
                    "reference_sha256": self._identity["reference_sha256"],
                    "device": self._identity["runtime"]["device"], "case_count": len(self._task["cases"])}
        if any(report.get(key) != value for key, value in expected.items()):
            raise ValueError("checker report identity differs")
        cases = report.get("cases")
        if not isinstance(cases, list) or any(not isinstance(case, dict) for case in cases):
            raise ValueError("invalid case results")
        ids = [case.get("case_id") for case in cases]
        allowed = [case["id"] for case in self._task["cases"]]
        if len(ids) != len(set(ids)) or any(name not in allowed for name in ids):
            raise ValueError("unknown or repeated public case result")
        if report["all_correct"] and (report.get("status") != "correct" or set(ids) != set(allowed)
                                       or any(case.get("status") != "correct" for case in cases)):
            raise ValueError("incomplete passing report")

    def check(self, code):
        self._ensure_open()
        self._reserve(evaluation_batches=1, individual_case_checks=len(self._task["cases"]))
        attempt = self._usage["evaluation_batches"]
        if not isinstance(code, str) or not code.strip():
            self._usage["evaluation_failures"] += 1
            self._emit("check_error", attempt=attempt, kind="invalid_source", checker_called=False)
            raise SessionError("candidate source must be a nonempty string")
        digest = core.code_sha256(code)
        path = self.output_dir / "candidates" / (digest + ".py")
        encoded = code.encode("utf-8")
        if path.exists():
            if path.read_bytes() != encoded:
                raise IdentityChanged("saved candidate source changed")
        else:
            with path.open("xb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
        self._emit("check_started", attempt=attempt, candidate_sha256=digest,
                   source_path=str(path.relative_to(self.output_dir)),
                   scheduled_case_ids=[case["id"] for case in self._task["cases"]])
        try:
            report = core.check_candidate(copy.deepcopy(self._task), code,
                                          protocol_version=self._identity["protocol_version"],
                                          device=self._identity["runtime"]["device"],
                                          timeout=self._identity["timeout"],
                                          redact_env=self._identity["redact_env"])
            report = _json_copy(report)
            self._validate_report(report, digest)
        except Exception as exc:
            report = {"status": "evaluator_error", "all_correct": False, "cases": [],
                      "task_id": self._task["id"], "candidate_sha256": digest,
                      "error_type": type(exc).__name__, "case_count": len(self._task["cases"])}
        if report["status"] == "evaluator_error" or report["status"] == "reference_error" \
                or any(case.get("status") == "reference_error" for case in report["cases"]):
            report["failure_class"] = "evaluator_error"
            self._terminal_failure = "evaluator_error"
        else:
            report["failure_class"] = None if report["all_correct"] else "candidate_error"
        self._usage["case_results_returned"] += len(report["cases"])
        self._usage["evaluation_failures"] += int(not report["all_correct"])
        self._checks[digest] = copy.deepcopy(report)
        # A fresh single invocation cannot undo a repeated-call failure for
        # unchanged source. Positive timings are stale after any new check.
        if self._profiles.get(digest, {}).get("candidate_correctness") is not False:
            self._profiles.pop(digest, None)
        self._emit("check_finished", attempt=attempt, report=report)
        self._assert_unchanged()
        return copy.deepcopy(report)

    def profile(self, candidate_sha256):
        """Profile a previously passing public candidate with a separate hard cap."""
        self._ensure_open()
        if not self.profiling_enabled:
            raise SessionError("profiling was not enabled for this run")
        identity = self._identity["profiling"]
        if self._profile_usage["profile_calls"] >= identity["max_profile_calls"]:
            self._emit("budget_denied", resource="profile_calls", required=1)
            raise BudgetExceeded("profile_calls")
        profile_tools.charge(self._profile_usage, identity, len(self._task["cases"]))
        attempt = self._profile_usage["profile_calls"]
        if (not isinstance(candidate_sha256, str) or candidate_sha256 not in self._checks
                or not self._checks[candidate_sha256]["all_correct"]
                or self._profiles.get(candidate_sha256, {}).get("candidate_correctness") is False):
            profile_tools.account_invalid(self._profile_usage)
            self._emit("profile_error", attempt=attempt, kind="invalid_candidate", profiler_called=False)
            raise SessionError("profile requires a publicly correct candidate checked in this run")
        path = self.output_dir / "candidates" / (candidate_sha256 + ".py")
        if not path.is_file() or _file_hash(path) != candidate_sha256:
            raise IdentityChanged("saved candidate source changed")
        self._emit("profile_started", attempt=attempt, candidate_sha256=candidate_sha256,
                   source_path=str(path.relative_to(self.output_dir)), oracle_path="profiles/oracle.py",
                   reservation=profile_tools.reservation(identity, len(self._task["cases"])))
        try:
            report = profile_tools.profile_function(identity)(
                copy.deepcopy(self._task), path.read_bytes().decode("utf-8"), self._profile_config["oracle_code"],
                protocol_version=self._identity["protocol_version"], device="cuda",
                settings=identity["settings"], timeout=identity["timeout"],
                max_input_elements=identity["max_input_elements"], redact_env=self._identity["redact_env"])
            report = _json_copy(report)
            failure = profile_tools.validate_report(report, self._identity, candidate_sha256)
        except Exception as exc:
            report = profile_tools.failure_report(self._identity, candidate_sha256, type(exc).__name__)
            failure = "evaluator_error"
        if failure:
            self._terminal_failure = failure
        profile_tools.account(self._profile_usage, report)
        self._profiles[candidate_sha256] = copy.deepcopy(report)
        self._emit("profile_finished", attempt=attempt, report=report)
        self._assert_unchanged()
        return copy.deepcopy(report)

    def snapshot(self):
        usage = copy.deepcopy(self._usage)
        for name in ("input", "output", "reasoning"):
            usage[name + "_tokens"] = (None if usage[name + "_tokens_unknown_calls"]
                                       else usage["known_" + name + "_tokens"])
        usage["remaining"] = {name: self._limits["max_" + name] - usage[name]
                              for name in ("model_calls", "evaluation_batches", "individual_case_checks")}
        usage["limits"] = copy.deepcopy(self._limits)
        usage["wall_seconds"] = (self._ended if self._ended is not None else time.monotonic()) - self._started
        usage["returned_models"] = sorted(self._returned_models)
        usage["terminal_status"] = self._terminal_failure
        if self.profiling_enabled:
            usage["profiling"] = profile_tools.snapshot(self._profile_usage)
        return usage

    def finish(self, code, *, status="completed"):
        self._ensure_open(allow_terminal=True)
        if not isinstance(status, str) or not status:
            raise ValueError("status must be a nonempty string")
        selected = None
        if code is not None:
            if not isinstance(code, str) or core.code_sha256(code) not in self._checks:
                raise SessionError("final selection must have been checked in this session")
            digest = core.code_sha256(code)
            path = self.output_dir / "candidates" / (digest + ".py")
            if not path.is_file() or path.read_bytes() != code.encode("utf-8"):
                raise IdentityChanged("saved candidate source changed")
            frozen = self.output_dir / "submission.py"
            with frozen.open("xb") as stream:
                stream.write(code.encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
            selected = {"candidate_sha256": digest, "source_path": str(path.relative_to(self.output_dir)),
                        "submission_path": "submission.py", "public_correct": profile_tools.selected_correct(
                            self._checks[digest], self._profiles.get(digest)),
                        "check": copy.deepcopy(self._checks[digest])}
            if digest in self._profiles:
                selected["profile"] = copy.deepcopy(self._profiles[digest])
        status = self._terminal_failure or status
        self._ended = time.monotonic()
        self._emit("session_finished", status=status,
                   selected_candidate_sha256=selected["candidate_sha256"] if selected else None,
                   usage=self.snapshot())
        result = {"schema_version": 1, "run_id": self._identity["run_id"], "status": status,
                  "identity": self.identity, "identity_sha256": _digest(self._identity),
                  "usage": self.snapshot(), "selected_candidate": selected,
                  "scored_submission": False, "private_evaluation": "not_run",
                  **profile_tools.selected_metadata(selected.get("profile") if selected else None),
                  "trace_sha256": _file_hash(self._trace)}
        temporary = self.output_dir / "result.json.tmp"
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.output_dir / "result.json")
        self._finished = True
        return result
