"""Execute a pinned public experiment plan with inspectable per-run evidence."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import sys

from benchmark.taskpacks import core
from scripts.plan_harness_experiments import digest
from .models import HTTPModelBackend, ModelReply
from . import leader_adapter, policies, policy_config as policy_configs, profiling as profile_tools
from . import typed_controller
from .session import ExperimentSession, IdentityChanged, session_identity


def _hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _reject_constant(value):
    raise ValueError("nonfinite JSON is not supported")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def read_json(path):
    return json.loads(Path(path).read_text(), parse_constant=_reject_constant,
                      object_pairs_hook=_unique_object)


def load_plan(plan_path, pack_path):
    """Reject edited or stale plans before any model can be called."""
    plan_path, pack_path = Path(plan_path), Path(pack_path)
    plan_bytes = plan_path.read_bytes()
    plan = read_json(plan_path)
    pack = core.load_pack(pack_path)
    if plan_bytes != plan_path.read_bytes():
        raise ValueError("plan changed while loading")
    if (not isinstance(plan, dict) or type(plan.get("schema_version")) is not int
            or plan["schema_version"] != 1 or plan.get("execution_status") != "not_run"):
        raise ValueError("unsupported experiment plan")
    if plan.get("pack_sha256") != _hash_file(pack_path) or plan.get("protocol_version") != pack["protocol_version"]:
        raise ValueError("plan does not match the current task pack")
    tasks = {task["id"]: task for task in pack["tasks"]}
    jobs = plan.get("jobs")
    partitions = plan.get("partitions")
    if not isinstance(jobs, list) or not jobs or not all(isinstance(job, dict) for job in jobs):
        raise ValueError("plan needs jobs")
    if (not isinstance(partitions, dict) or partitions.get("scope") != "entire_public_pack"
            or partitions.get("is_private_final_test") is not False):
        raise ValueError("only public development/selection plans are supported")
    split_for = {}
    family_split = {}
    for split in ("development", "selection_validation"):
        group = partitions.get(split)
        if not isinstance(group, dict) or not isinstance(group.get("task_ids"), list):
            raise ValueError("invalid family partition")
        names = group["task_ids"]
        if any(not isinstance(name, str) for name in names) or len(names) != len(set(names)) or any(name not in tasks for name in names):
            raise ValueError("unknown or repeated task in family partition")
        families = sorted({tasks[name].get("family") for name in names if tasks[name].get("family")})
        if group.get("families") != families:
            raise ValueError("family partition metadata differs from task pack")
        for name in names:
            if name in split_for:
                raise ValueError("task appears in both partitions")
            split_for[name] = split
            family = tasks[name].get("family")
            if family and family in family_split and family_split[family] != split:
                raise ValueError("operator family leaks across partitions")
            if family:
                family_split[family] = split
    if set(split_for) != set(tasks) or "development" not in split_for.values():
        raise ValueError("partition must cover the pack and leave development tasks")
    plan_id = digest({"jobs": [{k: v for k, v in job.items() if k != "run_id"} for job in jobs],
                      "partitions": partitions})[:20]
    if plan.get("plan_id") != plan_id:
        raise ValueError("plan fingerprint changed")
    seen = set()
    totals = {"runs": len(jobs), "max_model_calls": 0,
              "max_evaluation_batches": 0, "max_individual_case_checks": 0}
    for job in jobs:
        name = job.get("task")
        if not isinstance(name, str) or name not in tasks or job.get("method") not in policies.ALL_METHODS:
            raise ValueError("unknown planned task or method")
        task = tasks[name]
        repeat = job.get("repeat")
        if type(repeat) is not int or repeat < 1:
            raise ValueError("invalid repeat index")
        expected_id = f"{plan_id}-{name}-{job['method']}-r{repeat:03d}"
        if (job.get("run_id") != expected_id or expected_id in seen
                or re.fullmatch(r"[A-Za-z0-9_.-]+", expected_id) is None):
            raise ValueError("invalid or duplicate run id")
        seen.add(expected_id)
        if not isinstance(job.get("model"), str) or not job["model"].strip():
            raise ValueError("job must specify its model")
        seed = job.get("requested_model_seed")
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ValueError("invalid requested model seed")
        expected = {"pack_sha256": plan["pack_sha256"], **core.task_fingerprints(task),
                    "family": task.get("family"), "split": split_for[name],
                    "input_spec_sha256": digest(task["cases"]),
                    "public_case_ids": [case["id"] for case in task["cases"]],
                    "execution_status": "not_run"}
        if any(job.get(key) != value for key, value in expected.items()):
            raise ValueError("job is stale or differs from public task definition")
        limits = job.get("limits")
        keys = ("max_model_calls", "max_evaluation_batches", "max_individual_case_checks")
        if not isinstance(limits, dict) or set(limits) != set(keys) or any(
                type(limits[key]) is not int or limits[key] < 1 for key in keys):
            raise ValueError("invalid per-run limits")
        if limits["max_individual_case_checks"] != limits["max_evaluation_batches"] * len(task["cases"]):
            raise ValueError("case reservations do not match full evaluation batches")
        for key in keys:
            totals[key] += limits[key]
    if plan.get("reservation_totals") != totals:
        raise ValueError("plan reservation totals differ from jobs")
    scheduled_tasks = {job["task"] for job in jobs}
    if plan.get("public_input_specs") != {name: tasks[name]["cases"] for name in scheduled_tasks}:
        raise ValueError("plan input specs differ from the task pack")
    return plan


class ScriptedBackend:
    """Offline wiring fixture. Its outputs are not model-generated evidence."""

    def __init__(self, fixture_path, job):
        self.path = Path(fixture_path).resolve()
        fixture = read_json(self.path)
        if (not isinstance(fixture, dict) or fixture.get("schema_version") != 1
                or fixture.get("purpose") != "offline_smoke"):
            raise ValueError("scripted responses must be an offline_smoke fixture")
        candidates = fixture.get("candidates", {}).get(job["task"])
        if not isinstance(candidates, list) or not candidates or any(
                not isinstance(code, str) or not code.strip() for code in candidates):
            raise ValueError("fixture needs source candidates for every selected task")
        if job.get("requested_model_seed") is not None:
            raise ValueError("scripted fixture does not implement model seeds")
        self.candidates = list(candidates)
        self.job = dict(job)
        self.calls = 0
        self.generations = 0

    def identity(self):
        return {"provider": "scripted", "model": self.job["model"], "task": self.job["task"],
                "method": self.job["method"], "fixture_sha256": _hash_file(self.path),
                "usage_kind": "offline_fixture_no_provider_requests"}

    def complete(self, system, prompt):
        index = self.calls
        self.calls += 1
        if self.job["method"] == "leader":
            # Leader-SS analysis calls receive fixed text; generation calls cycle the candidates.
            if system == leader_adapter.ANALYZE_SYSTEM:
                text = "Offline fixture analysis: no model was called; consider checking the public contract."
            else:
                text = self.candidates[self.generations % len(self.candidates)]
                self.generations += 1
        elif self.job["method"] == "typed":
            decision = ({"action": "new_approach", "code": self.candidates[index], "reason": "offline wiring fixture"}
                        if index < len(self.candidates) else {"action": "stop", "reason": "fixture complete"})
            text = json.dumps(decision)
        elif self.job["method"] == "dynamic":
            decision = ({"action": "evaluate", "code": self.candidates[index], "reason": "offline wiring fixture"}
                        if index < len(self.candidates) else {"action": "stop", "reason": "fixture complete"})
            text = json.dumps(decision)
        else:
            text = self.candidates[index % len(self.candidates)]
        return ModelReply(text, {"input_tokens": None, "output_tokens": None, "reasoning_tokens": None},
                          model=self.job["model"], response_id=f"scripted-{self.calls}", stop_reason="fixture")


def _sources():
    paths = {path.stem: path for path in Path(__file__).parent.glob("*.py")}
    paths["planner"] = core.REPO_ROOT / "scripts/plan_harness_experiments.py"
    paths["historical_leader"] = core.REPO_ROOT / leader_adapter.HISTORICAL_SOURCE
    return {name: _hash_file(path) for name, path in sorted(paths.items())}


def _write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def resolve_policy_config(config, plan):
    """Return a non-default validated config and its hash, or (None, None).

    A configuration equal in behavior to the original default policy is
    normalized to None, so default runs keep their original identities.
    """
    if config is None:
        return None, None
    config, error = policy_configs.validate_policy_config(config)
    if error:
        raise ValueError(f"invalid policy config: {error}")
    if any(job["method"] == "leader" for job in plan["jobs"]):
        raise ValueError("policy configs cannot run Leader-SS jobs; Leader-SS keeps its frozen adapter configuration")
    methods = {job["method"] for job in plan["jobs"] if job["method"] in policy_configs.METHODS}
    if methods != {config["method"]}:
        raise ValueError(f"policy config for method {config['method']!r} cannot run plan methods {sorted(methods)}")
    if policy_configs.is_default(config):
        return None, None
    return config, policy_configs.policy_sha256(config)


def execute_plan(plan_path, pack_path, output_root, backend_factory, *, device="cpu",
                 timeout=30, resume=False, run_ids=None, execution_mode="model_experiment", profiling=None,
                 policy_config=None):
    from .report import comparison_signatures, read_completed_run, write_summary

    if execution_mode not in {"offline_smoke", "model_experiment"}:
        raise ValueError("unsupported execution mode")
    plan = load_plan(plan_path, pack_path)
    policy_config, policy_hash = resolve_policy_config(policy_config, plan)
    profiling = copy.deepcopy(profiling)
    if profiling is not None and (not isinstance(profiling, dict)
                                  or set(profiling) != {job["task"] for job in plan["jobs"]}
                                  or any(not isinstance(config, dict) for config in profiling.values())):
        raise ValueError("profiling must cover exactly the planned public tasks")
    profile_identities = (None if profiling is None else
                          {task: profile_tools.prepare(config, device=device) for task, config in profiling.items()})
    oracle_hashes = (None if profile_identities is None else
                     {task: identity["oracle_sha256"] for task, identity in profile_identities.items()})
    selected = set(run_ids) if run_ids is not None else {job["run_id"] for job in plan["jobs"]}
    if not selected or selected - {job["run_id"] for job in plan["jobs"]}:
        raise ValueError("select at least one known run id")
    selected_jobs = [job for job in plan["jobs"] if job["run_id"] in selected]
    if any(job["method"] == "leader" for job in plan["jobs"]):
        _, error = leader_adapter.historical_source_status()
        if error:
            raise ValueError(error)
    sources = _sources()
    plan_hash = _hash_file(plan_path)
    if read_json(plan_path) != plan:
        raise IdentityChanged("plan changed after validation")
    backends = {job["run_id"]: backend_factory(job) for job in plan["jobs"]}
    group = {"schema_version": 1, "plan_sha256": plan_hash, "pack_sha256": plan["pack_sha256"],
             "protocol_version": plan["protocol_version"], "source_sha256": sources,
             "execution_mode": execution_mode, "device": device, "timeout": timeout,
             "backends": {key: backend.identity() for key, backend in backends.items()}}
    if profiling is not None:
        group["profiling"] = profile_identities
    if policy_hash is not None:
        group["policy_config_sha256"] = policy_hash
    identities = {}
    metadata = {}
    common_signature = None
    backend_signatures = {}
    for job in plan["jobs"]:
        backend = backends[job["run_id"]]
        if backend.identity().get("model") != job["model"]:
            raise ValueError("backend model differs from planned model")
        is_scripted = backend.identity().get("provider") == "scripted"
        if is_scripted != (execution_mode == "offline_smoke"):
            raise ValueError("scripted runs must be explicitly labeled offline_smoke")
        meta = {"job": job, "plan_sha256": plan_hash, "source_sha256": sources,
                "execution_mode": execution_mode}
        if profiling is not None:
            meta["profile_oracle_sha256"] = oracle_hashes
        if policy_hash is not None:
            meta["policy_config_sha256"] = policy_hash
            meta["policy_config"] = copy.deepcopy(policy_config)
        if job["method"] == "leader":
            meta["leader_adapter"] = leader_adapter.adapter_identity()
        if job["method"] == "typed":
            meta["typed_controller"] = typed_controller.controller_identity()
        metadata[job["run_id"]] = meta
        identity = session_identity(pack_path, job["task"], backend, job["limits"],
                                    job["run_id"], device=device, timeout=timeout, metadata=meta,
                                    profiling=None if profiling is None else profiling[job["task"]])
        expected = {key: job[key] for key in ("run_id", "pack_sha256", "reference_sha256",
                                             "task_definition_sha256", "public_case_ids", "limits")}
        expected.update(task_id=job["task"], protocol_version=plan["protocol_version"])
        if any(identity.get(key) != value for key, value in expected.items()):
            raise IdentityChanged("execution inputs differ from the validated plan")
        common, backend_signature = comparison_signatures(identity)
        if common_signature is not None and digest(common) != digest(common_signature):
            raise ValueError("incompatible evaluator or policy settings in one comparison")
        common_signature = common
        prior = backend_signatures.get(job["model"])
        if prior is not None and digest(prior) != digest(backend_signature):
            raise ValueError("incompatible backend settings for the same requested model")
        backend_signatures[job["model"]] = backend_signature
        identities[job["run_id"]] = identity
    output_root = Path(output_root)
    if output_root.exists():
        if not resume or not (output_root / "experiment.json").is_file():
            raise ValueError("output already exists; resume only a matching experiment")
        if read_json(output_root / "experiment.json") != group:
            raise ValueError("experiment configuration changed; use a new output directory")
    else:
        output_root.mkdir(parents=True, exist_ok=False)
        _write_json(output_root / "experiment.json", group)
    # Validate every selected existing result before running any new paid job.
    complete = {}
    for job in selected_jobs:
        directory = output_root / job["run_id"]
        if directory.exists():
            if not (directory / "result.json").is_file():
                raise ValueError(f"interrupted run {job['run_id']}; inspect its trace before an explicit new trial")
            complete[job["run_id"]] = read_completed_run(directory,
                expected_identity=identities[job["run_id"]], expected_job=job)
    for job in selected_jobs:
        if job["run_id"] in complete:
            continue
        if _sources() != sources or _hash_file(plan_path) != plan_hash:
            raise IdentityChanged("experiment sources or plan changed")
        session = ExperimentSession(pack_path, job["task"], backends[job["run_id"]], job["limits"],
                                    output_root / job["run_id"], job["run_id"], device=device,
                                    timeout=timeout, metadata=metadata[job["run_id"]],
                                    profiling=None if profiling is None else profiling[job["task"]])
        if session.identity != identities[job["run_id"]]:
            raise IdentityChanged("execution inputs changed after preflight")
        outcome = (policies.run_policy(job["method"], session) if policy_config is None
                   else policies.run_policy(job["method"], session, policy_config))
        if _sources() != sources or _hash_file(plan_path) != plan_hash:
            raise IdentityChanged("experiment sources or plan changed during execution")
        session.record_action("policy_finished", {"method": job["method"], "reason": outcome.reason,
                                                  "steps": outcome.steps})
        session.finish(outcome.code, status=outcome.status)
        write_summary(plan, output_root)
    return write_summary(plan, output_root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--pack", type=Path, default=core.REPO_ROOT / "benchmark/taskpacks/development.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provider", choices=("scripted", "deepseek", "anthropic"), required=True)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--profile-config", type=Path,
                        help="Opt-in public oracle manifest and finite per-run profiling cap; CUDA only.")
    parser.add_argument("--policy-config", type=Path,
                        help="Optional versioned policy configuration; a default-equivalent config keeps default identities.")
    parser.add_argument("--api-key-env")
    parser.add_argument("--base-url")
    parser.add_argument("--api-version")
    parser.add_argument("--temperature", type=float, default=None,
                        help="Requested sampling control; omit for provider defaults/unsupported settings.")
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--thinking", choices=("enabled", "disabled"),
                        help="DeepSeek only: switch hidden reasoning, which counts against the output-token cap.")
    parser.add_argument("--model-timeout", type=float, default=60,
                        help="Socket I/O timeout, not a hard whole-run deadline.")
    parser.add_argument("--check-timeout", type=float, default=30)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--run-id", action="append", dest="run_ids")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Actually invoke models/checkers; otherwise validate the plan only.")
    args = parser.parse_args(argv)
    try:
        plan = load_plan(args.plan, args.pack)
        policy_config = None
        if args.policy_config is not None:
            policy_config, error = policy_configs.load_policy_config(args.policy_config)
            if error:
                raise ValueError(f"invalid policy config: {error}")
            resolve_policy_config(policy_config, plan)
        profiling = (None if args.profile_config is None else
                      profile_tools.load_config(args.profile_config, {job["task"] for job in plan["jobs"]}))
        if profiling is not None and args.device != "cuda":
            raise ValueError("--profile-config requires --device cuda")
        if args.provider == "scripted":
            if args.fixture is None:
                raise ValueError("scripted runs require --fixture")
            if args.api_key_env or args.base_url or args.api_version or args.thinking or args.temperature is not None:
                raise ValueError("model API options do not apply to a scripted fixture")
            factory = lambda job: ScriptedBackend(args.fixture, job)
            mode = "offline_smoke"
        else:
            if args.fixture is not None:
                raise ValueError("--fixture applies only to scripted runs")
            factory = lambda job: HTTPModelBackend(args.provider, job["model"], api_key_env=args.api_key_env,
                base_url=args.base_url, api_version=args.api_version, temperature=args.temperature,
                max_output_tokens=args.max_output_tokens, timeout=args.model_timeout,
                requested_seed=job["requested_model_seed"], thinking=args.thinking)
            mode = "model_experiment"
        if not args.execute:
            for job in plan["jobs"]:
                factory(job)  # Configuration and fixture validation only; never reads an API key.
            preview = {"execution_status": "not_run", "mode": mode,
                       "reservation_totals": plan["reservation_totals"]}
            if profiling is not None:
                calls, work = 0, {}
                for job in plan["jobs"]:
                    identity = profile_tools.prepare(profiling[job["task"]], device="cuda")
                    calls += identity["max_profile_calls"]
                    for key, value in profile_tools.reservation(identity, len(job["public_case_ids"])).items():
                        work[key] = work.get(key, 0) + value * identity["max_profile_calls"]
                preview["profiling_reservation"] = {"max_profile_calls": calls, "work": work}
            print(json.dumps(preview))
            return 0
        summary = execute_plan(args.plan, args.pack, args.output, factory, device=args.device,
                               timeout=args.check_timeout, resume=args.resume, run_ids=args.run_ids,
                               execution_mode=mode, profiling=profiling, policy_config=policy_config)
        print(json.dumps({"output": str(args.output), "mode": mode,
                          "summary": str(args.output / "summary.md"), "counts": summary["counts"]}, indent=2))
        selected_ids = set(args.run_ids) if args.run_ids is not None else None
        failed_execution = any(row["status"] in {"evaluator_error", "model_error", "interrupted", "not_run"}
                               for row in summary["runs"] if selected_ids is None or row["run_id"] in selected_ids)
        return 1 if failed_execution else 0
    except (ValueError, OSError, IdentityChanged) as exc:
        print(f"Experiment error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
