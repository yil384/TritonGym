#!/usr/bin/env python3
"""Build and check a frozen manifest for one matched policy-optimizer cycle.

A cycle runs the bounded policy optimizer once per method on the same tasks,
budgets, models, objective, and editable fields. ``build`` writes the policies,
plans, optimizer manifests, profile configuration, and one ``cycle.json`` that
pins them by hash. ``check`` must pass before any live run: it re-validates
every pinned file, the oracle sources and their GPU evidence, the split
assignment, and task admission. Neither command calls a model, an evaluator,
or the GPU. A live run is started with ``scripts/optimize_policy.py --cycle``,
which runs ``check`` and takes its model settings and timeouts from the cycle.

    python scripts/optimizer_cycle.py build --output experiments/<name> ...
    python scripts/optimizer_cycle.py check --cycle experiments/<name>/cycle.json

Exit status 0 means ready; 1 means refused. See docs/tritongym2-optimizer-cycle.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.experiments import optimizer, policy_config as configs  # noqa: E402
from benchmark.splits import manifest as split_manifest  # noqa: E402
from scripts.plan_harness_experiments import build_plan  # noqa: E402

KIND = "tritongym_optimizer_cycle_manifest"
PACK = "benchmark/taskpacks/development.json"
SPLIT = "benchmark/splits/proposal-v1.json"
INVENTORY = "benchmark/taskpacks/admission.json"
# The only admission status a cycle may waive, and only while speed is not
# used to screen or select a policy.
WAIVABLE = {"timing_qualified"}
SPEED_OBJECTIVE = optimizer.OBJECTIVES[1]
EDITABLE = {"prompts": ["system", "dynamic_guidance"], "controller": []}
MODEL_FIELDS = {"provider", "model", "temperature", "max_output_tokens", "thinking"}
TIMEOUT_FIELDS = {"model_seconds", "check_seconds", "profile_seconds"}
DEFAULT_MODEL = {"provider": "deepseek", "model": "deepseek-flash", "temperature": 0.7,
                 "max_output_tokens": 4096, "thinking": "disabled"}
DEFAULT_TIMEOUTS = {"model_seconds": 60, "check_seconds": 30, "profile_seconds": 900}
RULES = [
    "Only tuning (development) traces are shown to the outer model. Selection-task traces are never read "
    "for prompt editing.",
    "Selection tasks choose the final policy. Their results are selection data and must not be presented "
    "as untouched test results.",
    "Reserved final tasks and KernelBench are not scheduled, read, or reported in this cycle.",
    "Controller logic and every controller setting are frozen. The optimizer may change only the system "
    "text and one guidance paragraph of each method.",
    "Both methods use the same optimizer search, budgets, inner and outer model settings, per-run limits, "
    "and objective.",
    "Speed is diagnostic only. It is not part of the objective or the promotion rule.",
]
GUIDANCE = {
    "typed": (
        "Guidance: before a write action, name the failing public case ids and the specific cause you are "
        "fixing (shape handling, masking at irregular edges, dtype/accumulation, memory layout, mutation "
        "contract). Never submit source identical to a candidate that was already checked; if you cannot "
        "name a concrete change, choose stop. Prefer a small, targeted change to the base over a rewrite, "
        "and use new_approach only after two attempts on the same base fail in the same way. For inputs "
        "with a non-contiguous memory layout, do not call .contiguous() or .clone(); read them with their "
        "strides inside the kernel. When the profiling tool is available, profile the first correct "
        "candidate before optimizing it."),
    "dynamic": (
        "Guidance: before a new evaluate action, name the failing public case ids and the specific cause "
        "you are fixing (shape handling, masking at irregular edges, dtype/accumulation, memory layout, "
        "mutation contract). Prefer a small, targeted repair of the best checked candidate over a rewrite. "
        "Use restart only after two consecutive evaluations fail in the same way. For inputs with a "
        "non-contiguous memory layout, do not call .contiguous() or .clone(); read them with their strides "
        "inside the kernel. When the profiling tool is available, profile the first correct candidate "
        "before changing it. Once a candidate passes all public cases, select it unless a specific, "
        "testable change remains worth the remaining budget."),
}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _pin(base, path, **extra):
    return {"path": os.path.relpath(path, base), "sha256": _sha256(path), **extra}


def _model_error(label, model):
    if not isinstance(model, dict) or set(model) != MODEL_FIELDS:
        return f"{label} must record exactly {sorted(MODEL_FIELDS)}"
    if model["provider"] not in ("deepseek", "anthropic") or not isinstance(model["model"], str) or not model["model"]:
        return f"{label} must name an HTTP provider and an exact model"
    if model["temperature"] is not None and (type(model["temperature"]) not in (int, float)
                                             or not 0 <= model["temperature"] <= 2):
        return f"{label} temperature must be null or in [0, 2]"
    if type(model["max_output_tokens"]) is not int or model["max_output_tokens"] < 1:
        return f"{label} max_output_tokens must be a positive integer"
    if model["thinking"] not in (None, "enabled", "disabled"):
        return f"{label} thinking must be null, enabled, or disabled"
    return None


def _timeouts_error(timeouts):
    if not isinstance(timeouts, dict) or set(timeouts) != TIMEOUT_FIELDS or any(
            type(value) not in (int, float) or not 0 < value <= 3600 for value in timeouts.values()):
        return f"timeouts must record {sorted(TIMEOUT_FIELDS)} as seconds in (0, 3600]"
    return None


def _evidence_errors(evidence_path, hashes):
    """Each oracle must be the exact source that the GPU evidence reports correct."""
    try:
        rows = json.loads(Path(evidence_path).read_text(encoding="utf-8"))["tasks"]
        checked = {row["task_id"]: row for row in rows}
    except (OSError, ValueError, KeyError, TypeError):
        return ["oracle GPU evidence cannot be read"]
    return [f"oracle {task} is not the source that the GPU evidence reports correct"
            for task, digest in sorted(hashes.items())
            if checked.get(task, {}).get("gpu_correct") is not True
            or checked[task].get("oracle_sha256") != digest]


def build(output, *, name, tuning, selection, oracles, evidence, description="", root=ROOT,
          inner=None, outer=None, repeats=3, max_model_calls=10, max_evaluations=10, max_profile_calls=3,
          rounds=1, proposals=2, finalists=1, objective=optimizer.OBJECTIVES[2],
          waived=("timing_qualified",), prior_use_of_selection_tasks="none", frozen_on=None,
          oracle_evidence=None, timeouts=None, history=()):
    """Write one cycle directory; raises ValueError on an inconsistent request."""
    output, root = Path(output), Path(root)
    if output.exists():
        raise ValueError("output already exists; a frozen cycle is never rebuilt in place")
    inner = dict(inner or DEFAULT_MODEL)
    outer = dict(outer or inner)
    timeouts = dict(timeouts or DEFAULT_TIMEOUTS)
    for error in (_model_error("inner_model", inner), _model_error("outer_model", outer), _timeouts_error(timeouts)):
        if error:
            raise ValueError(error)
    split, error = split_manifest.load_manifest(root / SPLIT)
    if error:
        raise ValueError(f"invalid split manifest: {error}")
    pack_tasks = split["pack_tasks"][split["family_source_pack"]]
    tuning, selection = list(tuning), list(selection)
    for label, names, wanted in (("tuning", tuning, "development"), ("selection", selection, "selection_validation")):
        wrong = [task for task in names if pack_tasks.get(task, {}).get("split") != wanted]
        if not names or wrong or len(names) != len(set(names)):
            raise ValueError(f"{label} tasks must be unique {wanted} tasks of the split manifest (bad: {wrong})")
    tasks = tuning + selection
    if set(oracles) != set(tasks):
        raise ValueError("oracles must name exactly the tuning and selection tasks")
    families = sorted({pack_tasks[task]["family"] for task in selection})
    if any(pack_tasks[task]["family"] in families for task in tuning):
        raise ValueError("a tuning task shares a family with a selection task")
    if oracle_evidence is not None:
        gaps = _evidence_errors(oracle_evidence, {task: _sha256(oracles[task]) for task in tasks})
        if gaps:
            raise ValueError("; ".join(gaps))
    output.mkdir(parents=True)
    profile_path = output / "profile.json"
    _write(profile_path, {
        "schema_version": 1, "max_profile_calls": max_profile_calls,
        "settings": {"warmup_iterations": 5, "measured_iterations": 20, "max_relative_iqr": 0.25},
        "timeout": timeouts["profile_seconds"], "max_input_elements": 8388608,
        "oracles": {task: os.path.relpath(Path(oracles[task]).resolve(), output.resolve()) for task in tasks}})
    evidence = Path(evidence)
    profiling = {"config_path": "profile.json",
                 "qualification_evidence": _pin(output, evidence)}
    candidates = 2 + rounds * proposals
    methods = {}
    for method in ("typed", "dynamic"):
        initial = configs.default_config(method, name=f"{method}-initial")
        manual = configs.default_config(method, name=f"{method}-manual-v1")
        manual["description"] = ("Manually written anchor, written before any optimizer run. It changes only "
                                 "the guidance paragraph. Not yet evaluated.")
        manual["prompts"]["dynamic_guidance"] = GUIDANCE[method]
        anchors = {}
        for role, config in (("initial", initial), ("manual", manual)):
            checked, error = configs.validate_policy_config(config)
            if error:
                raise ValueError(f"{method} {role} policy: {error}")
            _write(output / f"{method}-{role}.json", checked)
            anchors[role] = {"path": f"{method}-{role}.json", "policy_sha256": configs.policy_sha256(checked)}
        plan = build_plan(root / PACK, model=inner["model"], methods=(method,), operators=tuple(tasks),
                          repeats=repeats, max_model_calls=max_model_calls, max_evaluations=max_evaluations,
                          validation_families=families)
        _write(output / f"{method}-plan.json", plan)
        stage_ids = {split_name: [job["run_id"] for job in plan["jobs"] if job["split"] == split_name]
                     for split_name in ("development", "selection_validation")}

        def reserve(run_ids, copies):
            jobs = {job["run_id"]: job for job in plan["jobs"]}
            return {**{key: copies * sum(jobs[run_id]["limits"][key] for run_id in run_ids)
                       for key in optimizer.STAGE_BUDGETS[:3]},
                    "max_profile_calls": copies * len(run_ids) * max_profile_calls}

        manifest = {
            "schema_version": 1, "kind": optimizer.KIND, "name": f"{name}-{method}"[:64],
            "description": (description or name)[:4000], "method": method, "plan_id": plan["plan_id"],
            "pack_sha256": plan["pack_sha256"], "anchors": anchors,
            "search": {"rounds": rounds, "proposals_per_round": proposals, "finalists": finalists},
            "screening_run_ids": stage_ids["development"], "selection_run_ids": stage_ids["selection_validation"],
            "objective": {"name": objective}, "correctness_constraint": optimizer.CORRECTNESS_CONSTRAINT,
            "tie_rule": optimizer.TIE_RULE,
            "budgets": {"screening": reserve(stage_ids["development"], candidates),
                        "selection_validation": reserve(stage_ids["selection_validation"], 1 + finalists),
                        "outer": {"max_outer_model_calls": rounds * proposals}},
            "profiling": profiling,
            "trace_context": {"max_runs": 9, "max_characters_per_run": 4000},
            "editable_fields": EDITABLE,
        }
        _write(output / f"{method}-manifest.json", manifest)
        methods[method] = {"manifest": _pin(output, output / f"{method}-manifest.json"),
                           "plan": _pin(output, output / f"{method}-plan.json", plan_id=plan["plan_id"]),
                           "anchors": anchors}
    cycle = {
        "schema_version": 1, "kind": KIND, "name": name, "status": "frozen", "frozen_on": frozen_on,
        "description": description,
        "split_manifest": {"path": SPLIT, "proposal_id": split["proposal_id"], "status": split["status"],
                           "sha256": _sha256(root / SPLIT)},
        "pack": {"path": PACK, "sha256": _sha256(root / PACK)},
        "tasks": {"tuning": tuning, "selection": selection,
                  "reserved_final": sorted(task for task, row in pack_tasks.items()
                                           if row["split"] == "final_heldout")},
        "prior_use_of_selection_tasks": prior_use_of_selection_tasks,
        "rules": RULES,
        "admission": {"waived_statuses": sorted(waived),
                      "reason": ("Eligibility-only cycle: speed does not screen, select, or promote a policy, "
                                 "so timing qualification of the selection tasks waits until speed is used "
                                 "for selection.")},
        "objective": {"name": objective},
        "search": {"rounds": rounds, "proposals_per_round": proposals, "finalists": finalists},
        "repeats_per_task": repeats,
        "per_run_limits": {"max_model_calls": max_model_calls, "max_evaluation_batches": max_evaluations,
                           "max_profile_calls": max_profile_calls},
        "editable_fields": EDITABLE, "inner_model": inner, "outer_model": outer, "timeouts": timeouts,
        "profiling": {"config": _pin(output, profile_path),
                      "qualification_evidence": profiling["qualification_evidence"]},
        "oracles": {"gpu_evidence": None if oracle_evidence is None else _pin(output, oracle_evidence),
                    "sources": {task: _pin(output, oracles[task]) for task in tasks}},
        "methods": methods,
    }
    if history:
        cycle["history"] = list(history)
    _write(output / "cycle.json", cycle)
    return cycle


def check(cycle_path, *, root=ROOT, inventory_path=None):
    """Return ``(report, errors)``; a nonempty ``errors`` list refuses the run."""
    cycle_path, root = Path(cycle_path).resolve(), Path(root)
    base, errors = cycle_path.parent, []
    try:
        cycle = json.loads(cycle_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, [f"cannot read cycle manifest: {type(exc).__name__}"]
    if not isinstance(cycle, dict) or cycle.get("kind") != KIND or cycle.get("schema_version") != 1:
        return None, ["not a cycle manifest"]
    if cycle.get("status") != "frozen" or not cycle.get("frozen_on"):
        errors.append("cycle manifest is not frozen (status and frozen_on)")

    def pinned(entry, where, label):
        try:
            if _sha256(where / entry["path"]) != entry["sha256"]:
                errors.append(f"{label} changed since the cycle was frozen")
                return False
        except (OSError, KeyError, TypeError):
            errors.append(f"{label} is missing or not pinned")
            return False
        return True

    try:
        tasks, methods = cycle["tasks"], cycle["methods"]
        tuning, selection, reserved = tasks["tuning"], tasks["selection"], tasks["reserved_final"]
        waived = set(cycle["admission"]["waived_statuses"])
        objective, limits = cycle["objective"], cycle["per_run_limits"]
        models, timeouts = (cycle["inner_model"], cycle["outer_model"]), cycle["timeouts"]
        sources, gpu_evidence = dict(cycle["oracles"]["sources"]), cycle["oracles"]["gpu_evidence"]
    except (KeyError, TypeError, ValueError):
        return None, errors + ["cycle manifest is incomplete"]
    errors += [error for error in (_model_error("inner_model", models[0]), _model_error("outer_model", models[1]),
                                   _timeouts_error(timeouts)) if error]
    if not pinned(cycle["pack"], root, "task pack") or not pinned(cycle["split_manifest"], root, "split manifest"):
        return None, errors
    split, error = split_manifest.load_manifest(root / cycle["split_manifest"]["path"])
    if error:
        return None, errors + [f"invalid split manifest: {error}"]
    pack_name = split["family_source_pack"]
    pack_tasks = split["pack_tasks"][pack_name]
    if split["proposal_id"] != cycle["split_manifest"].get("proposal_id"):
        errors.append("split manifest proposal_id differs from the cycle")
    for label, names, wanted in (("tuning", tuning, "development"), ("selection", selection, "selection_validation"),
                                 ("reserved_final", reserved, "final_heldout")):
        wrong = [task for task in names if pack_tasks.get(task, {}).get("split") != wanted]
        if wrong or not names:
            errors.append(f"{label} tasks are not all {wanted} in the split manifest: {wrong}")
    if sorted(reserved) != sorted(task for task, row in pack_tasks.items() if row["split"] == "final_heldout"):
        errors.append("reserved_final must list every final_heldout pack task")
    if set(methods) != {"typed", "dynamic"}:
        errors.append("a cycle compares exactly the typed and dynamic methods")
    if waived - WAIVABLE:
        errors.append(f"only {sorted(WAIVABLE)} may be waived, not {sorted(waived - WAIVABLE)}")
    if waived and objective.get("name") == SPEED_OBJECTIVE:
        errors.append("timing qualification cannot be waived when speed is the objective")
    profile_ok = pinned(cycle["profiling"]["config"], base, "profile configuration")
    pinned(cycle["profiling"]["qualification_evidence"], base, "profiling qualification evidence")
    # Oracles: the profile configuration must load exactly the pinned sources, and
    # those sources must be the ones the GPU evidence was produced from.
    if set(sources) != set(tuning + selection):
        errors.append("oracles must be pinned for exactly the tuning and selection tasks")
    intact = [pinned(entry, base, f"oracle {task}") for task, entry in sorted(sources.items())]
    if profile_ok:
        try:
            profile = json.loads((base / cycle["profiling"]["config"]["path"]).read_text(encoding="utf-8"))
            loaded = {task: (base / path).resolve() for task, path in profile["oracles"].items()}
            if all(intact) and loaded != {task: (base / entry["path"]).resolve() for task, entry in sources.items()}:
                errors.append("the profile configuration does not load the pinned oracle sources")
            if not _timeouts_error(timeouts) and profile.get("timeout") != timeouts["profile_seconds"]:
                errors.append("profile timeout differs from the cycle timeouts")
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            errors.append("profile configuration cannot be read")
    if gpu_evidence is not None and all(intact) and pinned(gpu_evidence, base, "oracle GPU evidence"):
        errors += _evidence_errors(base / gpu_evidence["path"],
                                   {task: entry["sha256"] for task, entry in sources.items()})

    matched, reservations = {}, {}
    for method, entry in sorted(methods.items()):
        if not (pinned(entry["manifest"], base, f"{method} optimizer manifest")
                and pinned(entry["plan"], base, f"{method} plan")):
            continue
        bundle, error = optimizer.load_manifest(base / entry["manifest"]["path"], base / entry["plan"]["path"],
                                                root / cycle["pack"]["path"])
        if error:
            errors.append(f"{method}: invalid optimizer manifest: {error}")
            continue
        manifest, plan = bundle["manifest"], bundle["plan"]
        _, error = split_manifest.check_plan(split, plan, purpose="development_and_selection")
        if error:
            errors.append(f"{method}: split check refused the plan: {error}")
        jobs = {job["run_id"]: job for job in plan["jobs"]}
        stage_tasks = {field: [jobs[run_id]["task"] for run_id in manifest[field]]
                       for field in ("screening_run_ids", "selection_run_ids")}
        if set(manifest["screening_run_ids"]) | set(manifest["selection_run_ids"]) != set(jobs):
            errors.append(f"{method}: the plan schedules jobs outside the optimizer manifest")
        for field, declared in (("screening_run_ids", tuning), ("selection_run_ids", selection)):
            counts = {task: stage_tasks[field].count(task) for task in set(stage_tasks[field])}
            if counts != {task: cycle["repeats_per_task"] for task in declared}:
                errors.append(f"{method}: {field} must run each of {declared} exactly "
                              f"{cycle['repeats_per_task']} times (found {counts})")
        if any(job["task"] in reserved for job in plan["jobs"]):
            errors.append(f"{method}: a reserved final task is scheduled")
        if manifest["method"] != method or manifest["anchors"] != entry["anchors"]:
            errors.append(f"{method}: optimizer manifest method or anchors differ from the cycle")
        for key in ("objective", "search", "editable_fields"):
            if manifest.get(key) != cycle[key]:
                errors.append(f"{method}: {key} differs from the cycle")
        if manifest["profiling"] is None or manifest["profiling"]["config_path"] != cycle["profiling"]["config"]["path"] \
                or manifest["profiling"]["qualification_evidence"] != cycle["profiling"]["qualification_evidence"]:
            errors.append(f"{method}: profiling differs from the cycle")
        for job in plan["jobs"]:
            if (job["model"] != cycle["inner_model"]["model"]
                    or job["limits"]["max_model_calls"] != limits["max_model_calls"]
                    or job["limits"]["max_evaluation_batches"] != limits["max_evaluation_batches"]
                    or bundle["profiling"][job["task"]]["max_profile_calls"] != limits["max_profile_calls"]):
                errors.append(f"{method}: job {job['run_id']} differs from the cycle model or per-run limits")
                break
        matched[method] = {"budgets": manifest["budgets"], "trace_context": manifest["trace_context"],
                           "jobs": sorted((job["task"], job["split"], json.dumps(job["limits"], sort_keys=True))
                                          for job in plan["jobs"])}
        reservations[method] = bundle["maximum_reservations"]
    if len(matched) == 2 and matched["typed"] != matched["dynamic"]:
        errors.append("typed and dynamic do not have matched budgets, trace context, tasks, and per-run limits")

    inventory, error = split_manifest.load_json(inventory_path or root / INVENTORY)
    admission = {}
    if error:
        errors.append(f"cannot read the admission inventory: {error}")
    else:
        gaps, _ = split_manifest.admission_gaps(split, inventory)
        for task in tuning + selection:
            row = gaps["packs"][pack_name].get(task)
            missing = ["untracked"] if row is None or not row["tracked"] else row["missing_before_use"]
            blocking = [status for status in missing if status not in waived]
            admission[task] = {"missing": missing, "waived": [status for status in missing if status in waived],
                               "blocking": blocking}
            if blocking:
                errors.append(f"task {task} is not admitted for its split: missing {blocking}")
    report = {"cycle": cycle.get("name"), "status": "refused" if errors else "ready",
              "cycle_sha256": _sha256(cycle_path), "inner_model": models[0], "outer_model": models[1],
              "timeouts": timeouts,
              "oracle_sha256": {task: entry.get("sha256") for task, entry in sorted(sources.items())
                                if isinstance(entry, dict)},
              "oracle_gpu_evidence": "not_pinned" if gpu_evidence is None else "pinned",
              "split_manifest_status": split["status"], "admission": admission,
              "maximum_reservations": reservations, "execution_status": "not_run", "errors": errors}
    return report, errors


def launch_settings(cycle_path, method, *, root=ROOT, inventory_path=None):
    """Check the cycle and return the only settings a live run of ``method`` may use.

    Raises ValueError when the cycle is refused. Nothing is called or executed.
    """
    report, errors = check(cycle_path, root=root, inventory_path=inventory_path)
    if errors:
        raise ValueError("cycle check refused the run: " + "; ".join(errors))
    cycle_path = Path(cycle_path).resolve()
    cycle = json.loads(cycle_path.read_text(encoding="utf-8"))
    if method not in cycle["methods"]:
        raise ValueError(f"method {method!r} is not part of the cycle")
    entry, inner, outer, timeouts = cycle["methods"][method], cycle["inner_model"], cycle["outer_model"], \
        cycle["timeouts"]
    return {
        "manifest": (cycle_path.parent / entry["manifest"]["path"]).resolve(),
        "plan": (cycle_path.parent / entry["plan"]["path"]).resolve(),
        "pack": (Path(root) / cycle["pack"]["path"]).resolve(),
        "provider": inner["provider"], "temperature": inner["temperature"],
        "max_output_tokens": inner["max_output_tokens"], "thinking": inner["thinking"],
        "outer_provider": outer["provider"], "outer_model": outer["model"],
        "outer_temperature": outer["temperature"], "outer_max_output_tokens": outer["max_output_tokens"],
        "outer_thinking": outer["thinking"],
        "model_timeout": timeouts["model_seconds"], "check_timeout": timeouts["check_seconds"],
        "device": "cuda", "cycle_sha256": report["cycle_sha256"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("build", help="Write a new cycle directory.")
    make.add_argument("--output", type=Path, required=True)
    make.add_argument("--name", required=True)
    make.add_argument("--description", default="")
    make.add_argument("--frozen-on", required=True, help="Date the cycle was frozen (YYYY-MM-DD).")
    make.add_argument("--tuning", nargs="+", required=True)
    make.add_argument("--selection", nargs="+", required=True)
    make.add_argument("--oracle", nargs="+", required=True, metavar="TASK=PATH",
                      help="One reviewed Triton oracle per tuning and selection task.")
    make.add_argument("--qualification-evidence", type=Path, required=True)
    make.add_argument("--oracle-evidence", type=Path, required=True,
                      help="gpu_validate report that shows every oracle gpu_correct; pinned with the oracle hashes.")
    make.add_argument("--history", nargs="*", default=[], help="Dated notes on earlier freezes of this cycle.")
    make.add_argument("--repeats", type=int, default=3, help="Repeats per task (default 3).")
    make.add_argument("--rounds", type=int, default=1, help="Search rounds (default 1).")
    make.add_argument("--proposals", type=int, default=2,
                      help="Proposal attempts per round, valid or not (default 2). Each is one outer call; the "
                           "screening budget is reserved as if every attempt were valid.")
    make.add_argument("--finalists", type=int, default=1, help="Finalists sent to the selection tasks (default 1).")
    make.add_argument("--prior-use-of-selection-tasks", default="none")
    verify = sub.add_parser("check", help="Refuse a cycle that is not ready to run.")
    verify.add_argument("--cycle", type=Path, required=True)
    verify.add_argument("--inventory", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            oracles = dict(item.split("=", 1) for item in args.oracle)
            build(args.output, name=args.name, description=args.description, tuning=args.tuning,
                  selection=args.selection, oracles=oracles, evidence=args.qualification_evidence,
                  prior_use_of_selection_tasks=args.prior_use_of_selection_tasks, frozen_on=args.frozen_on,
                  oracle_evidence=args.oracle_evidence, history=args.history, repeats=args.repeats,
                  rounds=args.rounds, proposals=args.proposals, finalists=args.finalists)
            args.cycle, args.inventory = args.output / "cycle.json", None
        report, errors = check(args.cycle, inventory_path=args.inventory)
    except (ValueError, OSError) as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 1
    if report is not None:
        print(json.dumps(report, indent=2))
    for error in errors:
        print(f"Refused: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
