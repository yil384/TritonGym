"""Bounded, trace-driven outer optimization of policy configurations.

This is *not* unrestricted recursive self-improvement. An outer model may
propose edits to a policy configuration's prompts and bounded controller
settings (policy_config.py) after reading development-split traces only.
The evaluator, tasks, splits, metrics, tool contracts, and resource limits
are outside the editable surface. Every inner run goes through the existing
runner/ExperimentSession path; every outer call is charged to a separate
ledger, including failed calls and calls whose proposal is rejected.

Procedure (all numbers come from a manifest that is validated before any
model or evaluator call):

1. Evaluate the frozen initial policy and one manual anchor on the
   predeclared screening (development) jobs.
2. For each of at most two rounds, ask the outer model for at most three
   proposals derived from the current best screening policy and its
   development traces. Invalid, duplicate, and immutable-surface proposals
   are retained with their costs and are not evaluated.
3. Evaluate every valid proposal on the same screening jobs and inner limits.
4. Send the incumbent (initial policy) and a predeclared number of finalists
   to the selection-validation jobs.
5. Promote a finalist only if it satisfies the correctness constraint and
   strictly improves the frozen objective over the incumbent; ties keep the
   incumbent. The selected policy is frozen for later, separate evaluation.

Recoverable validation helpers return ``(value, None)`` or ``(None, reason)``.
"""
from __future__ import annotations

import copy
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

from benchmark.taskpacks import core
from . import policy_config as configs
from . import profiling as profile_tools
from . import runner
from .models import ModelReply


SCHEMA_VERSION = 1
KIND = "tritongym_policy_optimizer_manifest"
MAX_ROUNDS = 2
MAX_PROPOSALS_PER_ROUND = 3
OBJECTIVES = ("public_all_case_correct_task_rate", "public_correct_and_faster_task_rate",
              "public_correct_and_eligible_task_rate")
# The scorer's status for a candidate that was correct on every profiled public
# case with runtime Triton-eligibility evidence and no policy violation.
ELIGIBLE = "eligible_under_runtime_policy_v1"
CORRECTNESS_CONSTRAINT = "no_public_correctness_regression_vs_incumbent"
TIE_RULE = "keep_incumbent"
STAGES = ("screening", "selection_validation")
STAGE_BUDGETS = ("max_model_calls", "max_evaluation_batches", "max_individual_case_checks",
                 "max_profile_calls")
SPENT = {"max_model_calls": "model_calls", "max_evaluation_batches": "evaluation_batches",
         "max_individual_case_checks": "individual_case_checks", "max_profile_calls": "profile_calls"}
MANIFEST_FIELDS = {"schema_version", "kind", "name", "description", "method", "plan_id", "pack_sha256",
                   "anchors", "search", "screening_run_ids", "selection_run_ids", "objective",
                   "correctness_constraint", "tie_rule", "budgets", "profiling", "trace_context",
                   "editable_fields"}
OPTIONAL_MANIFEST_FIELDS = {"description", "editable_fields"}
# Names a proposal might use to reach outside the editable surface.
IMMUTABLE_NAMES = {
    "method", "schema_version", "kind", "evaluator", "scorer", "checker", "tasks", "task", "cases",
    "splits", "split", "partitions", "metric", "metrics", "objective", "tools", "tool", "budgets",
    "budget", "limits", "timeout", "profiling", "pack", "plan", "reference", "references", "oracle",
    "oracles", "tolerance", "tolerances", "action_protocol", "selection", "final",
}
HASH = re.compile(r"[0-9a-f]{64}")
OUTER_SYSTEM = (
    "You improve the configuration of a bounded Triton-kernel coding agent. The evaluator, tasks, "
    "splits, metrics, tools, and resource limits are fixed and cannot be changed. Base your proposal "
    "on the development traces provided."
)
REJECTION_FEEDBACK = {
    "frozen_field": "'{detail}' is frozen in this run and cannot be edited",
    "inert_field": "'{detail}' is not read by this method and cannot be edited",
    "unknown_field": "'{detail}' is not a field of the response",
    "immutable_surface_violation": "'{detail}' is a fixed budget, limit, or evaluator setting",
    "invalid_config": "the edited configuration is invalid ({detail})",
    "duplicate_policy": "the proposal behaves identically to a policy that was already evaluated",
    "no_changes": "the proposal changed no field",
    "invalid_json": "the response was not one valid JSON object",
    "proposal_must_be_object": "the response was not one JSON object",
    "missing_or_invalid_motivation": "the motivation was missing, empty, or longer than 4000 characters",
    "empty_or_oversized_response": "the response was empty or too large",
    "outer_call_failed": "the model call failed and returned no proposal",
}


def editable_names(surface):
    """``section.field`` for every field of an editable surface, prompts first."""
    return [f"{section}.{name}" for section in ("prompts", "controller") for name in surface[section]]


def outer_system(surface):
    """Outer system text whose response format names exactly the editable fields.

    A section with no editable field is not mentioned at all, so a run that
    freezes every controller setting never shows the outer model a
    ``controller`` object to fill in.
    """
    sections = [f'"{section}":{{' + ",".join(f'"{name}":"new text"' if section == "prompts" else f'"{name}":value'
                                             for name in surface[section]) + "}"
                for section in ("prompts", "controller") if surface[section]]
    return (f"{OUTER_SYSTEM} You may edit ONLY these fields, within the stated limits: "
            f"{', '.join(editable_names(surface))}. Return one JSON object only: "
            '{"motivation":"what trace evidence motivates the change",' + ",".join(sections) + "}. "
            "Include only the fields you change. Any other key, including any other prompt or controller "
            "field, is rejected before evaluation and still uses one of the limited proposal attempts. "
            "If an earlier attempt in this round was rejected, read its validation_feedback and do not "
            "repeat the problem.")


def rejection_feedback(reason, surface):
    """Plain statement of why an attempt was rejected, for the next attempt."""
    kind, _, detail = reason.partition(":")
    text = REJECTION_FEEDBACK.get(kind, "the response did not pass validation ({reason})")
    return (f"Rejected before any evaluation: {text.format(detail=detail, reason=reason)}. "
            f"The only editable fields are: {', '.join(editable_names(surface))}.")


def editable_view(config, surface):
    """The parent's values for the editable fields only."""
    view = {"method": config["method"]}
    for section in ("prompts", "controller"):
        if surface[section]:
            view[section] = {name: config[section][name] for name in surface[section]}
    return view


class OptimizerError(RuntimeError):
    pass


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fraction(value):
    return {"numerator": value.numerator, "denominator": value.denominator, "value": float(value)}


def _read_fraction(value):
    return Fraction(value["numerator"], value["denominator"])


def _positive_int(value, low=1, high=None):
    return type(value) is int and value >= low and (high is None or value <= high)


# --------------------------------------------------------------------------- manifest


def _stage_reservation(plan, run_ids, profiling):
    jobs = {job["run_id"]: job for job in plan["jobs"]}
    total = {key: 0 for key in STAGE_BUDGETS}
    for run_id in run_ids:
        limits = jobs[run_id]["limits"]
        for key in STAGE_BUDGETS[:3]:
            total[key] += limits[key]
        if profiling is not None:
            total["max_profile_calls"] += profiling[jobs[run_id]["task"]]["max_profile_calls"]
    return total


def load_manifest(manifest_path, plan_path, pack_path):
    """Validate the full optimizer manifest before any model/evaluator call."""
    manifest_path = Path(manifest_path).resolve()
    try:
        raw = manifest_path.read_bytes().decode("utf-8")
    except (OSError, UnicodeError) as exc:
        return None, f"cannot read manifest: {type(exc).__name__}"
    manifest, error = configs.parse_json(raw)
    if error:
        return None, error
    if not isinstance(manifest, dict):
        return None, "manifest must be an object"
    unknown, missing = set(manifest) - MANIFEST_FIELDS, MANIFEST_FIELDS - set(manifest) - OPTIONAL_MANIFEST_FIELDS
    if unknown or missing:
        return None, f"manifest fields differ (unknown={sorted(unknown)}, missing={sorted(missing)})"
    if manifest["schema_version"] != SCHEMA_VERSION or type(manifest["schema_version"]) is not int:
        return None, "unsupported manifest schema_version"
    if manifest["kind"] != KIND:
        return None, "manifest kind must be " + KIND
    if not isinstance(manifest["name"], str) or configs.NAME.fullmatch(manifest["name"]) is None:
        return None, "invalid manifest name"
    if manifest["method"] not in configs.METHODS:
        return None, "manifest method must be a configurable policy method"
    search = manifest["search"]
    if not isinstance(search, dict) or set(search) != {"rounds", "proposals_per_round", "finalists"}:
        return None, "search must declare rounds, proposals_per_round, and finalists"
    if not _positive_int(search["rounds"], 1, MAX_ROUNDS):
        return None, f"search.rounds must be an integer in [1, {MAX_ROUNDS}]"
    if not _positive_int(search["proposals_per_round"], 1, MAX_PROPOSALS_PER_ROUND):
        return None, f"search.proposals_per_round must be an integer in [1, {MAX_PROPOSALS_PER_ROUND}]"
    challengers = 1 + search["rounds"] * search["proposals_per_round"]  # manual anchor + proposals
    if not _positive_int(search["finalists"], 1, challengers):
        return None, f"search.finalists must be an integer in [1, {challengers}]"
    if manifest["correctness_constraint"] != CORRECTNESS_CONSTRAINT:
        return None, "correctness_constraint must be " + CORRECTNESS_CONSTRAINT
    if manifest["tie_rule"] != TIE_RULE:
        return None, "tie_rule must be " + TIE_RULE
    context = manifest["trace_context"]
    if (not isinstance(context, dict) or set(context) != {"max_runs", "max_characters_per_run"}
            or not _positive_int(context["max_runs"], 1, 20)
            or not _positive_int(context["max_characters_per_run"], 500, 20000)):
        return None, "trace_context needs max_runs in [1, 20] and max_characters_per_run in [500, 20000]"
    description = manifest.get("description", "")
    if not isinstance(description, str) or len(description) > 4000:
        return None, "invalid manifest description"

    try:
        plan = runner.load_plan(plan_path, pack_path)
    except (ValueError, OSError) as exc:
        return None, f"invalid plan: {exc}"
    if manifest["plan_id"] != plan["plan_id"] or manifest["pack_sha256"] != plan["pack_sha256"]:
        return None, "manifest is pinned to a different plan or pack"
    plan_methods = {job["method"] for job in plan["jobs"]}
    if plan_methods != {manifest["method"]}:
        return None, f"plan methods {sorted(plan_methods)} differ from manifest method"
    jobs = {job["run_id"]: job for job in plan["jobs"]}
    for stage, field, split in (("screening", "screening_run_ids", "development"),
                                ("selection_validation", "selection_run_ids", "selection_validation")):
        ids = manifest[field]
        if (not isinstance(ids, list) or not ids or any(not isinstance(name, str) for name in ids)
                or len(ids) != len(set(ids))):
            return None, f"{field} must be a nonempty list of unique run ids"
        if any(name not in jobs for name in ids):
            return None, f"{field} contains run ids absent from the plan"
        if any(jobs[name]["split"] != split for name in ids):
            return None, f"{field} must contain only {split}-split jobs (split isolation)"

    objective = manifest["objective"]
    if not isinstance(objective, dict) or objective.get("name") not in OBJECTIVES:
        return None, f"objective.name must be one of {list(OBJECTIVES)}; weighted mixes are not supported"
    if objective["name"] == OBJECTIVES[0] and set(objective) != {"name"}:
        return None, "the correctness objective takes no parameters"
    profiling_spec = manifest["profiling"]
    if objective["name"] == OBJECTIVES[1]:
        threshold = objective.get("speedup_threshold")
        if (set(objective) != {"name", "speedup_threshold"} or type(threshold) not in {int, float}
                or not math.isfinite(threshold) or threshold < 1):
            return None, "the faster objective needs one finite speedup_threshold >= 1"
        if profiling_spec is None:
            return None, "the faster objective requires qualified profiling"
    if objective["name"] == OBJECTIVES[2]:
        if set(objective) != {"name"}:
            return None, "the eligibility objective takes no parameters"
        if profiling_spec is None:
            return None, "the eligibility objective requires the profiling tool for eligibility evidence"
    base = manifest_path.parent
    profiling = None
    if profiling_spec is not None:
        if (not isinstance(profiling_spec, dict)
                or set(profiling_spec) != {"config_path", "qualification_evidence"}):
            return None, "profiling needs config_path and qualification_evidence"
        evidence = profiling_spec["qualification_evidence"]
        if (not isinstance(evidence, dict) or set(evidence) != {"path", "sha256"}
                or not isinstance(evidence["sha256"], str) or HASH.fullmatch(evidence["sha256"]) is None):
            return None, "qualification_evidence needs path and sha256"
        try:
            if hashlib.sha256((base / evidence["path"]).read_bytes()).hexdigest() != evidence["sha256"]:
                return None, "profiling qualification evidence hash differs"
            profiling = profile_tools.load_config(base / profiling_spec["config_path"],
                                                  {job["task"] for job in plan["jobs"]})
        except (OSError, ValueError, TypeError, UnicodeError) as exc:
            return None, f"invalid profiling configuration: {exc}"

    anchors = manifest["anchors"]
    if not isinstance(anchors, dict) or set(anchors) != {"initial", "manual"}:
        return None, "anchors must be exactly initial and manual"
    loaded = {}
    for name, spec in anchors.items():
        if (not isinstance(spec, dict) or set(spec) != {"path", "policy_sha256"}
                or not isinstance(spec["path"], str)):
            return None, f"anchor {name} needs path and policy_sha256"
        config, error = configs.load_policy_config(base / spec["path"])
        if error:
            return None, f"anchor {name}: {error}"
        if config["method"] != manifest["method"]:
            return None, f"anchor {name} method differs from manifest method"
        if configs.policy_sha256(config) != spec["policy_sha256"]:
            return None, f"anchor {name} policy hash differs from the manifest"
        loaded[name] = config
    if not configs.is_default(loaded["initial"]):
        return None, "the initial anchor must be the frozen default policy"
    enabled = profiling_spec is not None
    effective = [configs.effective_sha256(loaded[name], profiling=enabled) for name in ("initial", "manual")]
    if any(error for _, error in effective):
        return None, "cannot hash anchor behavior"
    if effective[0][0] == effective[1][0]:
        return None, "the manual anchor must differ from the initial policy in a field its method reads"
    active, error = configs.active_fields(manifest["method"], profiling=enabled)
    if error:
        return None, error
    editable = {section: list(active[section]) for section in ("prompts", "controller")}
    declared = manifest.get("editable_fields")
    if declared is not None:
        if not isinstance(declared, dict) or set(declared) != {"prompts", "controller"}:
            return None, "editable_fields must declare prompts and controller"
        for section in ("prompts", "controller"):
            names = declared[section]
            if (not isinstance(names, list) or any(not isinstance(name, str) for name in names)
                    or len(names) != len(set(names)) or not set(names) <= set(active[section])):
                return None, (f"editable_fields.{section} must be unique fields the method reads "
                              f"({list(active[section])})")
        if not declared["prompts"] and not declared["controller"]:
            return None, "editable_fields must leave at least one field editable"
        editable = {section: [name for name in active[section] if name in declared[section]]
                    for section in ("prompts", "controller")}
        frozen = [f"{section}.{name}" for section in ("prompts", "controller") for name in active[section]
                  if name not in editable[section]
                  and loaded["manual"][section][name] != loaded["initial"][section][name]]
        if frozen:
            return None, f"the manual anchor changes fields frozen by editable_fields: {frozen}"

    budgets = manifest["budgets"]
    if not isinstance(budgets, dict) or set(budgets) != {*STAGES, "outer"}:
        return None, "budgets must declare screening, selection_validation, and outer"
    for stage in STAGES:
        stage_budget = budgets[stage]
        if not isinstance(stage_budget, dict) or set(stage_budget) != set(STAGE_BUDGETS):
            return None, f"budgets.{stage} must declare {list(STAGE_BUDGETS)}"
        if any(not _positive_int(stage_budget[key], 0) for key in STAGE_BUDGETS):
            return None, f"budgets.{stage} values must be nonnegative integers"
    outer = budgets["outer"]
    if not isinstance(outer, dict) or set(outer) != {"max_outer_model_calls"} \
            or not _positive_int(outer["max_outer_model_calls"], 1):
        return None, "budgets.outer must declare a positive max_outer_model_calls"
    reservations = {"screening": _stage_reservation(plan, manifest["screening_run_ids"], profiling),
                    "selection_validation": _stage_reservation(plan, manifest["selection_run_ids"], profiling)}
    minimum = {"screening": 2, "selection_validation": 1 + search["finalists"]}
    for stage in STAGES:
        need = {key: value * minimum[stage] for key, value in reservations[stage].items()}
        short = [key for key in STAGE_BUDGETS if budgets[stage][key] < need[key]]
        if short:
            return None, (f"budgets.{stage} cannot cover the predeclared {minimum[stage]} evaluations "
                          f"(short: {short}; need {need})")
    return {"manifest": manifest, "manifest_sha256": digest(manifest), "plan": plan,
            "anchors": loaded, "profiling": profiling, "reservations": reservations, "editable": editable,
            "maximum_reservations": {
                "screening": {key: value * (1 + challengers) for key, value in reservations["screening"].items()},
                "selection_validation": {key: value * minimum["selection_validation"]
                                         for key, value in reservations["selection_validation"].items()},
                "outer_model_calls": min(outer["max_outer_model_calls"],
                                         search["rounds"] * search["proposals_per_round"])},
            }, None


# --------------------------------------------------------------------------- proposals


def _extract_json_text(text):
    stripped = text.strip()
    # A complete JSON object may legitimately mention ``` inside a string
    # (e.g. guidance about code fences); only fall back to fenced-block
    # extraction when the whole response is not valid JSON.
    if configs.parse_json(stripped)[1] is None:
        return stripped, None
    outer = re.fullmatch(r"```(?:json)?[ \t]*\n(.*)\n[ \t]*```", stripped, re.S)
    if outer is not None and configs.parse_json(outer.group(1).strip())[1] is None:
        return outer.group(1).strip(), None
    if "```" in stripped:
        blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", stripped, re.S)
        if len(blocks) != 1:
            return None, "expected exactly one fenced JSON block"
        stripped = blocks[0].strip()
    return stripped, None


def _surface_violation(key):
    lowered = str(key).lower()
    return lowered in IMMUTABLE_NAMES or lowered.startswith("max_") or "budget" in lowered or "limit" in lowered


def parse_proposal(text, parent, *, name, profiling=True, editable=None):
    """Apply an outer-model proposal to the parent; reject any immutable edit.

    ``editable`` (``{"prompts": [...], "controller": [...]}``) narrows the
    fields a manifest lets the optimizer change; an edit to an active field
    outside it is rejected as ``frozen_field:<section>.<name>``.

    Edits to a field the parent's method never reads (``profiling`` says
    whether the profile-schedule fields can be read) are rejected as
    ``inert_field:<section>.<name>``: they cannot change behavior, so
    evaluating them would only spend budget and invite noise promotions.
    """
    if not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > 200_000:
        return None, "empty_or_oversized_response"
    body, error = _extract_json_text(text)
    if error:
        return None, error
    proposal, error = configs.parse_json(body)
    if error:
        return None, "invalid_json"
    if not isinstance(proposal, dict):
        return None, "proposal_must_be_object"
    for key in proposal:
        if key not in {"motivation", "prompts", "controller"}:
            kind = "immutable_surface_violation" if _surface_violation(key) else "unknown_field"
            return None, f"{kind}:{key}"
    motivation = proposal.get("motivation")
    if not isinstance(motivation, str) or not motivation.strip() or len(motivation) > 4000:
        return None, "missing_or_invalid_motivation"
    active, error = configs.active_fields(parent["method"], profiling=profiling)
    if error:
        return None, "invalid_parent:" + error
    changes = 0
    config = copy.deepcopy(parent)
    for section, allowed in (("prompts", configs.PROMPT_FIELDS), ("controller", configs.CONTROLLER_FIELDS)):
        update = proposal.get(section, {})
        if not isinstance(update, dict):
            return None, f"{section}_must_be_object"
        for key, value in update.items():
            if key not in allowed:
                kind = "immutable_surface_violation" if _surface_violation(key) else "unknown_field"
                return None, f"{kind}:{section}.{key}"
            if key not in active[section]:
                return None, f"inert_field:{section}.{key}"
            if editable is not None and key not in editable[section]:
                return None, f"frozen_field:{section}.{key}"
            config[section][key] = value
            changes += 1
    if not changes:
        return None, "no_changes"
    config["name"] = name
    config["description"] = motivation.strip()[:2000]
    config, error = configs.validate_policy_config(config)
    if error:
        return None, "invalid_config:" + error
    return config, None


# --------------------------------------------------------------------------- traces


def development_trace_context(plan, stage_root, run_ids, allowed_run_ids, *, max_runs, max_characters):
    """Summarize saved development traces for the outer model.

    Every run must belong to the plan's development split *and* to the
    manifest's screening jobs; selection-validation or final traces cannot be
    read through this function.
    """
    jobs = {job["run_id"]: job for job in plan["jobs"]}
    from .report import ReportError, read_completed_run

    context = []
    for run_id in list(run_ids)[:max_runs]:
        job = jobs.get(run_id)
        if job is None or job["split"] != "development" or run_id not in allowed_run_ids:
            return None, f"split isolation: {run_id} is not a screening development job"
        directory = Path(stage_root) / run_id
        try:
            result = read_completed_run(directory, expected_job=job)
            lines = (directory / "trace.jsonl").read_text(encoding="utf-8").splitlines()
        except (ReportError, OSError, ValueError) as exc:
            return None, f"cannot read development trace {run_id}: {exc}"
        events = []
        for line in lines:
            row = json.loads(line)
            event = row["event"]
            if event == "model_finished":
                events.append({"event": "model_reply", "attempt": row["attempt"], "text": row["text"][:600]})
            elif event == "model_error":
                events.append({"event": "model_error", "kind": row["kind"]})
            elif event == "action":
                events.append({"event": "action", "action": row["action"], "details": row["details"]})
            elif event == "check_finished":
                report = row["report"]
                events.append({"event": "check", "status": report["status"],
                               "failure_class": report.get("failure_class"),
                               "cases": [{"case_id": case.get("case_id"), "status": case.get("status")}
                                         for case in report.get("cases", [])]})
            elif event == "budget_denied":
                events.append({"event": "budget_denied", "resource": row["resource"]})
            elif event == "profile_finished":
                report = row["report"]
                events.append({"event": "profile", "status": report.get("status"),
                               "qualified": report.get("qualified"),
                               "triton_eligibility": report.get("triton_eligibility"),
                               "speedup_vs_oracle": report.get("speedup_vs_oracle")})
        selected = result.get("selected_candidate")
        entry = {"run_id": run_id, "task": job["task"], "status": result["status"],
                 "public_correct": bool(selected and selected["public_correct"]), "events": events}
        # Keep the most recent events when a trace exceeds its character cap.
        while len(_canonical(entry)) > max_characters and entry["events"]:
            entry["events"] = entry["events"][1:]
            entry["truncated_earlier_events"] = True
        context.append(entry)
    return context, None


# --------------------------------------------------------------------------- objectives


def stage_outcome(summary, run_ids, objective):
    """Objective, correctness rate, and usage over exactly these runs."""
    rows = {row["run_id"]: row for row in summary["runs"]}
    if any(rows.get(run_id, {}).get("status") in {None, "interrupted", "not_run"} for run_id in run_ids):
        return None, "stage evaluation is incomplete"
    by_task, correct_by_task = {}, {}
    usage = {key: 0 for key in ("model_calls", "model_calls_failed", "evaluation_batches",
                                "individual_case_checks", "profile_calls")}
    unknown_tokens = 0
    tokens = {"input": 0, "output": 0, "reasoning": 0}
    wall = 0.0
    errors = {"evaluator_error": 0, "model_error": 0}
    for run_id in run_ids:
        row = rows[run_id]
        correct = row["status"] == "public_correct"
        success = correct
        if objective["name"] == OBJECTIVES[1]:
            profile = row.get("public_profile")
            success = bool(correct and profile and profile.get("qualified") is True
                           and type(profile.get("speedup_vs_oracle")) in {int, float}
                           and profile["speedup_vs_oracle"] >= objective["speedup_threshold"])
        elif objective["name"] == OBJECTIVES[2]:
            # The submission must be public-correct and its latest profile must
            # confirm eligibility on every public case. An unprofiled,
            # inconclusive, or ineligible submission is a failure. Timing
            # stability (``qualified``) is deliberately not required.
            profile = row.get("public_profile")
            success = bool(correct and profile and profile.get("candidate_correctness") is True
                           and profile.get("triton_eligibility") == ELIGIBLE)
        by_task.setdefault(row["task"], []).append(success)
        correct_by_task.setdefault(row["task"], []).append(correct)
        if row["status"] in errors:
            errors[row["status"]] += 1
        run_usage = row["usage"]
        for key in ("model_calls", "model_calls_failed", "evaluation_batches", "individual_case_checks"):
            usage[key] += run_usage[key]
        usage["profile_calls"] += run_usage.get("profiling", {}).get("profile_calls", 0)
        for name in tokens:
            tokens[name] += run_usage["known_" + name + "_tokens"]
            unknown_tokens += run_usage[name + "_tokens_unknown_calls"]
        wall += run_usage["wall_seconds"]

    def task_rate(groups):
        # Aggregate repeats within each task first, then average tasks.
        return sum((Fraction(sum(values), len(values)) for values in groups.values()), Fraction(0)) / len(groups)

    return {"objective": _fraction(task_rate(by_task)), "correct_rate": _fraction(task_rate(correct_by_task)),
            "tasks": len(by_task), "runs": len(run_ids), "errors": errors, "usage": usage,
            "known_tokens": tokens, "token_unknown_call_fields": unknown_tokens,
            "wall_seconds": wall}, None


def decide_promotion(incumbent, finalists):
    """Frozen promotion rule; finalists are in predeclared screening-rank order.

    A finalist is eligible only if both evaluations completed without
    evaluator or model (all-calls-failed) errors, its public correctness rate is not lower than the
    incumbent's, and its objective is strictly greater. Ties keep the
    incumbent; among eligible finalists the highest objective wins and ties go
    to the earlier (higher screening-ranked) finalist.
    """
    comparisons, best = [], None
    base = incumbent.get("selection_validation")
    for candidate in finalists:
        outcome = candidate.get("selection_validation")
        row = {"policy_sha256": candidate["policy_sha256"], "incumbent_policy_sha256": incumbent["policy_sha256"]}
        if base is None or outcome is None:
            row["decision"] = "not_evaluated"
        elif base["errors"]["evaluator_error"] or outcome["errors"]["evaluator_error"]:
            row["decision"] = "inconclusive_evaluator_error"
        elif base["errors"].get("model_error") or outcome["errors"].get("model_error"):
            # Every model call of some run failed (transport/provider). That is
            # infrastructure noise, not evidence about either policy.
            row["decision"] = "inconclusive_model_error"
        elif _read_fraction(outcome["correct_rate"]) < _read_fraction(base["correct_rate"]):
            row["decision"] = "rejected_correctness_constraint"
        elif _read_fraction(outcome["objective"]) <= _read_fraction(base["objective"]):
            row["decision"] = ("rejected_tie_keeps_incumbent"
                               if _read_fraction(outcome["objective"]) == _read_fraction(base["objective"])
                               else "rejected_no_improvement")
        else:
            row["decision"] = "eligible"
            if best is None or _read_fraction(outcome["objective"]) > _read_fraction(best["selection_validation"]["objective"]):
                best = candidate
        if outcome is not None and base is not None:
            row.update(candidate_objective=outcome["objective"], incumbent_objective=base["objective"],
                       candidate_correct_rate=outcome["correct_rate"], incumbent_correct_rate=base["correct_rate"])
        comparisons.append(row)
    selected = best if best is not None else incumbent
    for row in comparisons:
        if row["decision"] == "eligible":
            row["decision"] = "promoted" if row["policy_sha256"] == selected["policy_sha256"] else "eligible_not_best"
    return selected["policy_sha256"], comparisons


# --------------------------------------------------------------------------- outer backend


class ScriptedOuterBackend:
    """Offline outer-model fixture. Its outputs are not model-generated evidence."""

    def __init__(self, fixture_path, model="scripted-outer"):
        self.path = Path(fixture_path).resolve()
        fixture = runner.read_json(self.path)
        if (not isinstance(fixture, dict) or fixture.get("schema_version") != 1
                or fixture.get("purpose") != "offline_outer_smoke"
                or not isinstance(fixture.get("responses"), list)):
            raise ValueError("outer fixture must be an offline_outer_smoke response list")
        for item in fixture["responses"]:
            if not isinstance(item, dict) or len(item) != 1 or not (
                    isinstance(item.get("text"), str) or isinstance(item.get("error"), str)):
                raise ValueError("each outer fixture response is {'text': ...} or {'error': kind}")
        self.responses, self.model, self.calls = fixture["responses"], model, 0

    def identity(self):
        return {"provider": "scripted", "model": self.model,
                "fixture_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
                "usage_kind": "offline_fixture_no_provider_requests"}

    def complete(self, system, prompt):
        index, self.calls = self.calls, self.calls + 1
        if index >= len(self.responses):
            error = RuntimeError("fixture exhausted")
            error.kind = "fixture_exhausted"
            raise error
        item = self.responses[index]
        if "error" in item:
            error = RuntimeError("scripted outer failure")
            error.kind = item["error"] if item["error"].isidentifier() else "scripted_failure"
            raise error
        return ModelReply(item["text"], {"input_tokens": None, "output_tokens": None, "reasoning_tokens": None},
                          model=self.model, response_id=f"scripted-outer-{self.calls}", stop_reason="fixture")


# --------------------------------------------------------------------------- execution


def _write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _write_once(path, data):
    """Write evidence once; on resume the recomputed record must be identical."""
    path = Path(path)
    if path.exists():
        if runner.read_json(path) != json.loads(_canonical(data)):
            raise OptimizerError(f"saved optimizer evidence differs on resume: {path.name}")
        return
    _write_json(path, data)


def optimizer_sources():
    sources = runner._sources()
    sources["optimize_policy_cli"] = runner._hash_file(core.REPO_ROOT / "scripts/optimize_policy.py")
    return sources


class _Optimizer:
    def __init__(self, bundle, plan_path, pack_path, output_root, inner_factory, outer_backend, *,
                 device, timeout, execution_mode):
        self.bundle, self.manifest = bundle, bundle["manifest"]
        self.plan = bundle["plan"]
        self.plan_path, self.pack_path = Path(plan_path), Path(pack_path)
        self.root = Path(output_root)
        self.inner_factory, self.outer = inner_factory, outer_backend
        self.device, self.timeout, self.mode = device, timeout, execution_mode
        self.spent = {stage: {key: 0 for key in SPENT.values()} for stage in STAGES}
        self.candidates = []      # evaluation order; index 0 is the incumbent
        self.by_hash = {}
        self.by_effective_hash = {}
        self.profiling_enabled = bundle["profiling"] is not None
        self.outer_calls = []

    # -- inner evaluation through the shared runner path
    def evaluate(self, candidate, stage):
        run_ids = self.manifest["screening_run_ids" if stage == "screening" else "selection_run_ids"]
        reservation = self.bundle["reservations"][stage]
        budget = self.manifest["budgets"][stage]
        if any(self.spent[stage][SPENT[key]] + reservation[key] > budget[key] for key in STAGE_BUDGETS):
            candidate[stage] = None
            candidate.setdefault("notes", []).append(f"{stage}_not_evaluated_budget_reservation_exceeded")
            return
        stage_root = self.root / "candidates" / candidate["policy_sha256"] / stage
        stage_root.parent.mkdir(parents=True, exist_ok=True)
        summary = runner.execute_plan(
            self.plan_path, self.pack_path, stage_root, self.inner_factory, device=self.device,
            timeout=self.timeout, resume=stage_root.exists(), run_ids=run_ids, execution_mode=self.mode,
            profiling=self.bundle["profiling"], policy_config=candidate["config"])
        outcome, error = stage_outcome(summary, run_ids, self.manifest["objective"])
        if error:
            raise OptimizerError(f"{stage} evaluation of {candidate['policy_sha256']}: {error}")
        for used in SPENT.values():
            self.spent[stage][used] += outcome["usage"][used]
        outcome["output_root"] = str(stage_root.relative_to(self.root))
        candidate[stage] = outcome

    def add_candidate(self, config, origin):
        policy_hash = configs.policy_sha256(config)
        candidate = {"policy_sha256": policy_hash, "origin": origin, "config": config, "order": len(self.candidates)}
        _write_once(self.root / "policies" / (policy_hash + ".json"), config)
        self.candidates.append(candidate)
        self.by_hash[policy_hash] = candidate
        self.by_effective_hash.setdefault(self.effective_hash(config), candidate)
        return candidate

    def surface(self):
        """Editable surface shown to the outer model, narrowed by the manifest."""
        surface = configs.editable_surface(self.manifest["method"], profiling=self.profiling_enabled)
        if self.manifest.get("editable_fields") is not None:
            for section in ("prompts", "controller"):
                surface[section] = {name: spec for name, spec in surface[section].items()
                                    if name in self.bundle["editable"][section]}
            surface["note"] += " This run also freezes every field not listed here."
        return surface

    def effective_hash(self, config):
        value, error = configs.effective_sha256(config, profiling=self.profiling_enabled)
        if error:
            raise OptimizerError(error)
        return value

    def screening_rank(self):
        """Clean screenings first (no evaluator or all-calls-failed model errors).

        Infrastructure failures say nothing about a policy, so a candidate
        whose screening contains them is ranked after every clean candidate.
        """
        evaluated = [item for item in self.candidates if item.get("screening") is not None]
        return sorted(evaluated, key=lambda item: (bool(item["screening"]["errors"]["evaluator_error"]
                                                        or item["screening"]["errors"].get("model_error")),
                                                   -_read_fraction(item["screening"]["objective"]),
                                                   -_read_fraction(item["screening"]["correct_rate"]),
                                                   item["order"]))

    # -- outer calls, charged to a separate ledger
    def outer_call(self, *, purpose, round_index, proposal_index, system, prompt):
        index = len(self.outer_calls) + 1
        limit = self.manifest["budgets"]["outer"]["max_outer_model_calls"]
        if index > limit:
            return None
        directory = self.root / "outer"
        record_path, started = directory / f"call-{index:04d}.json", directory / f"call-{index:04d}.started"
        request = {"index": index, "purpose": purpose, "round": round_index, "proposal_index": proposal_index,
                   "system_sha256": _text_hash(system), "prompt_sha256": _text_hash(prompt)}
        if record_path.exists():
            record = runner.read_json(record_path)
            if any(record.get(key) != value for key, value in request.items()):
                raise OptimizerError("outer call request changed on resume")
            self.outer_calls.append(record)
            return record
        if started.exists():
            raise OptimizerError(f"interrupted outer call {index}; its cost is unknown, inspect before rerunning")
        (directory / f"call-{index:04d}.prompt.txt").write_text(prompt, encoding="utf-8")
        started.write_text(_canonical(request) + "\n", encoding="utf-8")
        begin = time.monotonic()
        record = dict(request, system=system, prompt_path=f"call-{index:04d}.prompt.txt")
        try:
            reply = self.outer.complete(system, prompt)
            if not isinstance(reply.text, str) or not isinstance(reply.usage, dict):
                raise ValueError("invalid outer model response")
            usage = json.loads(_canonical(reply.usage))
            record.update(status="ok", response_text=reply.text, usage=usage, model=reply.model,
                          response_id=reply.response_id, stop_reason=reply.stop_reason)
        except Exception as exc:  # sanitized: no provider body or credentials are retained
            kind = getattr(exc, "kind", type(exc).__name__)
            kind = kind if isinstance(kind, str) and kind.isidentifier() else type(exc).__name__
            status = getattr(exc, "status_code", None)
            record.update(status="failed", error_kind=kind, status_code=status if type(status) is int else None,
                          response_text=None,
                          usage={"input_tokens": None, "output_tokens": None, "reasoning_tokens": None})
        record["wall_seconds"] = time.monotonic() - begin
        _write_json(record_path, record)
        started.unlink()
        self.outer_calls.append(record)
        return record

    def ledger(self):
        totals = {"calls": len(self.outer_calls),
                  "failed_calls": sum(call["status"] == "failed" for call in self.outer_calls),
                  "by_purpose": {}, "wall_seconds": sum(call["wall_seconds"] for call in self.outer_calls)}
        for call in self.outer_calls:
            totals["by_purpose"][call["purpose"]] = totals["by_purpose"].get(call["purpose"], 0) + 1
        for name in ("input", "output", "reasoning"):
            values = [call["usage"].get(name + "_tokens") for call in self.outer_calls]
            unknown = sum(value is None for value in values)
            known = sum(value for value in values if value is not None)
            totals["known_" + name + "_tokens"] = known
            totals[name + "_tokens_unknown_calls"] = unknown
            totals[name + "_tokens"] = None if unknown else known
        totals["max_outer_model_calls"] = self.manifest["budgets"]["outer"]["max_outer_model_calls"]
        return {"calls": [{key: value for key, value in call.items() if key not in {"system", "response_text"}}
                          for call in self.outer_calls], "totals": totals}

    # -- the bounded search
    def run(self):
        search = self.manifest["search"]
        anchors = self.bundle["anchors"]
        incumbent = self.add_candidate(anchors["initial"], {"kind": "anchor", "name": "initial"})
        manual = self.add_candidate(anchors["manual"], {"kind": "anchor", "name": "manual"})
        self.evaluate(incumbent, "screening")
        self.evaluate(manual, "screening")
        proposals = []
        for round_index in range(1, search["rounds"] + 1):
            parent = self.screening_rank()[0]
            context, error = development_trace_context(
                self.plan, self.root / parent["screening"]["output_root"],
                self.manifest["screening_run_ids"], set(self.manifest["screening_run_ids"]),
                max_runs=self.manifest["trace_context"]["max_runs"],
                max_characters=self.manifest["trace_context"]["max_characters_per_run"])
            if error:
                raise OptimizerError(error)
            round_records = []
            surface = self.surface()
            shown_surface = {key: value for key, value in surface.items() if key != "controller" or value}
            system = outer_system(surface)
            for proposal_index in range(1, search["proposals_per_round"] + 1):
                proposal_id = f"r{round_index}-p{proposal_index}"
                prompt = _canonical({
                    "round": round_index, "proposal_index": proposal_index,
                    "proposal_attempts_in_this_round": search["proposals_per_round"],
                    "parent_policy_sha256": parent["policy_sha256"],
                    "parent_policy_editable_fields": editable_view(parent["config"], surface),
                    "editable_surface": shown_surface,
                    "objective": self.manifest["objective"],
                    "parent_development_screening": {key: parent["screening"][key]
                                                     for key in ("objective", "correct_rate", "errors", "usage")},
                    "development_traces": context,
                    "earlier_proposals_this_round": [
                        {**{key: item.get(key) for key in ("proposal_id", "status", "rejection_reason",
                                                           "motivation")},
                         "validation_feedback": (None if item["status"] == "valid" else
                                                 rejection_feedback(item["rejection_reason"], surface))}
                        for item in round_records],
                })
                call = self.outer_call(purpose="proposal", round_index=round_index,
                                       proposal_index=proposal_index, system=system, prompt=prompt)
                record = {"proposal_id": proposal_id, "round": round_index, "proposal_index": proposal_index,
                          "parent_policy_sha256": parent["policy_sha256"],
                          "outer_call_index": None if call is None else call["index"],
                          "raw_response": None if call is None else call.get("response_text"),
                          "outer_usage": None if call is None else call["usage"],
                          "motivation": None, "proposal": None, "policy_sha256": None,
                          "status": None, "rejection_reason": None}
                if call is None:
                    record.update(status="not_generated", rejection_reason="outer_budget_exhausted")
                elif call["status"] == "failed":
                    record.update(status="invalid", rejection_reason="outer_call_failed:" + call["error_kind"])
                else:
                    config, error = parse_proposal(call["response_text"], parent["config"],
                                                   name=f"{self.manifest['name']}-{proposal_id}"[:64],
                                                   profiling=self.profiling_enabled,
                                                   editable=self.bundle["editable"])
                    parsed, _ = configs.parse_json(_extract_json_text(call["response_text"])[0] or "null")
                    record["proposal"] = parsed if isinstance(parsed, dict) else None
                    if isinstance(parsed, dict) and isinstance(parsed.get("motivation"), str):
                        record["motivation"] = parsed["motivation"]
                    if error:
                        record.update(status="invalid", rejection_reason=error)
                    elif (configs.policy_sha256(config) in self.by_hash
                          or self.effective_hash(config) in self.by_effective_hash):
                        # Behaviorally identical to an earlier candidate (same
                        # effective fields), even if an inert field differs.
                        record.update(status="invalid", rejection_reason="duplicate_policy",
                                      policy_sha256=configs.policy_sha256(config))
                    else:
                        candidate = self.add_candidate(config, {"kind": "proposal", "proposal_id": proposal_id})
                        record.update(status="valid", policy_sha256=candidate["policy_sha256"])
                        self.evaluate(candidate, "screening")
                round_records.append(record)
                _write_once(self.root / "proposals" / f"{proposal_id}.json", record)
            proposals.extend(round_records)

        # Finalists: predeclared count, by screening rank, excluding the incumbent.
        ranked = [item for item in self.screening_rank() if item is not incumbent]
        finalists = ranked[:search["finalists"]]
        self.evaluate(incumbent, "selection_validation")
        for candidate in finalists:
            self.evaluate(candidate, "selection_validation")
        selected_hash, comparisons = decide_promotion(incumbent, finalists)
        return self.finish(incumbent, finalists, proposals, selected_hash, comparisons)

    def finish(self, incumbent, finalists, proposals, selected_hash, comparisons):
        selected = self.by_hash[selected_hash]
        selected_config = selected["config"]
        _write_json(self.root / "selected_policy.json", selected_config)
        stage_cost = {stage: copy.deepcopy(self.spent[stage]) for stage in STAGES}
        ledger = self.ledger()
        _write_json(self.root / "outer_ledger.json", ledger)
        search_model_calls = (ledger["totals"]["calls"] + stage_cost["screening"]["model_calls"]
                              + stage_cost["selection_validation"]["model_calls"])
        amortization = None
        base, chosen = incumbent.get("selection_validation"), selected.get("selection_validation")
        if base is not None and chosen is not None:
            delta = _read_fraction(chosen["objective"]) - _read_fraction(base["objective"])
            correct_runs = _read_fraction(base["correct_rate"]) * base["runs"]
            per_success = (Fraction(base["usage"]["model_calls"]) / correct_runs) if correct_runs else None
            amortization = {
                "objective_delta_vs_incumbent": _fraction(delta),
                "search_model_calls_total": search_model_calls,
                "incumbent_model_calls_per_correct_run": None if per_success is None else _fraction(per_success),
                "deployment_tasks_to_repay_search_model_calls": (
                    math.ceil(search_model_calls / (delta * per_success)) if delta > 0 and per_success else None),
                "assumption": ("Values one extra solved task at the incumbent's selection-stage model calls per "
                               "correct run. Model calls only; tokens, GPU work, and wall time are reported "
                               "separately and not converted."),
            }

        def public(candidate):
            return {key: candidate.get(key) for key in ("policy_sha256", "origin", "order", "screening",
                                                       "selection_validation", "notes")}

        result = {
            "schema_version": 1, "kind": "tritongym_policy_optimizer_result",
            "description": ("Bounded trace-driven policy-configuration optimization on public development "
                            "and selection-validation jobs. Not a final or private evaluation."),
            "execution_mode": self.mode,
            "manifest_sha256": self.bundle["manifest_sha256"], "plan_id": self.plan["plan_id"],
            "objective": self.manifest["objective"], "correctness_constraint": CORRECTNESS_CONSTRAINT,
            "tie_rule": TIE_RULE, "incumbent_policy_sha256": incumbent["policy_sha256"],
            "selected_policy_sha256": selected_hash, "selected_policy_path": "selected_policy.json",
            "promoted": selected_hash != incumbent["policy_sha256"],
            "frozen_for_final_evaluation": True, "final_evaluation": "not_run",
            "finalists": [item["policy_sha256"] for item in finalists],
            "comparisons": comparisons,
            "candidates": [public(item) for item in self.candidates],
            "rejected_candidates": [public(item) for item in self.candidates if item["policy_sha256"] != selected_hash],
            "proposals": proposals,
            "costs": {"outer_search": {"outer_model": ledger["totals"],
                                       "inner_development_evaluation": stage_cost},
                      "deployment_per_run": {
                          "selected": None if chosen is None else {
                              key: value / chosen["runs"] for key, value in chosen["usage"].items()},
                          "incumbent": None if base is None else {
                              key: value / base["runs"] for key, value in base["usage"].items()}},
                      "budgets": self.manifest["budgets"]},
            "amortization": amortization,
        }
        _write_json(self.root / "optimizer_result.json", result)
        return result


def run_optimizer(manifest_path, plan_path, pack_path, output_root, inner_factory, outer_backend, *,
                  device="cpu", timeout=30, resume=False, execution_mode="model_experiment"):
    """Run the bounded optimizer; raises OptimizerError/ValueError on failure."""
    if execution_mode not in {"offline_smoke", "model_experiment"}:
        raise ValueError("unsupported execution mode")
    bundle, error = load_manifest(manifest_path, plan_path, pack_path)
    if error:
        raise ValueError(f"invalid optimizer manifest: {error}")
    outer_identity = json.loads(_canonical(outer_backend.identity()))
    if (outer_identity.get("provider") == "scripted") != (execution_mode == "offline_smoke"):
        raise ValueError("a scripted outer model requires offline_smoke inner runs, and vice versa")
    identity = {"schema_version": 1, "manifest": bundle["manifest"], "manifest_sha256": bundle["manifest_sha256"],
                "plan_sha256": runner._hash_file(plan_path), "plan_id": bundle["plan"]["plan_id"],
                "anchor_policy_sha256": {name: configs.policy_sha256(config)
                                         for name, config in bundle["anchors"].items()},
                "source_sha256": optimizer_sources(), "outer_backend": outer_identity,
                "execution_mode": execution_mode, "device": device, "timeout": timeout,
                "reservations": bundle["reservations"], "maximum_reservations": bundle["maximum_reservations"]}
    root = Path(output_root)
    if root.exists():
        if not resume or not (root / "optimizer.json").is_file():
            raise ValueError("output already exists; resume only a matching optimizer run")
        if runner.read_json(root / "optimizer.json") != json.loads(_canonical(identity)):
            raise ValueError("optimizer configuration changed; use a new output directory")
    else:
        root.mkdir(parents=True)
        for name in ("policies", "outer", "proposals", "candidates"):
            (root / name).mkdir()
        _write_json(root / "optimizer.json", identity)
    optimizer = _Optimizer(bundle, plan_path, pack_path, root, inner_factory, outer_backend,
                           device=device, timeout=timeout, execution_mode=execution_mode)
    result = optimizer.run()
    if optimizer_sources() != identity["source_sha256"]:
        raise OptimizerError("optimizer sources changed during execution")
    return result
