"""Small, explicit baseline policies using the same budgeted session.

These are executable starting policies, not optimized or benchmark-leading
controllers. Optional public profiling shares a separately capped tool across
all methods. Private feedback is never part of this action space.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import re

from . import policy_config as configs
from .session import BudgetExceeded, EvaluationError, ModelCallError, SessionError


METHODS = ("dynamic", "fixed", "resampling")
# Leader-SS is opt-in and dispatched to its shared-session adapter (leader_adapter.py).
# The typed state/action controller is opt-in and dispatched to typed_controller.py.
ALL_METHODS = METHODS + ("leader", "typed")
SYSTEM = (
    "You write Triton GPU kernels for an explicitly specified task. Follow the "
    "public input/output and mutation contract exactly. Tensor allocation and "
    "metadata handling may use PyTorch; implement the computation in Triton. "
    "Public checks currently establish correctness only, not Triton eligibility "
    "or performance. Never infer a speedup from a correctness pass."
)
# The action protocol and profiling-tool text describe fixed tool contracts.
# They are not part of a policy configuration's editable surface.
ACTION_PROTOCOL = (
    '\nChoose one action and return one JSON object only: '
    '{"action":"evaluate","code":"complete Python source","reason":"short hypothesis"}, '
    '{"action":"restart","reason":"why a fresh attempt helps"}, '
    '{"action":"select","candidate_sha256":"an already checked hash","reason":"why"}, '
    'or {"action":"stop","reason":"why"}. '
    'Evaluate submits code to all public cases. Restart clears visible trajectory '
    'feedback but preserves the best candidate and all consumed resources. '
    'Select ends the run with that checked candidate; stop uses the best checked '
    'candidate. Every response consumes one model call, including invalid actions.'
)
DYNAMIC_SYSTEM = SYSTEM + ACTION_PROTOCOL
PROFILE_SYSTEM = (
    '\nThis run also enables a bounded public profiling tool for previously '
    'correct candidates. It checks runtime Triton eligibility and repeated '
    'correctness, then measures synchronized invocation latency against a pinned '
    'oracle. This is diagnostic feedback, not an official score. Unstable or '
    'unqualified timings give no speedup. Profile attempts and all repeated work '
    'have a separate recorded budget.'
)
PROFILE_ACTION = (
    '\nYou may also return {"action":"profile","candidate_sha256":"an already '
    'correct checked hash","reason":"why measuring helps"}. This uses one '
    'profile attempt without restoring any model or correctness-check budget.'
)


@dataclass(frozen=True)
class PolicyOutcome:
    code: str | None
    status: str
    reason: str
    steps: int


def decode_source(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty_source")
    stripped = text.strip()
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", stripped, re.S)
    if "```" in stripped:
        if len(blocks) != 1:
            raise ValueError("expected_one_python_block")
        stripped = blocks[0].strip()
    if len(stripped.encode()) > 1_048_576:
        raise ValueError("source_too_large")
    try:
        ast.parse(stripped)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("invalid_python_source") from exc
    return stripped + "\n"


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_decision_key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("nonfinite_json")


def decode_decision(text, *, allow_profile=False):
    if not isinstance(text, str) or len(text.encode()) > 1_100_000:
        raise ValueError("invalid_decision_size")
    try:
        decision = json.loads(text, object_pairs_hook=_unique_object,
                              parse_constant=_reject_constant)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("invalid_decision_json") from exc
    if not isinstance(decision, dict):
        raise ValueError("decision_must_be_object")
    action = decision.get("action")
    allowed = {"evaluate": {"action", "code", "reason"},
               "restart": {"action", "reason"}, "stop": {"action", "reason"},
               "select": {"action", "candidate_sha256", "reason"}}
    if allow_profile:
        allowed["profile"] = {"action", "candidate_sha256", "reason"}
    if not isinstance(action, str) or action not in allowed or set(decision) - allowed[action]:
        raise ValueError("unknown_action_or_field")
    if not isinstance(decision.get("reason", ""), str) or len(decision.get("reason", "")) > 8192:
        raise ValueError("invalid_reason")
    if action == "evaluate":
        decision["code"] = decode_source(decision.get("code"))
    if action in {"select", "profile"} and (not isinstance(decision.get("candidate_sha256"), str)
            or re.fullmatch(r"[a-f0-9]{64}", decision["candidate_sha256"]) is None):
        raise ValueError("invalid_candidate_hash")
    return decision


def _quality(candidate):
    check, profile = candidate["check"], candidate.get("profile")
    invalidated = profile is not None and profile.get("candidate_correctness") is False
    correct = bool(check.get("all_correct")) and not invalidated
    qualified = correct and profile is not None and profile["qualified"]
    # One run uses one timing protocol; matched reports name their metric separately.
    speed = profile.get("speedup_vs_oracle", profile.get("speedup_vs_oracle_matched")) if qualified else 0
    return (correct, bool(qualified), speed,
            0 if invalidated else sum(row.get("status") == "correct" for row in check.get("cases", [])))


def run_policy(method, session, config=None):
    """Run a bounded starting policy; return a checked selection for finish().

    ``config`` is an optional validated policy configuration (see
    policy_config.py). ``None`` means the original default policy. Leader-SS
    keeps its frozen historical prompts, so it never accepts a policy config.
    """
    if method == "leader":
        if config is not None:
            raise ValueError("Leader-SS uses its frozen adapter configuration; policy configs are not supported")
        from .leader_adapter import run_leader
        return run_leader(session)
    if method == "typed":
        from .typed_controller import run_typed
        if config is None:
            return run_typed(session)
        config, error = configs.validate_policy_config(config)
        if error:
            raise ValueError(f"invalid policy config: {error}")
        if config["method"] != method:
            raise ValueError("policy config method differs from the run method")
        return run_typed(session, config["prompts"])
    if method not in METHODS:
        raise ValueError(f"unsupported policy: {method}")
    if config is None:
        config = configs.default_config(method)
    else:
        config, error = configs.validate_policy_config(config)
        if error:
            raise ValueError(f"invalid policy config: {error}")
        if config["method"] != method:
            raise ValueError("policy config method differs from the run method")
    prompts, controller = config["prompts"], config["controller"]
    history_window = controller["recent_history_window"]
    revision_window = controller["revision_history_window"]
    contract = session.task()
    original_prompt = (prompts["task_instruction"] +
                       json.dumps(contract, sort_keys=True, allow_nan=False))
    known, history = {}, []
    best = None
    last_feedback = None
    steps = 0
    model_failures = 0
    profiling = session.profiling_enabled

    def profile_candidate(candidate):
        nonlocal best, last_feedback
        try:
            report = session.profile(candidate)
        except BudgetExceeded:
            last_feedback = "profile_budget_exhausted"
            return False
        except EvaluationError:
            return True
        except SessionError:
            last_feedback = "profile_requires_a_currently_correct_checked_candidate"
            return False
        known[candidate]["profile"] = report
        best = max(known, key=lambda key: _quality(known[key]))
        history.append({"candidate_sha256": candidate, "code": known[candidate]["code"],
                        "check": known[candidate]["check"], "profile": report})
        last_feedback = None
        return session.snapshot()["terminal_status"] == "evaluator_error"

    def outcome(reason, status="completed", selected=None):
        selected = best if selected is None else selected
        return PolicyOutcome(known[selected]["code"] if selected is not None else None,
                             status, reason, steps)

    # Every loop iteration makes exactly one charged call. A policy can never
    # replenish budgets by restarting or by producing an invalid action.
    while session.snapshot()["remaining"]["model_calls"] > 0:
        remaining = session.snapshot()["remaining"]
        can_profile = (profiling and session.snapshot()["profiling"]["remaining_calls"] > 0
                       and any(_quality(candidate)[0] for candidate in known.values()))
        if remaining["evaluation_batches"] < 1 or remaining["individual_case_checks"] < len(contract["cases"]):
            if method != "dynamic" or not can_profile:
                return outcome("evaluation_budget_exhausted")
        if method == "resampling":
            prompt, system = original_prompt, prompts["system"]
        elif method == "fixed":
            prompt = original_prompt
            if history:
                prompt += prompts["revision_instruction"] + json.dumps(
                    history[-1] if revision_window == 1 else history[-revision_window:])
            if last_feedback:
                prompt += prompts["last_issue_prefix"] + last_feedback
            system = prompts["system"]
        else:
            prompt = json.dumps({"task": contract, "remaining": remaining,
                                 "best_candidate": best,
                                 "recent_history": history[-history_window:] if history_window else [],
                                 "last_response_issue": last_feedback,
                                 **({"profiling": session.snapshot()["profiling"]} if profiling else {})},
                                sort_keys=True, allow_nan=False)
            system = prompts["system"] + ACTION_PROTOCOL
        if profiling:
            system += PROFILE_SYSTEM + (PROFILE_ACTION if method == "dynamic" else "")
        if method == "dynamic" and prompts["dynamic_guidance"]:
            system += "\n" + prompts["dynamic_guidance"]
        steps += 1
        try:
            reply = session.model(system, prompt, purpose="decision" if method == "dynamic" else "generate")
        except BudgetExceeded:
            return outcome("model_budget_exhausted")
        except ModelCallError as exc:
            model_failures += 1
            last_feedback = f"model_request_failed:{exc.kind}"
            continue
        except EvaluationError:
            return outcome("evaluator_unavailable", "evaluator_error")
        try:
            decision = decode_decision(reply.text, allow_profile=profiling) if method == "dynamic" else {
                "action": "evaluate", "code": decode_source(reply.text),
                "reason": "independent sample" if method == "resampling" else "fixed generate/check/revise schedule",
            }
        except ValueError as exc:
            last_feedback = str(exc)
            session.record_action("invalid_decision", {"reason": last_feedback, "method": method})
            continue
        action = decision["action"]
        session.record_action(action, {key: value for key, value in decision.items() if key not in {"code", "action"}})
        if action == "stop":
            return outcome("policy_stop")
        if action == "restart":
            history, last_feedback = [], None
            continue
        if action == "select":
            selected = decision["candidate_sha256"]
            if selected not in known:
                last_feedback = "selection_was_not_checked_in_this_run"
                session.record_action("invalid_selection", {"candidate_sha256": selected})
                continue
            return outcome("policy_selection", selected=selected)
        if action == "profile":
            candidate = decision["candidate_sha256"]
            if profile_candidate(candidate):
                return outcome("profiler_failed", "evaluator_error")
            continue
        code = decision["code"]
        try:
            check = session.check(code)
        except BudgetExceeded:
            return outcome("evaluation_budget_exhausted")
        except EvaluationError:
            return outcome("evaluator_unavailable", "evaluator_error")
        candidate = check["candidate_sha256"]
        prior = known.get(candidate, {}).get("profile")
        known[candidate] = {"code": code, "check": check}
        if prior is not None and prior.get("candidate_correctness") is False:
            known[candidate]["profile"] = prior
        # A repeated source can fail after an earlier pass. Always choose from
        # the latest observations; insertion order gives an explicit first-tie rule.
        best = max(known, key=lambda key: _quality(known[key]))
        history.append({"candidate_sha256": candidate, **known[candidate]})
        last_feedback = None
        if check["status"] in {"reference_error", "evaluator_error"} or check.get("failure_class") == "evaluator_error":
            return outcome("evaluator_failed", "evaluator_error")
        if (profiling and method != "dynamic" and controller["profile_after_correct"]
                and _quality(known[candidate])[0]
                and session.snapshot()["profiling"]["remaining_calls"] > 0
                and session.snapshot()["remaining"]["model_calls"]
                >= controller["profile_min_remaining_model_calls"]):
            session.record_action("profile", {"candidate_sha256": candidate,
                                              "reason": "fixed profile-after-correct schedule"})
            if profile_candidate(candidate):
                return outcome("profiler_failed", "evaluator_error")
    return outcome("model_calls_failed" if model_failures == steps else "model_budget_exhausted",
                   "model_error" if model_failures == steps and steps else "completed")
