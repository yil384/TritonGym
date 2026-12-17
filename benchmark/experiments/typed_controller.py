"""Typed state/action controller on the shared experiment session.

The controller, not the model, classifies every checked candidate into a small
set of evidence states and offers only the actions that are meaningful for the
current state. One model response is one charged model call and carries both
the chosen action and, for a write action, the complete source. The final
submission is chosen by a fixed rule: public correctness first, observed Triton
eligibility second, qualified speed last.

This is a frozen starting controller for comparison with the ``dynamic`` and
``fixed`` baselines. It uses the same session, tools, and budgets, and never
sees private feedback. Its prompts and settings are recorded by hash; they are
frozen. A policy configuration may replace only the base system text and add
one guidance segment; the action protocol, states, selection rule, and
settings are not editable.
"""
from __future__ import annotations

import hashlib
import json
import re

from ..taskpacks import core
from . import policy_config as configs
from .session import BudgetExceeded, EvaluationError, ModelCallError, SessionError


LABEL = "typed state/action controller v3"

# Candidate evidence states. Missing evidence is its own state, never a zero.
FAILED = "failed"                              # latest public check is not all-correct
INVALIDATED = "invalidated"                    # a public profile found repeated-call incorrect output
CORRECT_UNPROFILED = "correct_unprofiled"      # correct; eligibility and speed unknown
PROFILE_INCONCLUSIVE = "profile_inconclusive"  # profiled; eligibility was not established either way
INELIGIBLE = "ineligible"                      # correct; a profile observed a Triton-eligibility violation
ELIGIBLE_UNTIMED = "eligible_untimed"          # correct and eligible; no qualified timing
TIMED = "timed"                                # correct, eligible, qualified speed versus the oracle
STATES = (FAILED, INVALIDATED, CORRECT_UNPROFILED, PROFILE_INCONCLUSIVE, INELIGIBLE, ELIGIBLE_UNTIMED, TIMED)
_ELIGIBILITY_RANK = {TIMED: 2, ELIGIBLE_UNTIMED: 2, CORRECT_UNPROFILED: 1, PROFILE_INCONCLUSIVE: 1, INELIGIBLE: 0}
_PROFILABLE = (CORRECT_UNPROFILED, PROFILE_INCONCLUSIVE, ELIGIBLE_UNTIMED)

WRITE_ACTIONS = ("new_approach", "repair", "make_eligible", "optimize")
ACTIONS = WRITE_ACTIONS + ("profile", "stop")
# Which write intent a base candidate's state allows.
_INTENT_FOR_STATE = {FAILED: "repair", INVALIDATED: "repair", INELIGIBLE: "make_eligible",
                     CORRECT_UNPROFILED: "optimize", PROFILE_INCONCLUSIVE: "optimize",
                     ELIGIBLE_UNTIMED: "optimize", TIMED: "optimize"}

# The base system text is the default of the editable `system` segment (policy_config.py).
SYSTEM = configs.TYPED_SYSTEM
PROTOCOL = (
    "\nEach turn you receive a JSON state. `candidates` lists every checked candidate with a "
    "controller-assigned `state`: failed (public check not all-correct), invalidated (a profile "
    "found incorrect repeated-call output), correct_unprofiled (correct; eligibility and speed "
    "unknown), profile_inconclusive (profiled, eligibility not established), ineligible (correct, "
    "but a profile observed a Triton-eligibility violation, listed under `eligibility_problems`), "
    "eligible_untimed (correct and eligible, no qualified timing), timed (correct, eligible, with "
    "`speedup_vs_oracle`). `sources` holds the complete source of the candidates you may build on. "
    "`legal_actions` lists the only actions accepted this turn."
    "\nReturn one JSON object only, with no other text. Write actions: "
    '{"action":"new_approach","code":"complete Python source","reason":"...","expect":"..."} '
    "starts from scratch; "
    '{"action":"repair","base":"cN","code":"...","reason":"...","expect":"..."} fixes a failed or '
    "invalidated base; "
    '{"action":"make_eligible","base":"cN","code":"...","reason":"...","expect":"..."} removes the '
    "listed eligibility violation from a correct base without changing its results; "
    '{"action":"optimize","base":"cN","code":"...","reason":"...","expect":"..."} makes a correct '
    "base faster. Every write action submits `code` to all public cases and uses one evaluation "
    "batch. `base` names the candidate the new source is derived from. Source that is byte-identical "
    "to an already checked candidate is rejected without a check; submit it only if it differs."
    "\nOther actions: "
    '{"action":"stop","reason":"..."} ends the run.'
    "\n`reason` is a short hypothesis. `expect` is the observation that would confirm it. "
    "You do not choose the final submission: the controller submits the best candidate by a fixed "
    "rule (correct before incorrect, eligible before ineligible, then qualified speed). Every "
    "response consumes one model call, including an invalid or illegal one."
)
PROFILE_PROTOCOL = (
    "\nThis run enables a bounded public profiling tool. It checks runtime Triton eligibility and "
    "repeated-call correctness, then measures latency against a pinned oracle. It is diagnostic "
    "feedback, not an official score, and has its own small budget (`profile_calls_remaining`). "
    'A write action may add "profile_if_correct":true to profile the new candidate in the same '
    "turn when its public check passes; this uses one profile call and no extra model call. "
    '{"action":"profile","candidate":"cN","reason":"..."} profiles an existing correct candidate '
    "and uses one model call and one profile call. While profile calls remain, a correct_unprofiled "
    "candidate cannot be a base: profile it first, so that optimization starts from known eligibility. "
    "The controller keeps one further profile call in reserve to verify the final submission."
)

# Frozen for the first comparison. Recorded by hash in the run metadata and trace.
FROZEN_CONFIG = {
    "label": LABEL,
    "schema_version": 1,
    "prompts": {"system": SYSTEM, "protocol": PROTOCOL, "profile_protocol": PROFILE_PROTOCOL},
    "selection": {
        "order": ["publicly_correct", "eligibility_rank", "qualified_speed", "correct_case_count"],
        "eligibility_rank": {"eligible": 2, "unknown": 1, "ineligible": 0},
        # A timed candidate replaces a timed best only when faster by more than this fraction.
        "min_relative_speed_gain": 0.05,
        "tie": "earliest_checked",
    },
    # v3: a long failure detail keeps its start (the source location) and its end (the
    # exception), not only its first characters. See docs/tritongym2-typed-controller.md.
    "state_view": {"max_candidates_listed": 8, "max_failed_cases_listed": 3, "max_detail_characters": 400,
                   "detail_head_characters": 100, "sources_shown": ["best", "latest"]},
    "decoding": "strict_single_json_object",
    # v2, after the first nine live runs (2026-12-04): see docs/tritongym2-typed-controller.md.
    "reject_already_checked_source": True,
    "require_profile_before_building_on_unprofiled": True,
    "reserved_final_profile_calls": 1,
}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def controller_identity():
    return {"label": LABEL, "config": json.loads(json.dumps(FROZEN_CONFIG)),
            "config_sha256": _digest(FROZEN_CONFIG)}


def _speed(profile):
    value = profile.get("speedup_vs_oracle", profile.get("speedup_vs_oracle_matched"))
    return value if type(value) in {int, float} and value > 0 else None


def eligibility(profile, case_count):
    """'eligible', 'ineligible', or 'unknown' from the per-case runtime observations."""
    statuses = [(case.get("eligibility") or {}).get("status") for case in profile.get("cases", [])
                if isinstance(case, dict)]
    if "ineligible" in statuses:
        return "ineligible"
    if len(statuses) == case_count and statuses and all(status == "eligible" for status in statuses):
        return "eligible"
    return "unknown"


def classify(entry, case_count):
    """Map the latest public evidence for one candidate to its typed state."""
    check, profile = entry["check"], entry.get("profile")
    if profile is not None and profile.get("candidate_correctness") is False:
        return INVALIDATED
    if not check.get("all_correct"):
        return FAILED
    if profile is None:
        return CORRECT_UNPROFILED
    observed = eligibility(profile, case_count)
    if observed == "ineligible":
        return INELIGIBLE
    if observed == "eligible":
        return TIMED if profile.get("qualified") and _speed(profile) is not None else ELIGIBLE_UNTIMED
    return PROFILE_INCONCLUSIVE


def _correct_cases(entry):
    return sum(case.get("status") == "correct" for case in entry["check"].get("cases", []))


def better(new, old, case_count):
    """Fixed selection rule: should ``new`` replace ``old`` as the best candidate?"""
    new_state, old_state = classify(new, case_count), classify(old, case_count)
    new_rank, old_rank = _ELIGIBILITY_RANK.get(new_state), _ELIGIBILITY_RANK.get(old_state)
    if (new_rank is None) != (old_rank is None):  # exactly one is publicly correct
        return old_rank is None
    if new_rank is None:  # neither is correct: prefer more passing cases, never an invalidated source
        if (new_state == INVALIDATED) != (old_state == INVALIDATED):
            return old_state == INVALIDATED
        return _correct_cases(new) > _correct_cases(old)
    if new_rank != old_rank:
        return new_rank > old_rank
    if (new_state == TIMED) != (old_state == TIMED):
        return new_state == TIMED
    if new_state == TIMED:
        margin = FROZEN_CONFIG["selection"]["min_relative_speed_gain"]
        return _speed(new["profile"]) > _speed(old["profile"]) * (1 + margin)
    return False


_OMISSION_RESERVE = 40  # room for the omission marker inside the bound


def _trim(value, limit, head):
    """Bound a failure detail to ``limit`` characters without losing either end.

    Compiler and runtime errors put the source location first and the
    exception last, with the quoted source between them. A detail that fits is
    returned unchanged. A longer one keeps its first ``head`` characters and as
    much of its end as the bound allows, and states how much was left out.
    """
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
    if len(text) <= limit:
        return text
    tail = limit - head - _OMISSION_RESERVE
    return f"{text[:head]} ...[{len(text) - head - tail} characters omitted]... {text[-tail:]}"


def summarize(name, entry, case_count):
    """Compact public evidence for one candidate; never the full tool report."""
    view = FROZEN_CONFIG["state_view"]
    check, profile = entry["check"], entry.get("profile")
    state = classify(entry, case_count)
    row = {"id": name, "made_by": entry["made_by"], "base": entry["base"], "state": state,
           "cases_correct": f"{_correct_cases(entry)}/{case_count}"}
    if state == FAILED:
        row["check_status"] = check.get("status")
        if check.get("message"):
            row["check_message"] = _trim(check["message"], view["max_detail_characters"],
                                         view["detail_head_characters"])
        failed = [case for case in check.get("cases", []) if case.get("status") != "correct"]
        row["failed_cases"] = [
            {"case": case.get("case_id"), "status": case.get("status"),
             "detail": _trim(case.get("message") or case.get("mismatches", [])[:2], view["max_detail_characters"],
                             view["detail_head_characters"])}
            for case in failed[:view["max_failed_cases_listed"]]]
        if len(failed) > view["max_failed_cases_listed"]:
            row["failed_cases_not_listed"] = len(failed) - view["max_failed_cases_listed"]
    if profile is not None:
        row["profile_status"] = profile.get("status")
        problems = []
        for case in profile.get("cases", []):
            evidence = case.get("eligibility") or {}
            if evidence.get("status") == "ineligible":
                problems.append({"case": case.get("case_id"), "reason": evidence.get("reason"),
                                 "denied_ops": evidence.get("denied_ops") or {},
                                 "observation_problems": evidence.get("observation_problems") or []})
        if problems:
            row["eligibility_problems"] = problems[:view["max_failed_cases_listed"]]
        if state == TIMED:
            row["speedup_vs_oracle"] = _speed(profile)
        elif state == ELIGIBLE_UNTIMED:
            row["untimed_cases"] = [case.get("case_id") for case in profile.get("cases", [])
                                    if case.get("status") != "profiled"][:view["max_failed_cases_listed"]]
    return row


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_decision_key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("nonfinite_json")


_FIELDS = {
    "new_approach": {"action", "code", "reason", "expect", "profile_if_correct"},
    "repair": {"action", "base", "code", "reason", "expect", "profile_if_correct"},
    "make_eligible": {"action", "base", "code", "reason", "expect", "profile_if_correct"},
    "optimize": {"action", "base", "code", "reason", "expect", "profile_if_correct"},
    "profile": {"action", "candidate", "reason", "expect"},
    "stop": {"action", "reason"},
}


def decode_decision(text):
    """Strictly decode one typed action; raises ValueError with a short public reason."""
    from .policies import decode_source

    if not isinstance(text, str) or len(text.encode()) > 1_100_000:
        raise ValueError("invalid_decision_size")
    try:
        decision = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("invalid_decision_json") from exc
    if not isinstance(decision, dict):
        raise ValueError("decision_must_be_object")
    action = decision.get("action")
    if not isinstance(action, str) or action not in _FIELDS or set(decision) - _FIELDS[action]:
        raise ValueError("unknown_action_or_field")
    for key in ("reason", "expect"):
        if not isinstance(decision.get(key, ""), str) or len(decision.get(key, "")) > 8192:
            raise ValueError(f"invalid_{key}")
    if action in WRITE_ACTIONS:
        if type(decision.get("profile_if_correct", False)) is not bool:
            raise ValueError("invalid_profile_if_correct")
        decision["code"] = decode_source(decision.get("code"))
    for key in ("base", "candidate"):
        if key in _FIELDS[action] and (not isinstance(decision.get(key), str)
                                       or re.fullmatch(r"c[1-9][0-9]{0,3}", decision[key]) is None):
            raise ValueError(f"invalid_{key}")
    return decision


def run_typed(session, prompts=None):
    """Run the typed controller; return a PolicyOutcome whose code was checked in this session.

    ``prompts`` holds the validated editable segments of a policy configuration
    (``system`` and ``dynamic_guidance``). ``None`` is the frozen default.
    """
    from .policies import PolicyOutcome

    identity = controller_identity()
    recorded = session.identity["metadata"].get("typed_controller")
    if recorded is not None and recorded != identity:
        raise SessionError("run metadata records a different typed-controller configuration")
    session.record_action("typed_controller_started", {"label": LABEL, "config_sha256": identity["config_sha256"]})
    view = FROZEN_CONFIG["state_view"]
    contract = session.task()
    case_count = len(contract["cases"])
    profiling = session.profiling_enabled
    base, guidance = (SYSTEM, "") if prompts is None else (prompts["system"], prompts["dynamic_guidance"])
    system = base + PROTOCOL + (PROFILE_PROTOCOL if profiling else "") + ("\n" + guidance if guidance else "")
    known, names = {}, {}  # candidate hash -> latest evidence; hash -> stable short id in first-check order
    latest = None
    last_issue = None
    steps = failures = 0

    def by_name(name):
        return next((digest for digest, short in names.items() if short == name), None)

    def state_of(digest):
        return classify(known[digest], case_count)

    def best():
        choice = None
        for digest in known:  # insertion order: the earliest checked candidate wins ties
            if choice is None or better(known[digest], known[choice], case_count):
                choice = digest
        return choice

    def outcome(reason, status="completed"):
        # Final verification: never submit an unprofiled candidate while a profile call remains.
        while status == "completed" and profiling:
            choice = best()
            if (choice is None or state_of(choice) != CORRECT_UNPROFILED
                    or session.snapshot()["profiling"]["remaining_calls"] < 1):
                break
            session.record_action("profile", {"candidate_sha256": choice, "candidate": names[choice],
                                              "reason": "final verification of the candidate about to be submitted"})
            result = profile_once(choice)
            if result == "evaluator_error":
                status, reason = "evaluator_error", "profiler_failed"
            elif result != "ok":
                break
        choice = best()
        if status == "completed" and steps and failures == steps:
            status, reason = "model_error", "model_calls_failed"
        session.record_action("typed_selection", {
            "candidate_sha256": choice, "candidate": names.get(choice),
            "state": None if choice is None else state_of(choice),
            "states": {names[digest]: state_of(digest) for digest in known}})
        return PolicyOutcome(None if choice is None else known[choice]["code"], status, reason, steps)

    def profile_remaining():
        """Profile calls the model may spend; the reserve is held back for final verification."""
        if not profiling:
            return 0
        return max(0, session.snapshot()["profiling"]["remaining_calls"] - FROZEN_CONFIG["reserved_final_profile_calls"])

    def can_check():
        remaining = session.snapshot()["remaining"]
        return remaining["evaluation_batches"] >= 1 and remaining["individual_case_checks"] >= case_count

    def sources_shown():
        shown = []
        for digest in (best(), latest):
            if digest is not None and digest not in shown:
                shown.append(digest)
        return shown

    def legal_actions():
        """Typed action set for the current state; write actions are per visible base."""
        legal = []
        if can_check():
            legal.append({"action": "new_approach"})
            for digest in sources_shown():
                if state_of(digest) == CORRECT_UNPROFILED and profile_remaining() > 0:
                    continue  # evidence first: this candidate is offered to `profile`, not as a base
                legal.append({"action": _INTENT_FOR_STATE[state_of(digest)], "base": names[digest]})
        if profile_remaining() > 0:
            legal += [{"action": "profile", "candidate": names[digest]}
                      for digest in known if state_of(digest) in _PROFILABLE]
        return legal + ([{"action": "stop"}] if known else [])

    def profile_once(digest):
        """One profile attempt: 'ok', 'evaluator_error', or a short public reason it was not run."""
        try:
            report = session.profile(digest)
        except BudgetExceeded:
            return "profile_budget_exhausted"
        except EvaluationError:
            return "evaluator_error"
        except SessionError:
            return "profile_requires_a_currently_correct_checked_candidate"
        known[digest]["profile"] = report
        return "evaluator_error" if session.snapshot()["terminal_status"] == "evaluator_error" else "ok"

    def run_profile(digest):
        """Profile one candidate. Returns a terminal PolicyOutcome or None to continue."""
        nonlocal last_issue
        result = profile_once(digest)
        if result == "evaluator_error":
            return outcome("profiler_failed", "evaluator_error")
        if result != "ok":
            last_issue = result
        return None

    while session.snapshot()["remaining"]["model_calls"] > 0:
        legal = legal_actions()
        if not any(option["action"] != "stop" for option in legal):
            return outcome("no_useful_action_left" if known else "evaluation_budget_exhausted")
        listed = list(known)[-view["max_candidates_listed"]:]
        top = best()
        if top is not None and top not in listed:
            listed.insert(0, top)
        state = {"task": contract,
                 "candidates": [summarize(names[digest], known[digest], case_count) for digest in listed],
                 "candidates_not_listed": len(known) - len(listed),
                 "best": names.get(top), "latest": names.get(latest),
                 "sources": {names[digest]: known[digest]["code"] for digest in sources_shown()},
                 "remaining": session.snapshot()["remaining"],
                 "legal_actions": legal,
                 "last_response_issue": last_issue}
        if profiling:
            state["profile_calls_remaining"] = profile_remaining()
        steps += 1
        try:
            reply = session.model(system, json.dumps(state, sort_keys=True, allow_nan=False), purpose="typed_decision")
        except BudgetExceeded:
            steps -= 1  # Denied before any attempt was charged.
            return outcome("model_budget_exhausted")
        except ModelCallError as exc:
            failures += 1
            last_issue = f"model_request_failed:{exc.kind}"
            continue
        except EvaluationError:
            return outcome("evaluator_unavailable", "evaluator_error")
        try:
            decision = decode_decision(reply.text)
            action = decision["action"]
            if action == "profile" and not profiling:
                raise ValueError("unknown_action_or_field")
            if decision.get("profile_if_correct") and not profiling:
                raise ValueError("unknown_action_or_field")
            target = {key: decision[key] for key in ("base", "candidate") if key in decision}
            if {"action": action, **target} not in legal:
                raise ValueError("action_not_legal_in_this_state")
        except ValueError as exc:
            last_issue = str(exc)
            session.record_action("invalid_decision", {"reason": last_issue, "method": "typed",
                                                       "legal_actions": legal})
            continue
        last_issue = None
        subject = by_name(decision.get("base") or decision.get("candidate") or "")
        session.record_action("typed_decision", {
            "action": action, "reason": decision.get("reason", ""), "expect": decision.get("expect", ""),
            "subject": names.get(subject), "subject_sha256": subject,
            "subject_state": None if subject is None else state_of(subject),
            "profile_if_correct": bool(decision.get("profile_if_correct", False)),
            "best_before": names.get(top), "legal_actions": legal})
        if action == "stop":
            return outcome("policy_stop")
        if action == "profile":
            ended = run_profile(subject)
            if ended is not None:
                return ended
            continue
        code = decision["code"]
        repeated = core.code_sha256(code)
        if repeated in known:  # No check is spent and the earlier evidence for these bytes is kept.
            last_issue = f"submitted_source_was_already_checked_as_{names[repeated]}"
            session.record_action("invalid_decision", {"reason": last_issue, "method": "typed",
                                                       "candidate_sha256": repeated})
            continue
        try:
            check = session.check(code)
        except BudgetExceeded:
            return outcome("evaluation_budget_exhausted")
        except EvaluationError:
            return outcome("evaluator_unavailable", "evaluator_error")
        digest = check["candidate_sha256"]
        entry = {"code": code, "check": check, "made_by": action, "base": names.get(subject)}
        names[digest] = f"c{len(names) + 1}"
        known[digest] = entry
        latest = digest
        if check["status"] in {"reference_error", "evaluator_error"} or check.get("failure_class") == "evaluator_error":
            return outcome("evaluator_failed", "evaluator_error")
        if decision.get("profile_if_correct") and state_of(digest) == CORRECT_UNPROFILED and profile_remaining() > 0:
            session.record_action("profile", {"candidate_sha256": digest, "candidate": names[digest],
                                              "reason": "profile_if_correct requested with the write action"})
            ended = run_profile(digest)
            if ended is not None:
                return ended
        session.record_action("typed_observation", {
            "candidate": names[digest], "candidate_sha256": digest, "state": state_of(digest),
            "best_after": names.get(best())})
    return outcome("model_budget_exhausted")
