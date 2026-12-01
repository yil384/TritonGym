"""Leader-SS: a shared-session adaptation of the historical LeaderAgent workflow.

This is not a faithful reproduction of ``benchmark/agents/leader_agent.py``.
It replays that file's ``execute_workflow`` decision rules and reuses its
prompt builders unchanged, but every model call goes through
``ExperimentSession.model`` and every evaluation through
``ExperimentSession.check``/``profile``. No raw client, legacy evaluator, web
request, private case, hidden retry, or abstract cost is used. The historical
abstract budget is retained only as a control counter, never reported as cost.
docs/tritongym2-leader-adapter.md lists every deliberate compatibility change.
"""
from __future__ import annotations

import hashlib
import json
import math

from benchmark.agents.leader_agent import LeaderAgent
from benchmark.taskpacks import core

from .session import BudgetExceeded, EvaluationError, IdentityChanged, ModelCallError, SessionError


LABEL = "Leader-SS (shared-session adaptation)"
HISTORICAL_SOURCE = "benchmark/agents/leader_agent.py"
# Pinned bytes of the historical baseline. Changing them changes the prompts or
# control logic, so the adapter refuses to run until this record is reviewed.
HISTORICAL_SOURCE_SHA256 = "2da8d0dd910fdaca7152383331a131e879b26542a10f25057ac92c9641707b43"

# Literal system prompts from leader_agent.py:194 and leader_agent.py:369.
GENERATE_SYSTEM = ("You are an expert Triton GPU kernel developer. Generate efficient "
                   "and correct code based on the provided diff context.")
ANALYZE_SYSTEM = "You are a code analysis expert. Provide deep insights and recommendations."
# Default caller instruction from leader_agent.py:950 (benchmark/cli.py passes None by default).
DEFAULT_INSTRUCTIONS = ("Your task is to iteratively improve the provided PyTorch operator "
                        "by generating a Triton implementation.")
MAX_ERROR_CHARS = 4000
# leader_agent.py:698-701 builds the analysis "Context:" block by iterating a set
# literal, so its key order depends on PYTHONHASHSEED. Leader-SS emits the same
# keys and values in this fixed order (the order written in that source).
CONTEXT_KEY_ORDER = ("torch_code", "instructions", "error_history", "recommendations",
                     "current_code", "analysis", "iteration")

FROZEN_CONFIG = {
    "label": LABEL,
    "adapter_version": 2,
    "historical_source": HISTORICAL_SOURCE,
    "historical_source_sha256": HISTORICAL_SOURCE_SHA256,
    "max_iterations": 4,
    "control_counter": {"initial": 40.0, "per_iteration": 3.0, "search": 1.5,
                        "search_gate": 2.0, "optimize_gate": 3.0,
                        "semantics": "historical decision counter only; not a cost"},
    "system_prompts": {"generate": GENERATE_SYSTEM, "analyze": ANALYZE_SYSTEM},
    "initial_instructions": DEFAULT_INSTRUCTIONS,
    "torch_code": "public task contract as sorted-key JSON",
    "historical_max_tokens_not_applied": {"generate": 8192, "analyze": 200},
    "max_error_chars": MAX_ERROR_CHARS,
    "analysis_context_key_order": list(CONTEXT_KEY_ORDER),
    "stop_before_unaffordable_check": ("no analysis or generation call when fewer than one check batch "
                                       "or fewer case checks than public cases remain"),
    "tools": {
        "llm_code_generator": "session.model(purpose=leader_generate)",
        "llm_analyzer": "session.model(purpose=leader_analysis|leader_optimization_analysis)",
        "llm_planner": "unreachable in historical workflow; not invoked",
        "code_verifier": "historical source precheck, then session.check (all public cases)",
        "performance_profiler": "session.profile on publicly correct candidates when enabled",
        "execution_evaluator": "verifier then profiler, as in the historical workflow",
        "knowledge_retriever": "unreachable in historical workflow; not invoked",
        "web_searcher": "disabled for every method; treated as an empty result",
    },
}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def historical_source_status():
    """Return (sha256, None) when the pinned Leader source is intact, else (None, error)."""
    path = core.REPO_ROOT / HISTORICAL_SOURCE
    try:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        return None, f"historical Leader source unreadable: {type(exc).__name__}"
    if actual != HISTORICAL_SOURCE_SHA256:
        return None, "historical Leader source changed; review the compatibility record and pin"
    return actual, None


def adapter_identity():
    """Frozen prompt/control identity recorded in run metadata and the trace."""
    return {"label": LABEL, "config": json.loads(json.dumps(FROZEN_CONFIG)),
            "config_sha256": _digest(FROZEN_CONFIG)}


class _HistoricalPrompts(LeaderAgent):
    """Leader's own prompt/history helpers without its model client or tools."""

    def __init__(self):  # Deliberately skips client construction (leader_agent.py:66-82).
        self.max_iterations = FROZEN_CONFIG["max_iterations"]
        self.current_iteration = 0
        self.available_budget = FROZEN_CONFIG["control_counter"]["initial"]
        self.previous_code = None
        self.generated_codes = []
        self.code_diffs = []

    def _make_context_serializable(self, context):
        """Historical pruning (leader_agent.py:696-717) with hash-seed-independent key order."""
        serializable = super()._make_context_serializable(context)
        unknown = set(serializable) - set(CONTEXT_KEY_ORDER)
        if unknown:  # The pinned source makes this unreachable; never drop a field silently.
            raise SessionError(f"unordered Leader context fields: {sorted(unknown)}")
        return {key: serializable[key] for key in CONTEXT_KEY_ORDER if key in serializable}


class _Stop(Exception):
    def __init__(self, reason, status="completed"):
        super().__init__(reason)
        self.reason, self.status = reason, status


def _check_error(check):
    """Public failure text standing in for the legacy compiler/verifier message."""
    parts = [f"status={check.get('status')}"]
    if check.get("message"):
        parts.append(str(check["message"]))
    for case in check.get("cases", []):
        if case.get("status") == "correct":
            continue
        detail = case.get("message") or case.get("mismatches", [])[:3]
        parts.append(f"case {case.get('case_id')}: {case.get('status')} {detail}")
    text = "; ".join(parts)
    return text if len(text) <= MAX_ERROR_CHARS else text[:MAX_ERROR_CHARS] + "..."


def _profile_latency(report):
    """Geometric-mean qualified candidate latency in ms, or None when unqualified."""
    if not report.get("qualified"):
        return None
    try:
        values = [row["candidate_timing"]["median_ms"] for row in report["cases"]]
    except (KeyError, TypeError):
        return None
    if not values or any(type(value) not in {int, float} or value <= 0 for value in values):
        return None
    return math.exp(sum(math.log(value) for value in values) / len(values))


def _currently_correct(entry):
    profile = entry.get("profile")
    return bool(entry["check"]["all_correct"]) and not (
        profile is not None and profile.get("candidate_correctness") is False)


def run_leader(session):
    """Run Leader-SS; return a PolicyOutcome whose code was checked in this session."""
    from .policies import PolicyOutcome

    _, error = historical_source_status()
    if error:
        raise SessionError(error)
    identity = adapter_identity()
    recorded = session.identity["metadata"].get("leader_adapter")
    if recorded is not None and recorded != identity:
        raise SessionError("run metadata records a different Leader-SS configuration")
    session.record_action("leader_adapter_started", {"label": LABEL, "config_sha256": identity["config_sha256"],
                                                     "historical_source_sha256": HISTORICAL_SOURCE_SHA256})
    state = _HistoricalPrompts()
    contract = session.task()
    counter = FROZEN_CONFIG["control_counter"]
    known, order = {}, []  # candidate hash -> latest public evidence; check order.
    best = None
    stats = {"steps": 0, "failures": 0}
    context = {"torch_code": json.dumps(contract, sort_keys=True, allow_nan=False),
               "instructions": DEFAULT_INSTRUCTIONS, "error_history": [], "search_results": []}

    def step(name, iteration, **details):
        session.record_action("leader_step", {"step": name, "iteration": iteration,
                                              "control_counter": state.available_budget, **details})

    def ask(system, prompt, purpose):
        """Return (text, None) or (None, failure kind); budget/evaluator stops raise."""
        stats["steps"] += 1
        try:
            return session.model(system, prompt, purpose=purpose).text, None
        except BudgetExceeded:
            stats["steps"] -= 1  # Denied before any attempt was charged.
            raise _Stop("model_budget_exhausted") from None
        except ModelCallError as exc:
            stats["failures"] += 1
            session.record_action("leader_model_call_failed", {"purpose": purpose, "kind": exc.kind,
                                                               "treated_as": "empty reply; no retry"})
            return None, exc.kind
        except EvaluationError:
            raise _Stop("evaluator_unavailable", "evaluator_error") from None

    def analyze(analysis_context, purpose):
        text, _ = ask(ANALYZE_SYSTEM, state._build_analysis_prompt(analysis_context), purpose)
        text = text or ""
        return text, state._extract_recommendations(text)

    def evaluate(code):
        """Historical _evaluate_execution (leader_agent.py:583-595) through the session."""
        if "def " not in code and "import " not in code:  # leader_agent.py:405-406
            return {"verification": {"success": False, "error": "Code doesn't contain function definition"},
                    "profiling": {"success": False, "error": "not profiled"}, "overall_success": False}
        try:
            check = session.check(code)
        except BudgetExceeded:
            raise _Stop("evaluation_budget_exhausted") from None
        except EvaluationError:
            raise _Stop("evaluator_unavailable", "evaluator_error") from None
        digest = check["candidate_sha256"]
        prior = known.get(digest, {}).get("profile")
        known[digest] = {"code": code, "check": check}
        if prior is not None and prior.get("candidate_correctness") is False:
            known[digest]["profile"] = prior
        order.append(digest)
        if check.get("failure_class") == "evaluator_error":
            raise _Stop("evaluator_failed", "evaluator_error")
        if not _currently_correct(known[digest]):
            error = (_check_error(check) if not check["all_correct"]
                     else "repeated-call correctness failure in an earlier public profile")
            return {"verification": {"success": False, "error": error, "stage": "verification"},
                    "profiling": {"success": False, "error": "not profiled"},
                    "overall_success": False, "candidate_sha256": digest}
        profiling = {"success": True, "latency_ms": "unknown", "stage": "profiling",
                     "status": "profiling_disabled"}
        if session.profiling_enabled:
            if session.snapshot()["profiling"]["remaining_calls"] < 1:
                profiling["status"] = "profile_budget_exhausted"
            else:
                try:
                    report = session.profile(digest)
                except BudgetExceeded:
                    report = None
                    profiling["status"] = "profile_budget_exhausted"
                except EvaluationError:
                    raise _Stop("profiler_failed", "evaluator_error") from None
                except IdentityChanged:
                    raise
                except SessionError:
                    report = None
                    profiling["status"] = "profile_unavailable"
                if report is not None:
                    known[digest]["profile"] = report
                    if session.snapshot()["terminal_status"] == "evaluator_error":
                        raise _Stop("profiler_failed", "evaluator_error")
                    latency = _profile_latency(report)
                    profiling.update(status=report.get("status"), qualified=report.get("qualified"),
                                     latency_ms="unknown" if latency is None else latency)
                    if report.get("candidate_correctness") is False:
                        profiling.update(success=False, error="public profile found repeated-call incorrect output")
        return {"verification": {"success": True, "stage": "verification"}, "profiling": profiling,
                "overall_success": profiling["success"], "candidate_sha256": digest}

    def check_affordable():
        """Same pre-call guard as the baseline policies (policies.py, start of the loop)."""
        remaining = session.snapshot()["remaining"]
        return (remaining["evaluation_batches"] >= 1
                and remaining["individual_case_checks"] >= len(contract["cases"]))

    def latency_key(digest):
        latency = known[digest].get("profile") and _profile_latency(known[digest]["profile"])
        return float("inf") if latency is None else latency

    def outcome(reason, status="completed"):
        choice = best if best is not None and _currently_correct(known[best]) else None
        if choice is None:
            # Stale-evidence guard: prefer a still-correct candidate, first lowest latency wins.
            correct = [digest for digest in dict.fromkeys(order) if _currently_correct(known[digest])]
            if correct:
                choice = min(correct, key=latency_key)
            elif order:
                choice = order[-1]  # leader_agent.py:908 returns the last attempt; here the last checked one.
        if status == "completed" and stats["steps"] and stats["failures"] == stats["steps"]:
            status, reason = "model_error", "model_calls_failed"
        return PolicyOutcome(None if choice is None else known[choice]["code"], status, reason, stats["steps"])

    error_history = []
    try:
        for iteration in range(state.max_iterations):  # leader_agent.py:775
            state.current_iteration = iteration + 1
            if state.available_budget <= 0:
                return outcome("leader_control_counter_exhausted")
            if not check_affordable():  # Step 1 and generation only feed a check.
                return outcome("evaluation_budget_exhausted")
            if iteration == 0 or error_history:  # Step 1, leader_agent.py:784-798
                analysis_context = {**context, "error_history": error_history, "iteration": iteration}
                if iteration > 0:
                    analysis_context["previous_diff"] = state._get_previous_diff_for_prompt(iteration)
                step("analysis", iteration)
                context["analysis"], context["recommendations"] = analyze(analysis_context, "leader_analysis")
            if iteration % 2 == 0 and state.available_budget > counter["search_gate"]:  # Step 2, :801-811
                step("web_search_disabled", iteration, results=0)
                context["search_results"] = []
                state.available_budget -= counter["search"]
            generation_context = {**context, "error_history": error_history, "iteration": iteration}
            generation_context["previous_diff"] = state._get_previous_diff_for_prompt(iteration)
            step("generate", iteration)
            text, _ = ask(GENERATE_SYSTEM, state._build_diff_based_generation_prompt(generation_context),
                          "leader_generate")
            try:
                code = state.decode(text or "")
            except ValueError:  # Historical decode cannot unpack an empty fenced block.
                code = ""
            if not code:  # leader_agent.py:828-830: no evaluation, no counter update.
                session.record_action("leader_invalid_generation", {"iteration": iteration,
                                                                    "reason": "empty_code"})
                continue
            test_result = evaluate(code)
            if "candidate_sha256" not in test_result:
                session.record_action("leader_invalid_generation", {"iteration": iteration,
                                                                    "reason": "precheck_failed"})
            state._store_code_history(code, iteration, context, test_result)
            state._store_code_diff(code, iteration, context)
            if test_result["overall_success"]:  # leader_agent.py:847-877
                digest = test_result["candidate_sha256"]
                if best is None or latency_key(digest) < latency_key(best):
                    best = digest
                if state.available_budget > counter["optimize_gate"] and iteration < state.max_iterations - 1:
                    if not check_affordable():  # The analysis would only feed an uncheckable generation.
                        return outcome("evaluation_budget_exhausted")
                    step("optimization_analysis", iteration)
                    analysis, recommendations = analyze({
                        **context, "current_performance": test_result["profiling"], "stage": "optimization",
                        "previous_diff": state._get_previous_diff_for_prompt(iteration)},
                        "leader_optimization_analysis")
                    context["optimization_analysis"] = analysis
                    context["optimization_recommendations"] = recommendations
                    latency = test_result["profiling"].get("latency_ms", "unknown")
                    context["instructions"] = f"Optimize for better performance. Current latency: {latency} ms."
                else:
                    return outcome("leader_workflow_finished")
            else:  # leader_agent.py:879-893
                if test_result["verification"]["success"] is False:
                    error_msg = test_result["verification"].get("error", "Unknown error")
                else:
                    error_msg = test_result["profiling"].get("error", "Unknown error")
                error_history.append(error_msg)
                context["previous_errors"] = error_history[-2:]
                context["instructions"] = f"Fix the error: {error_msg}"
            state.available_budget -= counter["per_iteration"]
        return outcome("leader_max_iterations")
    except _Stop as stop:
        return outcome(stop.reason, stop.status)
