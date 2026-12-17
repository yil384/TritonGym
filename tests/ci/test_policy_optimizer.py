"""Bounded outer policy optimizer: manifest caps, ledger, isolation, promotion, resume."""
import copy
import hashlib
import json
import shutil

import pytest

from benchmark.experiments import optimizer, policy_config as pc, runner
from benchmark.experiments.models import ModelReply
from benchmark.taskpacks import core
from scripts import optimize_policy
from scripts.plan_harness_experiments import build_plan


EXAMPLES = core.REPO_ROOT / "examples/policies"
FIXTURE = core.REPO_ROOT / "examples/experiments/offline-candidates.json"
CANDIDATES = json.loads(FIXTURE.read_text())["candidates"]
VALID = {"motivation": "Traces show a wrong first evaluation; add an explicit edge-case check.",
         "prompts": {"dynamic_guidance": "PROMOTE-ME: check boundary masking before evaluating."},
         "controller": {"recent_history_window": 2}}


def checker(task, code, *, protocol_version, device, **kwargs):
    """Fast stand-in: the fixture's second candidate is correct, the first is wrong."""
    correct = code == CANDIDATES[task["id"]][1]
    return {"status": "correct" if correct else "wrong", "all_correct": correct,
            "cases": [{"case_id": case["id"], "status": "correct" if correct else "wrong", "mismatches": []}
                      for case in task["cases"]],
            "task_id": task["id"], "protocol_version": protocol_version, "device": device,
            "candidate_sha256": core.code_sha256(code), **core.task_fingerprints(task),
            "case_count": len(task["cases"]), "latency_ms": None,
            "timing_status": "not_measured", "triton_eligibility": "not_checked"}


class PromptSensitiveBackend:
    """Offline inner fixture whose behavior depends on the policy's system prompt."""

    def __init__(self, job, *, fail_if_called=False):
        self.job, self.fail = job, fail_if_called
        self.calls = 0

    def identity(self):
        return {"provider": "fake", "model": self.job["model"], "variant": "prompt-sensitive"}

    def complete(self, system, prompt):
        if self.fail:
            raise AssertionError("inner backend called on resume")
        self.calls += 1
        code = CANDIDATES[self.job["task"]][1 if "PROMOTE-ME" in system else 0]
        decision = ({"action": "evaluate", "code": code, "reason": "fixture"} if self.calls == 1
                    else {"action": "stop", "reason": "fixture"})
        return ModelReply(json.dumps(decision), {"input_tokens": 5, "output_tokens": 2, "reasoning_tokens": 0},
                          model=self.job["model"], response_id="fake", stop_reason="stop")


class ListOuter:
    def __init__(self, items, provider="fake-outer"):
        self.items, self.provider, self.calls = list(items), provider, 0

    def identity(self):
        return {"provider": self.provider, "model": "outer-test"}

    def complete(self, system, prompt):
        assert system.startswith(optimizer.OUTER_SYSTEM + " You may edit ONLY these fields")
        self.systems = getattr(self, "systems", []) + [system]
        index, self.calls = self.calls, self.calls + 1
        item = self.items[index]
        if isinstance(item, Exception):
            raise item
        return ModelReply(item, {"input_tokens": 100, "output_tokens": 20, "reasoning_tokens": None},
                          model="outer-test", response_id=f"o{index}", stop_reason="stop")


def setup(tmp_path, *, edit=None, methods=("dynamic",), repeats=1):
    pack = tmp_path / "pack.json"
    pack.write_bytes((core.REPO_ROOT / "benchmark/taskpacks/development.json").read_bytes())
    plan = build_plan(pack, model="scripted-smoke", methods=methods, operators=("add", "log_softmax", "matmul"),
                      repeats=repeats, max_model_calls=2, max_evaluations=2, validation_families=["normalization"])
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    for name in ("initial.json", "manual.json"):
        shutil.copy(EXAMPLES / name, tmp_path / name)
    manifest = json.loads((EXAMPLES / "offline-smoke-manifest.json").read_text())
    jobs = [job for job in plan["jobs"] if job["method"] == "dynamic"]
    manifest.update(plan_id=plan["plan_id"], pack_sha256=plan["pack_sha256"],
                    screening_run_ids=[job["run_id"] for job in jobs if job["split"] == "development"],
                    selection_run_ids=[job["run_id"] for job in jobs if job["split"] == "selection_validation"])
    scale = repeats
    for stage in ("screening", "selection_validation"):
        for key in manifest["budgets"][stage]:
            manifest["budgets"][stage][key] *= scale
    if edit:
        edit(manifest, plan)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path, plan_path, pack, plan, manifest


def run(tmp_path, outer, *, out="opt", resume=False, inner=None, edit=None, setup_result=None):
    path, plan_path, pack, plan, manifest = setup_result or setup(tmp_path, edit=edit)
    factory = inner or (lambda job: PromptSensitiveBackend(job))
    return optimizer.run_optimizer(path, plan_path, pack, tmp_path / out, factory, outer,
                                   resume=resume, execution_mode="model_experiment")


def test_example_manifest_validates_against_the_documented_smoke_plan(tmp_path):
    pack = core.REPO_ROOT / "benchmark/taskpacks/development.json"
    plan = build_plan(pack, model="scripted-smoke", methods=("dynamic",), repeats=1, max_model_calls=2,
                      max_evaluations=2, validation_families=["normalization"])
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    bundle, error = optimizer.load_manifest(EXAMPLES / "offline-smoke-manifest.json", tmp_path / "plan.json", pack)
    assert error is None, error
    assert bundle["maximum_reservations"]["outer_model_calls"] == 4
    assert bundle["reservations"]["screening"]["max_model_calls"] == 4


def _set(path, value):
    def edit(manifest, plan):
        target = manifest
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return edit


BAD_MANIFESTS = {
    "three_rounds": _set(("search", "rounds"), 3),
    "zero_rounds": _set(("search", "rounds"), 0),
    "four_proposals": _set(("search", "proposals_per_round"), 4),
    "too_many_finalists": _set(("search", "finalists"), 6),
    "zero_finalists": _set(("search", "finalists"), 0),
    "weighted_objective": _set(("objective",), {"name": "public_all_case_correct_task_rate",
                                                "weights": {"tokens": 0.1}}),
    "unknown_objective": _set(("objective",), {"name": "score_mix"}),
    "faster_without_profiling": _set(("objective",), {"name": "public_correct_and_faster_task_rate",
                                                      "speedup_threshold": 1.0}),
    "screening_budget_short": _set(("budgets", "screening", "max_model_calls"), 7),
    "selection_budget_short": _set(("budgets", "selection_validation", "max_evaluation_batches"), 3),
    "missing_outer_budget": _set(("budgets", "outer"), {}),
    "unknown_budget": _set(("budgets", "screening", "max_dollars"), 5),
    "anchor_hash": _set(("anchors", "manual", "policy_sha256"), "0" * 64),
    "initial_not_default": _set(("anchors", "initial"), {"path": "manual.json", "policy_sha256":
                                                         json.loads((EXAMPLES / "offline-smoke-manifest.json")
                                                                    .read_text())["anchors"]["manual"]["policy_sha256"]}),
    "manual_equals_initial": _set(("anchors", "manual"), {"path": "initial.json", "policy_sha256":
                                                          pc.policy_sha256(pc.default_config())}),
    "unknown_field": _set(("evaluator",), "legacy"),
    "plan_id": _set(("plan_id",), "0" * 20),
    "constraint": _set(("correctness_constraint",), "none"),
    "tie_rule": _set(("tie_rule",), "prefer_challenger"),
    "trace_context": _set(("trace_context", "max_runs"), 0),
    "method": _set(("method",), "fixed"),
    "eligible_without_profiling": _set(("objective",), {"name": "public_correct_and_eligible_task_rate"}),
    "eligible_with_parameters": _set(("objective",), {"name": "public_correct_and_eligible_task_rate",
                                                      "speedup_threshold": 1.0}),
    "editable_field_not_read": _set(("editable_fields",), {"prompts": ["task_instruction"], "controller": []}),
    "editable_nothing": _set(("editable_fields",), {"prompts": [], "controller": []}),
    "editable_missing_section": _set(("editable_fields",), {"prompts": ["system"]}),
    # The example manual anchor lengthens the history window, which this freezes.
    "editable_freezes_a_manual_change": _set(("editable_fields",), {"prompts": ["system", "dynamic_guidance"],
                                                                    "controller": []}),
}


def _swap_splits(manifest, plan):
    manifest["screening_run_ids"], manifest["selection_run_ids"] = (manifest["selection_run_ids"],
                                                                    manifest["screening_run_ids"])


def _mix_selection_into_screening(manifest, plan):
    manifest["screening_run_ids"] = manifest["screening_run_ids"] + manifest["selection_run_ids"]


def _unknown_run(manifest, plan):
    manifest["selection_run_ids"] = ["not-a-run"]


def _duplicate_run(manifest, plan):
    manifest["screening_run_ids"] = manifest["screening_run_ids"][:1] * 2


BAD_MANIFESTS.update(swapped_splits=_swap_splits, selection_in_screening=_mix_selection_into_screening,
                     unknown_run=_unknown_run, duplicate_run=_duplicate_run)


@pytest.mark.parametrize("name", sorted(BAD_MANIFESTS))
def test_invalid_manifests_fail_before_any_backend_or_output(tmp_path, name):
    path, plan_path, pack, plan, manifest = setup(tmp_path, edit=BAD_MANIFESTS[name])
    bundle, error = optimizer.load_manifest(path, plan_path, pack)
    assert bundle is None and error
    with pytest.raises(ValueError, match="invalid optimizer manifest"):
        optimizer.run_optimizer(path, plan_path, pack, tmp_path / "opt",
                                lambda job: pytest.fail("inner backend constructed"),
                                ListOuter([]), execution_mode="model_experiment")
    assert not (tmp_path / "opt").exists()


def test_plan_with_other_methods_is_rejected(tmp_path):
    path, plan_path, pack, plan, manifest = setup(tmp_path, methods=("dynamic", "fixed"))
    assert "differ from manifest method" in optimizer.load_manifest(path, plan_path, pack)[1]


@pytest.mark.parametrize("response, reason", [
    (json.dumps({"motivation": "m", "budgets": {"screening": {}}}), "immutable_surface_violation:budgets"),
    (json.dumps({"motivation": "m", "limits": {"max_model_calls": 20}}), "immutable_surface_violation:limits"),
    (json.dumps({"motivation": "m", "evaluator": "lenient"}), "immutable_surface_violation:evaluator"),
    (json.dumps({"motivation": "m", "splits": {"development": []}}), "immutable_surface_violation:splits"),
    (json.dumps({"motivation": "m", "metric": "speed"}), "immutable_surface_violation:metric"),
    (json.dumps({"motivation": "m", "tools": ["shell"]}), "immutable_surface_violation:tools"),
    (json.dumps({"motivation": "m", "method": "fixed"}), "immutable_surface_violation:method"),
    (json.dumps({"motivation": "m", "controller": {"max_model_calls": 20}}),
     "immutable_surface_violation:controller.max_model_calls"),
    (json.dumps({"motivation": "m", "controller": {"evaluation_budget": 9}}),
     "immutable_surface_violation:controller.evaluation_budget"),
    (json.dumps({"motivation": "m", "prompts": {"tolerances": "loose"}}),
     "immutable_surface_violation:prompts.tolerances"),
    (json.dumps({"motivation": "m", "prompts": {"greeting": "hi"}}), "unknown_field:prompts.greeting"),
    (json.dumps({"motivation": "m", "notes": "x"}), "unknown_field:notes"),
    (json.dumps({"motivation": "m", "controller": {"recent_history_window": 50}}), "invalid_config:"),
    (json.dumps({"motivation": "m"}), "no_changes"),
    (json.dumps({"prompts": {"system": "x"}}), "missing_or_invalid_motivation"),
    ("{not json", "invalid_json"),
    ("```json\n{}\n```\n```json\n{}\n```", "expected exactly one fenced JSON block"),
    ("", "empty_or_oversized_response"),
])
def test_proposals_outside_the_editable_surface_are_rejected(response, reason):
    config, error = optimizer.parse_proposal(response, pc.default_config(), name="p")
    assert config is None and error.startswith(reason)


def test_valid_fenced_proposal_only_changes_editable_fields():
    parent = pc.default_config()
    config, error = optimizer.parse_proposal("```json\n" + json.dumps(VALID) + "\n```", parent, name="p1")
    assert error is None
    assert config["prompts"]["dynamic_guidance"] == VALID["prompts"]["dynamic_guidance"]
    assert config["controller"]["recent_history_window"] == 2
    assert config["method"] == parent["method"] and config["prompts"]["system"] == parent["prompts"]["system"]
    assert parent == pc.default_config()


@pytest.mark.parametrize("method, profiling, update, reason", [
    ("dynamic", True, {"prompts": {"task_instruction": "X"}}, "inert_field:prompts.task_instruction"),
    ("dynamic", True, {"prompts": {"revision_instruction": "X"}}, "inert_field:prompts.revision_instruction"),
    ("dynamic", True, {"prompts": {"last_issue_prefix": "X"}}, "inert_field:prompts.last_issue_prefix"),
    ("dynamic", True, {"controller": {"profile_after_correct": False}}, "inert_field:controller.profile_after_correct"),
    ("dynamic", True, {"controller": {"revision_history_window": 4}}, "inert_field:controller.revision_history_window"),
    ("dynamic", True, {"controller": {"profile_min_remaining_model_calls": 100}},
     "inert_field:controller.profile_min_remaining_model_calls"),
    # One inert edit among active ones still rejects the whole proposal.
    ("dynamic", True, {"prompts": {"dynamic_guidance": "g", "task_instruction": "X"}},
     "inert_field:prompts.task_instruction"),
    ("fixed", True, {"prompts": {"dynamic_guidance": "X"}}, "inert_field:prompts.dynamic_guidance"),
    ("fixed", True, {"controller": {"recent_history_window": 1}}, "inert_field:controller.recent_history_window"),
    ("fixed", False, {"controller": {"profile_after_correct": False}}, "inert_field:controller.profile_after_correct"),
    ("resampling", True, {"prompts": {"revision_instruction": "X"}}, "inert_field:prompts.revision_instruction"),
    ("resampling", True, {"controller": {"revision_history_window": 2}},
     "inert_field:controller.revision_history_window"),
])
def test_edits_to_fields_the_method_never_reads_are_rejected(method, profiling, update, reason):
    response = json.dumps({"motivation": "m", **update})
    config, error = optimizer.parse_proposal(response, pc.default_config(method), name="p", profiling=profiling)
    assert config is None and error == reason


@pytest.mark.parametrize("method, profiling, update", [
    ("fixed", True, {"prompts": {"task_instruction": "X"}, "controller": {"profile_after_correct": False}}),
    ("fixed", False, {"controller": {"revision_history_window": 2}}),
    ("resampling", True, {"controller": {"profile_min_remaining_model_calls": 3}}),
])
def test_edits_to_active_fields_are_accepted_for_each_method(method, profiling, update):
    response = json.dumps({"motivation": "m", **update})
    config, error = optimizer.parse_proposal(response, pc.default_config(method), name="p", profiling=profiling)
    assert error is None and not pc.is_default(config)


@pytest.mark.parametrize("text", [
    "Return raw JSON, no ``` fences.",
    "Wrap nothing in ```python blocks; return source only.",
])
def test_unfenced_proposal_may_mention_code_fences_in_its_text(text):
    response = json.dumps({"motivation": "m ```", "prompts": {"dynamic_guidance": text}})
    config, error = optimizer.parse_proposal(response, pc.default_config(), name="p")
    assert error is None and config["prompts"]["dynamic_guidance"] == text
    # A single fenced block whose JSON mentions a fence marker also parses.
    config, error = optimizer.parse_proposal("```json\n" + response + "\n```", pc.default_config(), name="p")
    assert error is None and config["prompts"]["dynamic_guidance"] == text
    # Plain fenced JSON keeps working.
    fenced = "```json\n" + json.dumps({"motivation": "m", "prompts": {"dynamic_guidance": "g"}}) + "\n```"
    assert optimizer.parse_proposal(fenced, pc.default_config(), name="p")[1] is None


def test_inert_only_proposals_are_never_evaluated_or_promoted(tmp_path, monkeypatch):
    """A dynamic proposal touching only unread fields cannot become a candidate."""
    monkeypatch.setattr(core, "check_candidate", checker)
    inert = json.dumps({"motivation": "m", "prompts": {"task_instruction": "PROMOTE-ME"},
                        "controller": {"profile_after_correct": False}})
    result = run(tmp_path, ListOuter([inert] * 4))
    assert [item["rejection_reason"] for item in result["proposals"]] == [
        "inert_field:prompts.task_instruction"] * 4
    assert [item["origin"]["kind"] for item in result["candidates"]] == ["anchor", "anchor"]
    assert not result["promoted"]
    surface = json.loads(next((tmp_path / "opt/outer").glob("*.prompt.txt")).read_text())["editable_surface"]
    assert set(surface["prompts"]) == {"system", "dynamic_guidance"}
    assert set(surface["controller"]) == {"recent_history_window"}


def test_manual_anchor_differing_only_in_inert_fields_is_rejected(tmp_path):
    def edit(manifest, plan):
        inert = pc.default_config("dynamic", name="inert-manual")
        inert["prompts"]["task_instruction"] = "Unused by dynamic.\n"
        (tmp_path / "inert.json").write_text(json.dumps(inert))
        manifest["anchors"]["manual"] = {"path": "inert.json", "policy_sha256": pc.policy_sha256(inert)}
    path, plan_path, pack, plan, manifest = setup(tmp_path, edit=edit)
    bundle, error = optimizer.load_manifest(path, plan_path, pack)
    assert bundle is None and "manual anchor must differ" in error


def _outcome(objective, correct, *, evaluator_errors=0, model_errors=0):
    from fractions import Fraction
    return {"objective": optimizer._fraction(Fraction(objective)), "correct_rate": optimizer._fraction(Fraction(correct)),
            "errors": {"evaluator_error": evaluator_errors, "model_error": model_errors}, "runs": 1}


def test_model_errors_make_promotion_inconclusive():
    # Incumbent lost a run to provider/transport failure: not evidence for the challenger.
    incumbent = _candidate("inc", _outcome("1/2", "1/2", model_errors=1))
    selected, rows = optimizer.decide_promotion(incumbent, [_candidate("ch", _outcome("1", "1"))])
    assert selected == "inc" and rows[0]["decision"] == "inconclusive_model_error"
    incumbent = _candidate("inc", _outcome("1/2", "1/2"))
    selected, rows = optimizer.decide_promotion(incumbent, [_candidate("ch", _outcome("1", "1", model_errors=1))])
    assert selected == "inc" and rows[0]["decision"] == "inconclusive_model_error"
    # A clean later finalist can still be promoted.
    selected, rows = optimizer.decide_promotion(incumbent, [_candidate("err", _outcome("1", "1", model_errors=1)),
                                                            _candidate("ok", _outcome("1", "1"))])
    assert selected == "ok" and [row["decision"] for row in rows] == ["inconclusive_model_error", "promoted"]


def test_screening_rank_puts_infrastructure_errors_after_clean_candidates():
    opt = optimizer._Optimizer.__new__(optimizer._Optimizer)
    def screened(name, order, **errors):
        outcome = _outcome("1", "1", **errors) if errors else _outcome("1/2", "1/2")
        return {"policy_sha256": name, "order": order, "screening": outcome}
    opt.candidates = [screened("model_err", 0, model_errors=1), screened("eval_err", 1, evaluator_errors=1),
                      screened("clean", 2), {"policy_sha256": "skipped", "order": 3, "screening": None}]
    assert [item["policy_sha256"] for item in opt.screening_rank()] == ["clean", "model_err", "eval_err"]


def _candidate(name, outcome):
    return {"policy_sha256": name, "selection_validation": outcome}


def test_promotion_rule():
    incumbent = _candidate("inc", _outcome("1/2", "1/2"))
    assert optimizer.decide_promotion(incumbent, [_candidate("tie", _outcome("1/2", "1/2"))])[0] == "inc"
    selected, rows = optimizer.decide_promotion(incumbent, [_candidate("worse", _outcome("1/4", "1/2")),
                                                            _candidate("better", _outcome("3/4", "3/4"))])
    assert selected == "better" and [row["decision"] for row in rows] == ["rejected_no_improvement", "promoted"]
    # Faster objective improves but public correctness regresses: rejected.
    selected, rows = optimizer.decide_promotion(incumbent, [_candidate("fast", _outcome("3/4", "1/4"))])
    assert selected == "inc" and rows[0]["decision"] == "rejected_correctness_constraint"
    selected, rows = optimizer.decide_promotion(incumbent, [_candidate("err", _outcome("1", "1", evaluator_errors=1))])
    assert selected == "inc" and rows[0]["decision"] == "inconclusive_evaluator_error"
    selected, rows = optimizer.decide_promotion(incumbent, [_candidate("first", _outcome("1", "1")),
                                                            _candidate("second", _outcome("1", "1"))])
    assert selected == "first" and rows[1]["decision"] == "eligible_not_best"
    selected, rows = optimizer.decide_promotion(incumbent, [_candidate("skipped", None)])
    assert selected == "inc" and rows[0]["decision"] == "not_evaluated"


def test_objective_aggregates_repeats_within_tasks_and_counts_failures():
    def row(run_id, task, status):
        usage = {"model_calls": 1, "model_calls_failed": 0, "evaluation_batches": 1, "individual_case_checks": 4,
                 "known_input_tokens": 1, "known_output_tokens": 1, "known_reasoning_tokens": 0,
                 "input_tokens_unknown_calls": 0, "output_tokens_unknown_calls": 0,
                 "reasoning_tokens_unknown_calls": 0, "wall_seconds": 1.0}
        return {"run_id": run_id, "task": task, "status": status, "usage": usage}
    summary = {"runs": [row("a1", "a", "public_correct"), row("a2", "a", "candidate_failed"),
                        row("b1", "b", "public_correct"), row("c1", "c", "evaluator_error")]}
    outcome, error = optimizer.stage_outcome(summary, ["a1", "a2", "b1"], {"name": optimizer.OBJECTIVES[0]})
    assert error is None and (outcome["objective"]["numerator"], outcome["objective"]["denominator"]) == (3, 4)
    outcome, _ = optimizer.stage_outcome(summary, ["a1", "c1"], {"name": optimizer.OBJECTIVES[0]})
    assert outcome["objective"]["value"] == 0.5 and outcome["errors"]["evaluator_error"] == 1
    summary["runs"].append({"run_id": "d1", "task": "d", "status": "not_run", "usage": None})
    assert optimizer.stage_outcome(summary, ["d1"], {"name": optimizer.OBJECTIVES[0]}) == (
        None, "stage evaluation is incomplete")


def test_end_to_end_promotion_ledger_and_split_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "check_candidate", checker)
    budget_change = json.dumps({"motivation": "more calls", "controller": {"max_model_calls": 20}})
    outer = ListOuter([json.dumps(VALID), budget_change, RuntimeError("boom"), json.dumps(VALID)])
    result = run(tmp_path, outer)
    root = tmp_path / "opt"
    initial = pc.policy_sha256(pc.default_config())
    assert result["incumbent_policy_sha256"] == initial
    assert result["promoted"] and result["selected_policy_sha256"] != initial
    selected = json.loads((root / "selected_policy.json").read_text())
    assert pc.policy_sha256(selected) == result["selected_policy_sha256"]
    assert "PROMOTE-ME" in selected["prompts"]["dynamic_guidance"]
    statuses = [(item["proposal_id"], item["status"], item["rejection_reason"]) for item in result["proposals"]]
    assert statuses == [("r1-p1", "valid", None),
                        ("r1-p2", "invalid", "immutable_surface_violation:controller.max_model_calls"),
                        ("r2-p1", "invalid", "outer_call_failed:RuntimeError"),
                        ("r2-p2", "invalid", "duplicate_policy")]
    # Invalid proposals keep their raw response and outer-call usage.
    assert result["proposals"][1]["raw_response"] == budget_change
    assert result["proposals"][1]["outer_usage"]["input_tokens"] == 100
    ledger = result["costs"]["outer_search"]["outer_model"]
    assert (ledger["calls"], ledger["failed_calls"], ledger["by_purpose"]) == (4, 1, {"proposal": 4})
    assert ledger["known_input_tokens"] == 300 and ledger["input_tokens_unknown_calls"] == 1
    assert ledger["input_tokens"] is None and ledger["reasoning_tokens"] is None
    assert outer.calls == 4
    # Candidates: incumbent, manual, one valid proposal; only the round-1 parent was the incumbent.
    assert [item["origin"]["kind"] for item in result["candidates"]] == ["anchor", "anchor", "proposal"]
    assert result["proposals"][2]["parent_policy_sha256"] == result["selected_policy_sha256"]
    assert len(result["rejected_candidates"]) == 2
    # Only incumbent and the single predeclared finalist reach selection-validation.
    selection_roots = sorted(path.parent.name for path in (root / "candidates").glob("*/selection_validation"))
    assert selection_roots == sorted([initial, result["selected_policy_sha256"]])
    assert result["comparisons"][0]["decision"] == "promoted"
    inner = result["costs"]["outer_search"]["inner_development_evaluation"]
    assert inner["screening"]["model_calls"] == 3 * 2 * 2 and inner["selection_validation"]["model_calls"] == 4
    # Outer prompts contain screening (development) traces only.
    plan = json.loads((tmp_path / "plan.json").read_text())
    selection_ids = {job["run_id"] for job in plan["jobs"] if job["split"] == "selection_validation"}
    for prompt in (root / "outer").glob("*.prompt.txt"):
        context = json.loads(prompt.read_text())
        assert {entry["run_id"] for entry in context["development_traces"]}.isdisjoint(selection_ids)
        assert "log_softmax" not in prompt.read_text()
    # The incumbent's inner runs keep default identities; the promoted policy is bound into its runs.
    initial_run = next((root / "candidates" / initial / "screening").glob("*/result.json"))
    assert "policy_config_sha256" not in json.loads(initial_run.read_text())["identity"]["metadata"]
    promoted_run = next((root / "candidates" / result["selected_policy_sha256"] / "screening").glob("*/result.json"))
    assert json.loads(promoted_run.read_text())["identity"]["metadata"]["policy_config_sha256"] == \
        result["selected_policy_sha256"]
    amortization = result["amortization"]
    assert amortization["objective_delta_vs_incumbent"]["value"] == 1.0
    assert amortization["search_model_calls_total"] == 4 + 12 + 4
    # The incumbent solved nothing, so a calls-per-solved-task conversion is undefined, not invented.
    assert amortization["incumbent_model_calls_per_correct_run"] is None
    assert amortization["deployment_tasks_to_repay_search_model_calls"] is None


def test_trace_context_refuses_selection_or_undeclared_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "check_candidate", checker)
    run(tmp_path, ListOuter([json.dumps(VALID)] * 4))
    plan = json.loads((tmp_path / "plan.json").read_text())
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    stage = tmp_path / "opt/candidates" / pc.policy_sha256(pc.default_config())
    allowed = set(manifest["screening_run_ids"])
    context, error = optimizer.development_trace_context(plan, stage / "screening", manifest["screening_run_ids"],
                                                         allowed, max_runs=4, max_characters=4000)
    assert error is None and len(context) == 2
    for run_ids, root in ((manifest["selection_run_ids"], stage / "selection_validation"),
                          (manifest["screening_run_ids"], stage / "screening")):
        context, error = optimizer.development_trace_context(plan, root, run_ids, allowed - set(run_ids),
                                                             max_runs=4, max_characters=4000)
        assert context is None and error.startswith("split isolation")
    context, _ = optimizer.development_trace_context(plan, stage / "screening", manifest["screening_run_ids"],
                                                     allowed, max_runs=1, max_characters=500)
    assert len(context) == 1 and context[0].get("truncated_earlier_events")


def test_outer_budget_caps_calls_and_tie_keeps_incumbent(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "check_candidate", checker)
    neutral = json.dumps({"motivation": "shorter history", "controller": {"recent_history_window": 1}})
    outer = ListOuter([neutral, neutral, neutral, neutral])
    result = run(tmp_path, outer, edit=_set(("budgets", "outer", "max_outer_model_calls"), 2))
    assert outer.calls == 2
    assert [item["status"] for item in result["proposals"]] == ["valid", "invalid", "not_generated", "not_generated"]
    assert result["proposals"][1]["rejection_reason"] == "duplicate_policy"
    assert result["proposals"][3]["rejection_reason"] == "outer_budget_exhausted"
    assert result["costs"]["outer_search"]["outer_model"]["calls"] == 2
    # Every policy ties (all wrong); the incumbent is retained.
    assert not result["promoted"]
    assert result["selected_policy_sha256"] == pc.policy_sha256(pc.default_config())
    assert result["comparisons"][0]["decision"] == "rejected_tie_keeps_incumbent"


def test_screening_budget_stops_extra_candidates_without_overspending(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "check_candidate", checker)
    def edit(manifest, plan):
        manifest["budgets"]["screening"].update(max_model_calls=8, max_evaluation_batches=8,
                                                max_individual_case_checks=32)
    proposals = [json.dumps({"motivation": "m", "controller": {"recent_history_window": n}}) for n in (1, 2, 4, 5)]
    result = run(tmp_path, ListOuter(proposals), edit=edit)
    spent = result["costs"]["outer_search"]["inner_development_evaluation"]["screening"]
    assert spent["model_calls"] <= 8 and spent["evaluation_batches"] <= 8
    skipped = [item for item in result["candidates"] if item["screening"] is None]
    assert len(skipped) == 4 and all("screening_not_evaluated_budget_reservation_exceeded" in item["notes"]
                                     for item in skipped)


def _hashes(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*")) if path.is_file()}


def test_resume_reuses_every_saved_call_and_rejects_changed_configuration(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "check_candidate", checker)
    prepared = setup(tmp_path)
    first = run(tmp_path, ListOuter([json.dumps(VALID), "{bad", RuntimeError("x"), "{bad"]), setup_result=prepared)
    before = _hashes(tmp_path / "opt")
    never = ListOuter([])
    second = run(tmp_path, never, resume=True, setup_result=prepared,
                 inner=lambda job: PromptSensitiveBackend(job, fail_if_called=True))
    assert never.calls == 0 and second == first and _hashes(tmp_path / "opt") == before
    with pytest.raises(ValueError, match="output already exists"):
        run(tmp_path, ListOuter([]), setup_result=prepared)
    path, plan_path, pack, plan, manifest = prepared
    manifest["trace_context"]["max_runs"] = 3
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="configuration changed"):
        run(tmp_path, ListOuter([]), resume=True, setup_result=prepared)


def test_interrupted_outer_call_is_not_silently_repeated(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "check_candidate", checker)
    prepared = setup(tmp_path)

    class Interrupt(ListOuter):
        def complete(self, system, prompt):
            raise KeyboardInterrupt("stop")
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, Interrupt([]), setup_result=prepared)
    assert (tmp_path / "opt/outer/call-0001.started").exists()
    with pytest.raises(optimizer.OptimizerError, match="interrupted outer call"):
        run(tmp_path, ListOuter([json.dumps(VALID)] * 4), resume=True, setup_result=prepared)


def test_scripted_outer_requires_offline_mode(tmp_path):
    path, plan_path, pack, plan, manifest = setup(tmp_path)
    outer = optimizer.ScriptedOuterBackend(EXAMPLES / "offline-outer-proposals.json")
    with pytest.raises(ValueError, match="scripted outer"):
        optimizer.run_optimizer(path, plan_path, pack, tmp_path / "opt", lambda job: pytest.fail("built"), outer,
                                execution_mode="model_experiment")
    assert not (tmp_path / "opt").exists()


def test_offline_cli_smoke_with_real_cpu_checker(tmp_path, capsys):
    """The documented offline smoke: scripted inner and outer models, real public CPU checks."""
    pack = tmp_path / "pack.json"
    pack.write_bytes((core.REPO_ROOT / "benchmark/taskpacks/development.json").read_bytes())
    plan = build_plan(pack, model="scripted-smoke", methods=("dynamic",), repeats=1, max_model_calls=2,
                      max_evaluations=2, validation_families=["normalization"])
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    args = ["--manifest", str(EXAMPLES / "offline-smoke-manifest.json"), "--plan", str(tmp_path / "plan.json"),
            "--pack", str(pack), "--output", str(tmp_path / "opt"), "--provider", "scripted",
            "--fixture", str(FIXTURE), "--outer-provider", "scripted",
            "--outer-fixture", str(EXAMPLES / "offline-outer-proposals.json"), "--device", "cpu"]
    assert optimize_policy.main(args) == 0
    assert json.loads(capsys.readouterr().out)["execution_status"] == "not_run"
    assert not (tmp_path / "opt").exists()
    assert optimize_policy.main(args + ["--execute"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["mode"] == "offline_smoke" and printed["promoted"] is False
    assert (printed["outer_calls"], printed["outer_failed_calls"]) == (4, 1)
    result = json.loads((tmp_path / "opt/optimizer_result.json").read_text())
    assert [item["status"] for item in result["proposals"]] == ["valid", "invalid", "invalid", "invalid"]
    assert result["proposals"][1]["rejection_reason"] == "immutable_surface_violation:controller.max_model_calls"
    assert result["comparisons"][0]["decision"] == "rejected_tie_keeps_incumbent"
    assert result["final_evaluation"] == "not_run" and result["frozen_for_final_evaluation"] is True
    summary = json.loads(next((tmp_path / "opt/candidates").glob("*/screening/summary.json")).read_text())
    assert summary["execution_mode"] == "offline_smoke"
    # Resume is a no-op that preserves every evidence file.
    before = _hashes(tmp_path / "opt")
    assert optimize_policy.main(args + ["--execute", "--resume"]) == 0
    assert _hashes(tmp_path / "opt") == before


def test_cli_rejects_mixed_scripted_and_live_models(tmp_path, capsys):
    pack = core.REPO_ROOT / "benchmark/taskpacks/development.json"
    plan = build_plan(pack, model="scripted-smoke", methods=("dynamic",), repeats=1, max_model_calls=2,
                      max_evaluations=2, validation_families=["normalization"])
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    code = optimize_policy.main(["--manifest", str(EXAMPLES / "offline-smoke-manifest.json"),
                                 "--plan", str(tmp_path / "plan.json"), "--output", str(tmp_path / "opt"),
                                 "--provider", "scripted", "--fixture", str(FIXTURE),
                                 "--outer-provider", "anthropic", "--outer-model", "x", "--device", "cpu"])
    assert code == 2 and "used together" in capsys.readouterr().err


# --------------------------------------------------------------------------- eligibility objective, frozen fields


def test_eligibility_objective_counts_only_confirmed_eligible_submissions():
    usage = {"model_calls": 1, "model_calls_failed": 0, "evaluation_batches": 1, "individual_case_checks": 4,
             "known_input_tokens": 1, "known_output_tokens": 1, "known_reasoning_tokens": 0,
             "input_tokens_unknown_calls": 0, "output_tokens_unknown_calls": 0,
             "reasoning_tokens_unknown_calls": 0, "wall_seconds": 1.0, "profiling": {"profile_calls": 1}}

    def profile(eligibility, *, qualified=False, correct=True):
        return {"status": "profiled" if qualified else "other", "qualified": qualified,
                "candidate_correctness": correct, "timing_status": "measured" if qualified else "unstable",
                "triton_eligibility": eligibility}

    def row(task, status, public_profile):
        return {"run_id": task, "task": task, "status": status, "usage": usage, "public_profile": public_profile}

    rows = [row("timed", "public_correct", profile(optimizer.ELIGIBLE, qualified=True)),
            # Timing instability does not matter for this objective.
            row("unstable", "public_correct", profile(optimizer.ELIGIBLE)),
            row("ineligible", "public_correct", profile("ineligible", correct=None)),
            row("unprofiled", "public_correct", None),
            row("inconclusive", "public_correct", profile("inconclusive", correct=None)),
            row("not_checked", "public_correct", profile("not_checked", correct=None)),
            # Eligibility evidence for a submission that is not public-correct never counts.
            row("wrong", "candidate_failed", profile(optimizer.ELIGIBLE))]
    objective = {"name": "public_correct_and_eligible_task_rate"}
    outcome, error = optimizer.stage_outcome({"runs": rows}, [item["run_id"] for item in rows], objective)
    assert error is None
    assert (outcome["objective"]["numerator"], outcome["objective"]["denominator"]) == (2, 7)
    assert (outcome["correct_rate"]["numerator"], outcome["correct_rate"]["denominator"]) == (6, 7)
    assert outcome["usage"]["profile_calls"] == 7
    for name in ("ineligible", "unprofiled", "inconclusive", "not_checked", "wrong"):
        assert optimizer.stage_outcome({"runs": rows}, [name], objective)[0]["objective"]["value"] == 0
    # Repeats are averaged within a task before tasks are averaged.
    repeats = [dict(rows[0], run_id="a1", task="a"), dict(rows[2], run_id="a2", task="a"),
               dict(rows[3], run_id="a3", task="a"), dict(rows[1], run_id="b1", task="b")]
    outcome, _ = optimizer.stage_outcome({"runs": repeats}, ["a1", "a2", "a3", "b1"], objective)
    assert (outcome["objective"]["numerator"], outcome["objective"]["denominator"]) == (2, 3)


def _freeze_controller(tmp_path):
    def edit(manifest, plan):
        manual = json.loads((EXAMPLES / "manual.json").read_text())
        manual["controller"] = pc.default_config("dynamic")["controller"]
        (tmp_path / "manual-frozen.json").write_text(json.dumps(manual))
        manifest["anchors"]["manual"] = {"path": "manual-frozen.json", "policy_sha256": pc.policy_sha256(manual)}
        manifest["editable_fields"] = {"prompts": ["system", "dynamic_guidance"], "controller": []}
    return edit


def test_manifest_without_editable_fields_keeps_the_whole_active_surface(tmp_path):
    path, plan_path, pack, plan, manifest = setup(tmp_path)
    bundle, error = optimizer.load_manifest(path, plan_path, pack)
    assert error is None and "editable_fields" not in bundle["manifest"]
    assert bundle["editable"] == {"prompts": ["system", "dynamic_guidance"], "controller": ["recent_history_window"]}


def test_frozen_fields_are_rejected_in_proposals():
    editable = {"prompts": ["dynamic_guidance"], "controller": []}
    parent = pc.default_config()
    for update, reason in (({"controller": {"recent_history_window": 2}}, "frozen_field:controller.recent_history_window"),
                           ({"prompts": {"system": "A different system text."}}, "frozen_field:prompts.system"),
                           # A field the method never reads is still reported as inert, not frozen.
                           ({"prompts": {"task_instruction": "X"}}, "inert_field:prompts.task_instruction")):
        config, error = optimizer.parse_proposal(json.dumps({"motivation": "m", **update}), parent, name="p",
                                                 editable=editable)
        assert config is None and error == reason
    config, error = optimizer.parse_proposal(
        json.dumps({"motivation": "m", "prompts": {"dynamic_guidance": "Check edges first."}}), parent, name="p",
        editable=editable)
    assert error is None and config["controller"] == parent["controller"]


def test_frozen_controller_run_hides_and_rejects_the_history_window(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "check_candidate", checker)
    prompts_only = json.dumps({"motivation": VALID["motivation"], "prompts": VALID["prompts"]})
    result = run(tmp_path, ListOuter([json.dumps(VALID), prompts_only, json.dumps(VALID), prompts_only]),
                 edit=_freeze_controller(tmp_path))
    assert [(item["status"], item["rejection_reason"]) for item in result["proposals"]] == [
        ("invalid", "frozen_field:controller.recent_history_window"), ("valid", None),
        ("invalid", "frozen_field:controller.recent_history_window"), ("invalid", "duplicate_policy")]
    assert result["promoted"]
    selected = json.loads((tmp_path / "opt/selected_policy.json").read_text())
    assert selected["controller"] == pc.default_config("dynamic")["controller"]
    for prompt in (tmp_path / "opt/outer").glob("*.prompt.txt"):
        surface = json.loads(prompt.read_text())["editable_surface"]
        assert set(surface["prompts"]) == {"system", "dynamic_guidance"} and "controller" not in surface


def test_outer_request_names_only_the_editable_fields(tmp_path, monkeypatch):
    """With every controller setting frozen, nothing shown to the outer model offers a controller edit."""
    monkeypatch.setattr(core, "check_candidate", checker)
    prompts_only = json.dumps({"motivation": VALID["motivation"], "prompts": VALID["prompts"]})
    outer = ListOuter([prompts_only] * 4)
    run(tmp_path, outer, edit=_freeze_controller(tmp_path))
    names = {name for section in pc.editable_surface()["controller"] for name in [section]} | {"controller"}
    for system in outer.systems:
        assert "prompts.system, prompts.dynamic_guidance." in system
        assert '{"motivation":"what trace evidence motivates the change","prompts":{"system":"new text",' \
               '"dynamic_guidance":"new text"}}' in system
        assert not any(f'"{name}"' in system for name in names)
    for path in (tmp_path / "opt/outer").glob("*.prompt.txt"):
        request = json.loads(path.read_text())
        assert request["parent_policy_editable_fields"].keys() == {"method", "prompts"}
        assert request["parent_policy_editable_fields"]["prompts"].keys() == {"system", "dynamic_guidance"}
        assert "parent_policy" not in request and request["proposal_attempts_in_this_round"] == 2
        # No controller setting is named anywhere in the request, apart from the development traces.
        shown = json.dumps({key: value for key, value in request.items() if key != "development_traces"})
        assert not any(f'"{name}"' in shown for name in names)


def test_outer_request_lists_an_editable_controller_setting_when_one_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "check_candidate", checker)
    outer = ListOuter([json.dumps(VALID)] * 4)
    run(tmp_path, outer)
    assert ',"controller":{"recent_history_window":value}}' in outer.systems[0]
    assert "controller.recent_history_window." in outer.systems[0]
    request = json.loads(next((tmp_path / "opt/outer").glob("*.prompt.txt")).read_text())
    # The parent is the manual anchor, which sets a window of 2.
    assert request["parent_policy_editable_fields"]["controller"] == {"recent_history_window": 2}
    assert set(request["editable_surface"]["controller"]) == {"recent_history_window"}


def test_a_rejected_attempt_is_explained_to_the_next_attempt_and_still_counts(tmp_path, monkeypatch):
    """Three attempts in one round: the invalid first one spends an attempt and its reason reaches the second."""
    monkeypatch.setattr(core, "check_candidate", checker)
    prompts_only = json.dumps({"motivation": VALID["motivation"], "prompts": VALID["prompts"]})
    freeze = _freeze_controller(tmp_path)

    def three_attempts(manifest, plan):
        freeze(manifest, plan)
        # The example budgets already cover two anchors and three proposals.
        manifest["search"] = {"rounds": 1, "proposals_per_round": 3, "finalists": 1}
        manifest["budgets"]["outer"]["max_outer_model_calls"] = 3

    outer = ListOuter([json.dumps(VALID), prompts_only, prompts_only, "never requested"])
    result = run(tmp_path, outer, edit=three_attempts)
    assert outer.calls == 3 and result["costs"]["outer_search"]["outer_model"]["calls"] == 3
    assert [(item["proposal_id"], item["status"], item["rejection_reason"]) for item in result["proposals"]] == [
        ("r1-p1", "invalid", "frozen_field:controller.recent_history_window"),
        ("r1-p2", "valid", None), ("r1-p3", "invalid", "duplicate_policy")]
    requests = [json.loads((tmp_path / f"opt/outer/call-000{index}.prompt.txt").read_text()) for index in (1, 2, 3)]
    assert requests[0]["earlier_proposals_this_round"] == [] and requests[0]["proposal_attempts_in_this_round"] == 3
    first = requests[1]["earlier_proposals_this_round"][0]
    assert first["rejection_reason"] == "frozen_field:controller.recent_history_window"
    assert first["validation_feedback"] == (
        "Rejected before any evaluation: 'controller.recent_history_window' is frozen in this run and cannot be "
        "edited. The only editable fields are: prompts.system, prompts.dynamic_guidance.")
    assert [item["validation_feedback"] is None for item in requests[2]["earlier_proposals_this_round"]] == [
        False, True]
    # Only the one valid attempt was screened: two anchors and one proposal.
    assert [item["origin"]["kind"] for item in result["candidates"]] == ["anchor", "anchor", "proposal"]


@pytest.mark.parametrize("reason, text", [
    ("inert_field:controller.profile_after_correct", "'controller.profile_after_correct' is not read by this method"),
    ("unknown_field:tools", "'tools' is not a field of the response"),
    ("immutable_surface_violation:controller.max_model_calls", "is a fixed budget, limit, or evaluator setting"),
    ("invalid_config:prompts.system too long", "the edited configuration is invalid (prompts.system too long)"),
    ("duplicate_policy", "behaves identically to a policy that was already evaluated"),
    ("no_changes", "changed no field"), ("invalid_json", "not one valid JSON object"),
    ("outer_call_failed:RuntimeError", "the model call failed"),
    ("expected exactly one fenced JSON block", "did not pass validation (expected exactly one fenced JSON block)"),
])
def test_every_rejection_reason_has_plain_feedback_that_lists_the_editable_fields(reason, text):
    surface = {"prompts": {"system": {}, "dynamic_guidance": {}}, "controller": {}}
    feedback = optimizer.rejection_feedback(reason, surface)
    assert feedback.startswith("Rejected before any evaluation: ") and text in feedback
    assert feedback.endswith("The only editable fields are: prompts.system, prompts.dynamic_guidance.")
