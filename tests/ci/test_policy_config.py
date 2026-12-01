"""Versioned policy configurations: validation, hashing, and default equivalence."""
import copy
import json

import pytest

from benchmark.experiments import policies, policy_config as pc, runner
from benchmark.taskpacks import core
from scripts.plan_harness_experiments import build_plan


EXAMPLES = core.REPO_ROOT / "examples/policies"
FIXTURE = core.REPO_ROOT / "examples/experiments/offline-candidates.json"
INITIAL_SHA256 = "6e42776bd2ca1dcb885c220278d15b9b2372c086e76cca1f25bc0769705a95df"
# Original literal text, copied from the pre-configuration policies.py.
ORIGINAL_TASK_PREFIX = ("Implement the following public task. Return complete Python "
                        "source with the required entry point.\n")
ORIGINAL_REVISION = "\nRevise the previous candidate using its public feedback:\n"


def test_default_text_is_the_original_policy_text():
    assert pc.DEFAULT_PROMPTS["system"] == policies.SYSTEM
    assert policies.DYNAMIC_SYSTEM == policies.SYSTEM + policies.ACTION_PROTOCOL
    assert pc.DEFAULT_PROMPTS["task_instruction"] == ORIGINAL_TASK_PREFIX
    assert pc.DEFAULT_PROMPTS["revision_instruction"] == ORIGINAL_REVISION
    assert pc.DEFAULT_PROMPTS["last_issue_prefix"] == "\nLast response issue: "
    assert pc.DEFAULT_PROMPTS["dynamic_guidance"] == ""
    assert pc.DEFAULT_CONTROLLER == {"recent_history_window": 3, "revision_history_window": 1,
                                     "profile_after_correct": True, "profile_min_remaining_model_calls": 0}


def test_initial_file_is_the_frozen_default_and_manual_differs():
    initial, error = pc.load_policy_config(EXAMPLES / "initial.json")
    assert error is None and pc.is_default(initial)
    assert pc.policy_sha256(initial) == INITIAL_SHA256 == pc.policy_sha256(pc.default_config("dynamic"))
    manual, error = pc.load_policy_config(EXAMPLES / "manual.json")
    assert error is None and not pc.is_default(manual) and manual["method"] == "dynamic"


def test_hash_ignores_labels_and_key_order_but_not_behavior():
    config = pc.default_config("fixed")
    renamed = dict(reversed(list(copy.deepcopy(config).items())))
    renamed.update(name="other-name", description="relabelled")
    assert pc.policy_sha256(renamed) == pc.policy_sha256(config)
    for section, key, value in (("prompts", "system", "x"), ("controller", "recent_history_window", 2)):
        changed = copy.deepcopy(config)
        changed[section][key] = value
        assert pc.policy_sha256(changed) != pc.policy_sha256(config)
    assert pc.policy_sha256(pc.default_config("dynamic")) != pc.policy_sha256(config)


def _mutate(config, change):
    if change == "unknown_top":
        config["limits"] = {"max_model_calls": 99}
    elif change == "missing_controller":
        del config["controller"]["profile_after_correct"]
    elif change == "extra_controller":
        config["controller"]["max_model_calls"] = 20
    elif change == "window_high":
        config["controller"]["recent_history_window"] = 9
    elif change == "window_negative":
        config["controller"]["recent_history_window"] = -1
    elif change == "bool_as_int":
        config["controller"]["recent_history_window"] = True
    elif change == "float_as_int":
        config["controller"]["revision_history_window"] = 1.0
    elif change == "revision_zero":
        config["controller"]["revision_history_window"] = 0
    elif change == "int_as_bool":
        config["controller"]["profile_after_correct"] = 1
    elif change == "empty_system":
        config["prompts"]["system"] = ""
    elif change == "long_system":
        config["prompts"]["system"] = "x" * 8001
    elif change == "control_char":
        config["prompts"]["task_instruction"] = "bad\x00text"
    elif change == "total_length":
        config["prompts"]["system"] = "x" * 8000
        config["prompts"]["dynamic_guidance"] = "y" * 4000
        config["prompts"]["task_instruction"] = "z" * 2000
        config["prompts"]["revision_instruction"] = "w" * 2000
    elif change == "method":
        config["method"] = "leader"
    elif change == "kind":
        config["kind"] = "something_else"
    elif change == "schema":
        config["schema_version"] = 2
    elif change == "name":
        config["name"] = "../escape"
    elif change == "prompt_type":
        config["prompts"]["system"] = ["list"]
    return config


@pytest.mark.parametrize("change", ["unknown_top", "missing_controller", "extra_controller", "window_high",
                                    "window_negative", "bool_as_int", "float_as_int", "revision_zero",
                                    "int_as_bool", "empty_system", "long_system", "control_char",
                                    "total_length", "method", "kind", "schema", "name", "prompt_type"])
def test_invalid_configs_are_rejected_with_a_reason(change):
    config, error = pc.validate_policy_config(_mutate(pc.default_config("dynamic"), change))
    assert config is None and isinstance(error, str) and error


def test_boundary_values_are_accepted():
    config = pc.default_config("dynamic")
    config["controller"].update(recent_history_window=0, revision_history_window=4,
                                profile_min_remaining_model_calls=100)
    config["prompts"]["dynamic_guidance"] = "x" * 4000
    assert pc.validate_policy_config(config)[1] is None


def test_strict_json_loading(tmp_path):
    path = tmp_path / "dup.json"
    path.write_text('{"schema_version": 1, "schema_version": 1}')
    assert pc.load_policy_config(path)[0] is None
    path.write_text('{"x": NaN}')
    assert pc.load_policy_config(path)[0] is None
    assert pc.load_policy_config(tmp_path / "missing.json") == (None, "cannot read policy config: FileNotFoundError")


def test_run_policy_rejects_invalid_or_mismatched_config_before_any_call():
    class NoSession:
        def __getattr__(self, name):
            pytest.fail("session used before config validation")
    with pytest.raises(ValueError, match="invalid policy config"):
        policies.run_policy("dynamic", NoSession(), _mutate(pc.default_config("dynamic"), "window_high"))
    with pytest.raises(ValueError, match="method differs"):
        policies.run_policy("dynamic", NoSession(), pc.default_config("fixed"))


def _plan(tmp_path, methods, operators=("add",), calls=2):
    pack = tmp_path / "pack.json"
    pack.write_bytes((core.REPO_ROOT / "benchmark/taskpacks/development.json").read_bytes())
    plan = build_plan(pack, model="scripted-smoke", methods=methods, operators=operators,
                      repeats=1, max_model_calls=calls, max_evaluations=calls)
    path = tmp_path / f"plan-{'-'.join(methods)}.json"
    path.write_text(json.dumps(plan))
    return path, pack, plan


def _traces(root, plan):
    """Trace events without timing fields, for byte-level prompt/control-flow comparison."""
    result = {}
    for job in plan["jobs"]:
        rows = [json.loads(line) for line in (root / job["run_id"] / "trace.jsonl").read_text().splitlines()]
        for row in rows:
            row.pop("elapsed_seconds")
            if "usage" in row:
                row["usage"].pop("wall_seconds", None)
        result[job["run_id"]] = rows
    return result


@pytest.mark.parametrize("method", ["dynamic", "fixed", "resampling"])
def test_default_config_reproduces_original_prompts_traces_and_identity(tmp_path, method):
    path, pack, plan = _plan(tmp_path, (method,))
    factory = lambda job: runner.ScriptedBackend(FIXTURE, job)  # noqa: E731
    plain = runner.execute_plan(path, pack, tmp_path / "plain", factory, execution_mode="offline_smoke")
    configured = runner.execute_plan(path, pack, tmp_path / "configured", factory, execution_mode="offline_smoke",
                                     policy_config=pc.default_config(method, name="explicit-default"))
    assert (tmp_path / "plain/experiment.json").read_bytes() == (tmp_path / "configured/experiment.json").read_bytes()
    assert _traces(tmp_path / "plain", plan) == _traces(tmp_path / "configured", plan)
    for job in plan["jobs"]:
        left = json.loads((tmp_path / "plain" / job["run_id"] / "result.json").read_text())
        right = json.loads((tmp_path / "configured" / job["run_id"] / "result.json").read_text())
        assert left["identity"] == right["identity"] and left["identity_sha256"] == right["identity_sha256"]
        assert "policy_config_sha256" not in left["identity"]["metadata"]
    assert plain["counts"] == configured["counts"]
    assert plain["comparison_signature"] == configured["comparison_signature"]
    # The recorded first request is the original literal prompt text.
    trace = _traces(tmp_path / "plain", plan)[plan["jobs"][0]["run_id"]]
    first = next(row for row in trace if row["event"] == "model_started")
    contract = next(row for row in trace if row["event"] == "session_started")
    if method == "dynamic":
        assert first["system"] == policies.SYSTEM + policies.ACTION_PROTOCOL
    else:
        assert first["system"] == policies.SYSTEM
        assert first["prompt"].startswith(ORIGINAL_TASK_PREFIX)
    if method == "fixed":
        second = [row for row in trace if row["event"] == "model_started"][1]
        assert ORIGINAL_REVISION in second["prompt"]
    assert contract["identity"]["run_id"] == plan["jobs"][0]["run_id"]


def test_non_default_config_changes_prompts_and_is_bound_into_identity(tmp_path):
    path, pack, plan = _plan(tmp_path, ("dynamic",))
    manual, _ = pc.load_policy_config(EXAMPLES / "manual.json")
    factory = lambda job: runner.ScriptedBackend(FIXTURE, job)  # noqa: E731
    runner.execute_plan(path, pack, tmp_path / "plain", factory, execution_mode="offline_smoke")
    summary = runner.execute_plan(path, pack, tmp_path / "manual", factory, execution_mode="offline_smoke",
                                  policy_config=manual)
    group = json.loads((tmp_path / "manual/experiment.json").read_text())
    assert group["policy_config_sha256"] == pc.policy_sha256(manual)
    assert summary["comparison_signature"]["policy_config_sha256"] == pc.policy_sha256(manual)
    run = plan["jobs"][0]["run_id"]
    result = json.loads((tmp_path / "manual" / run / "result.json").read_text())
    assert result["identity"]["metadata"]["policy_config"] == manual
    rows = [json.loads(line) for line in (tmp_path / "manual" / run / "trace.jsonl").read_text().splitlines()]
    systems = [row["system"] for row in rows if row["event"] == "model_started"]
    assert systems and all(system.endswith("\n" + manual["prompts"]["dynamic_guidance"]) for system in systems)
    second_prompt = json.loads([row["prompt"] for row in rows if row["event"] == "model_started"][1])
    assert len(second_prompt["recent_history"]) == 1
    # A default-config output cannot be resumed with a different policy.
    with pytest.raises(ValueError, match="configuration changed"):
        runner.execute_plan(path, pack, tmp_path / "plain", factory, execution_mode="offline_smoke",
                            resume=True, policy_config=manual)


def test_config_method_must_match_every_planned_method(tmp_path):
    path, pack, plan = _plan(tmp_path, ("dynamic", "fixed"))
    with pytest.raises(ValueError, match="cannot run plan methods"):
        runner.execute_plan(path, pack, tmp_path / "runs", lambda job: pytest.fail("backend constructed"),
                            policy_config=pc.load_policy_config(EXAMPLES / "manual.json")[0])
    assert not (tmp_path / "runs").exists()


def test_history_windows_are_applied():
    class Reply:
        def __init__(self, text):
            self.text = text

    class FakeSession:
        profiling_enabled = False

        def __init__(self, calls):
            self.calls, self.prompts = calls, []
            self.checks = 0

        def task(self):
            return {"id": "t", "cases": [{"id": "c1"}]}

        def snapshot(self):
            return {"remaining": {"model_calls": self.calls - len(self.prompts), "evaluation_batches": 9,
                                  "individual_case_checks": 9}, "terminal_status": None}

        def model(self, system, prompt, purpose):
            self.prompts.append(prompt)
            return Reply(f"def f():\n    return {len(self.prompts)}\n")

        def record_action(self, action, details=None):
            pass

        def check(self, code):
            self.checks += 1
            return {"candidate_sha256": core.code_sha256(code), "status": "wrong", "all_correct": False,
                    "cases": [{"case_id": "c1", "status": "wrong"}]}

    config = pc.default_config("fixed")
    config["controller"]["revision_history_window"] = 2
    session = FakeSession(3)
    policies.run_policy("fixed", session, config)
    revised = session.prompts[2].split(ORIGINAL_REVISION)[1]
    assert len(json.loads(revised)) == 2
    session = FakeSession(3)
    policies.run_policy("fixed", session)
    assert isinstance(json.loads(session.prompts[2].split(ORIGINAL_REVISION)[1]), dict)


def test_report_rejects_tampered_or_default_policy_identity(tmp_path):
    from benchmark.experiments.report import ReportError, comparison_signatures
    path, pack, plan = _plan(tmp_path, ("dynamic",))
    manual, _ = pc.load_policy_config(EXAMPLES / "manual.json")
    runner.execute_plan(path, pack, tmp_path / "manual", lambda job: runner.ScriptedBackend(FIXTURE, job),
                        execution_mode="offline_smoke", policy_config=manual)
    identity = json.loads((tmp_path / "manual" / plan["jobs"][0]["run_id"] / "result.json").read_text())["identity"]
    assert comparison_signatures(identity)[0]["policy_config_sha256"] == pc.policy_sha256(manual)
    tampered = copy.deepcopy(identity)
    tampered["metadata"]["policy_config"]["controller"]["recent_history_window"] = 1
    with pytest.raises(ReportError, match="policy configuration"):
        comparison_signatures(tampered)
    default = copy.deepcopy(identity)
    default["metadata"]["policy_config"] = pc.default_config()
    default["metadata"]["policy_config_sha256"] = pc.policy_sha256(pc.default_config())
    with pytest.raises(ReportError, match="policy configuration"):
        comparison_signatures(default)


INERT_VALUES = {"system": "CHANGED SYSTEM", "dynamic_guidance": "CHANGED GUIDANCE",
                "task_instruction": "CHANGED TASK\n", "revision_instruction": "\nCHANGED REVISION\n",
                "last_issue_prefix": "\nCHANGED ISSUE: ", "recent_history_window": 1,
                "revision_history_window": 3, "profile_after_correct": False,
                "profile_min_remaining_model_calls": 100}


def _with_inert_edits(method, profiling):
    """Default config with every field the method does not read changed."""
    fields, error = pc.active_fields(method, profiling=profiling)
    assert error is None
    config = pc.default_config(method, name="inert-edits")
    for section in ("prompts", "controller"):
        for key in config[section]:
            if key not in fields[section]:
                config[section][key] = INERT_VALUES[key]
    return config


@pytest.mark.parametrize("method", ["dynamic", "fixed", "resampling"])
def test_inactive_fields_do_not_change_any_model_request(tmp_path, method):
    """ACTIVE_FIELDS must agree with what run_policy actually reads."""
    path, pack, plan = _plan(tmp_path, (method,), calls=3)
    factory = lambda job: runner.ScriptedBackend(FIXTURE, job)  # noqa: E731
    runner.execute_plan(path, pack, tmp_path / "plain", factory, execution_mode="offline_smoke")
    inert = _with_inert_edits(method, profiling=False)
    assert pc.policy_sha256(inert) != pc.policy_sha256(pc.default_config(method))
    runner.execute_plan(path, pack, tmp_path / "inert", factory, execution_mode="offline_smoke", policy_config=inert)

    def requests(root):
        return {run: [(row["system"], row["prompt"]) for row in rows if row["event"] == "model_started"]
                for run, rows in _traces(root, plan).items()}
    plain = requests(tmp_path / "plain")
    assert plain == requests(tmp_path / "inert") and any(len(rows) > 1 for rows in plain.values())
    # Behaviorally identical, so the effective hash matches the default's.
    assert pc.effective_sha256(inert, profiling=False) == pc.effective_sha256(pc.default_config(method),
                                                                              profiling=False)


def test_active_fields_and_method_specific_surface():
    assert pc.active_fields("dynamic") == ({"prompts": ["system", "dynamic_guidance"],
                                            "controller": ["recent_history_window"]}, None)
    assert pc.active_fields("fixed", profiling=False)[0]["controller"] == ["revision_history_window"]
    assert pc.active_fields("resampling", profiling=False)[0]["controller"] == []
    assert pc.active_fields("leader")[0] is None
    surface = pc.editable_surface("dynamic")
    assert set(surface["prompts"]) == {"system", "dynamic_guidance"}
    assert set(surface["controller"]) == {"recent_history_window"}
    # Without a method the full schema is unchanged.
    assert set(pc.editable_surface()["prompts"]) == set(pc.PROMPT_FIELDS)
    # The min-remaining gate is read only while profile_after_correct is true.
    off = pc.default_config("fixed")
    off["controller"]["profile_after_correct"] = False
    gated = copy.deepcopy(off)
    gated["controller"]["profile_min_remaining_model_calls"] = 7
    assert pc.effective_sha256(off) == pc.effective_sha256(gated)
    assert pc.effective_sha256(off) != pc.effective_sha256(pc.default_config("fixed"))


def test_leader_never_accepts_a_policy_config():
    class NoSession:
        def __getattr__(self, name):
            pytest.fail("session used before config rejection")
    with pytest.raises(ValueError, match="Leader-SS"):
        policies.run_policy("leader", NoSession(), pc.default_config("dynamic"))


def test_policy_config_rejects_plans_with_leader_jobs_before_any_work(tmp_path):
    manual = pc.load_policy_config(EXAMPLES / "manual.json")[0]
    path, pack, plan = _plan(tmp_path, (manual["method"], "leader"))
    with pytest.raises(ValueError, match="Leader-SS"):
        runner.execute_plan(path, pack, tmp_path / "runs", lambda job: pytest.fail("backend constructed"),
                            policy_config=manual)
    assert not (tmp_path / "runs").exists()
