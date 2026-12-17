"""CPU checks for the frozen optimizer-cycle manifest; no model, evaluator, or GPU call."""
import hashlib
import json
import shutil

import pytest

from benchmark.experiments import optimizer, policy_config as pc
from benchmark.taskpacks import core
from scripts import optimize_policy, optimizer_cycle as cycles

ROOT = core.REPO_ROOT
TUNING = ["add", "log_softmax", "matmul"]
SELECTION = ["dequantize_rowwise", "token_attn_llama2"]
EVIDENCE = ROOT / "benchmark/taskpacks/evidence/development-gpu-oracles-40eb15f.json"


def _oracles(directory):
    oracles = {task: ROOT / f"examples/experiments/oracles/{task}.py" for task in TUNING}
    for task in SELECTION:  # stand-ins: the profile loader only parses an oracle, it never runs it
        path = directory / f"{task}.py"
        path.write_text(f"import torch\n\n\ndef triton_{task}(*args):\n    return None\n")
        oracles[task] = path
    return oracles


def _admitted_inventory(path, tasks=SELECTION, statuses=("gpu_oracle_checked",)):
    inventory = json.loads((ROOT / cycles.INVENTORY).read_text())
    for pack in inventory["packs"]:
        if pack["path"] == cycles.PACK:
            for task in tasks:
                for status in statuses:
                    pack["tasks"][task]["status"][status] = {"value": True, "evidence": "test"}
    path.write_text(json.dumps(inventory))
    return path


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    base = tmp_path_factory.mktemp("cycle")
    (base / "oracles").mkdir()
    cycles.build(base / "cycle", name="cycle-test", tuning=TUNING, selection=SELECTION,
                 oracles=_oracles(base / "oracles"), evidence=EVIDENCE, frozen_on="2026-12-12")
    return base


@pytest.fixture
def cycle(built, tmp_path):
    shutil.copytree(built / "cycle", tmp_path / "cycle")
    shutil.copytree(built / "oracles", tmp_path / "oracles")
    return tmp_path / "cycle" / "cycle.json"


def _edit(path, change):
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_built_cycle_is_matched_frozen_and_ready_once_selection_oracles_are_admitted(cycle, tmp_path):
    report, errors = cycles.check(cycle, inventory_path=_admitted_inventory(tmp_path / "inventory.json"))
    assert errors == [] and report["status"] == "ready" and report["execution_status"] == "not_run"
    # Timing qualification is the only waived status, and it is reported, not hidden.
    assert report["admission"]["dequantize_rowwise"] == {
        "missing": ["timing_qualified"], "waived": ["timing_qualified"], "blocking": []}
    assert report["admission"]["add"]["missing"] == []
    data = json.loads(cycle.read_text())
    assert data["tasks"] == {"tuning": TUNING, "selection": SELECTION,
                             "reserved_final": ["cache_transform", "embedding", "paged_kv_cache_update",
                                                "segmented_sum"]}
    manifests = {method: json.loads((cycle.parent / f"{method}-manifest.json").read_text())
                 for method in ("typed", "dynamic")}
    for method, manifest in manifests.items():
        assert manifest["objective"] == {"name": "public_correct_and_eligible_task_rate"}
        assert manifest["search"] == {"rounds": 1, "proposals_per_round": 2, "finalists": 1}
        assert manifest["editable_fields"] == {"prompts": ["system", "dynamic_guidance"], "controller": []}
        assert len(manifest["screening_run_ids"]) == 9 and len(manifest["selection_run_ids"]) == 6
        # Four candidates on nine tuning runs; incumbent and one finalist on six selection runs.
        assert manifest["budgets"]["screening"]["max_model_calls"] == 4 * 9 * 10
        assert manifest["budgets"]["screening"]["max_profile_calls"] == 4 * 9 * 3
        assert manifest["budgets"]["selection_validation"]["max_model_calls"] == 2 * 6 * 10
        assert manifest["budgets"]["outer"] == {"max_outer_model_calls": 2}
        initial = json.loads((cycle.parent / f"{method}-initial.json").read_text())
        manual = json.loads((cycle.parent / f"{method}-manual.json").read_text())
        assert pc.is_default(initial) and manual["controller"] == initial["controller"]
        assert {key for key in manual["prompts"] if manual["prompts"][key] != initial["prompts"][key]} == {
            "dynamic_guidance"}
    assert manifests["typed"]["budgets"] == manifests["dynamic"]["budgets"]
    for method in ("typed", "dynamic"):
        plan = json.loads((cycle.parent / f"{method}-plan.json").read_text())
        assert {job["task"] for job in plan["jobs"]} == set(TUNING + SELECTION)
        assert {job["split"] for job in plan["jobs"] if job["task"] in SELECTION} == {"selection_validation"}


def test_three_proposal_attempts_reserve_matched_budgets_for_both_methods(tmp_path):
    """Every attempt is one outer call, and screening is reserved as if all three were valid."""
    (tmp_path / "oracles").mkdir()
    cycles.build(tmp_path / "cycle", name="cycle-three", tuning=TUNING, selection=SELECTION,
                 oracles=_oracles(tmp_path / "oracles"), evidence=EVIDENCE, frozen_on="2026-12-17", proposals=3)
    path = tmp_path / "cycle" / "cycle.json"
    report, errors = cycles.check(path, inventory_path=_admitted_inventory(tmp_path / "inventory.json"))
    assert errors == [] and report["status"] == "ready"
    assert json.loads(path.read_text())["search"] == {"rounds": 1, "proposals_per_round": 3, "finalists": 1}
    budgets = {method: json.loads((tmp_path / "cycle" / f"{method}-manifest.json").read_text())["budgets"]
               for method in ("typed", "dynamic")}
    assert budgets["typed"] == budgets["dynamic"]
    assert budgets["typed"]["outer"] == {"max_outer_model_calls": 3}
    # Two anchors and three proposals on nine tuning runs; incumbent and one finalist on six selection runs.
    assert budgets["typed"]["screening"]["max_model_calls"] == 5 * 9 * 10
    assert budgets["typed"]["screening"]["max_profile_calls"] == 5 * 9 * 3
    assert budgets["typed"]["selection_validation"]["max_model_calls"] == 2 * 6 * 10
    assert report["maximum_reservations"]["typed"] == report["maximum_reservations"]["dynamic"]
    assert report["maximum_reservations"]["typed"]["outer_model_calls"] == 3


def test_cycle_is_refused_until_the_selection_oracles_are_gpu_checked(cycle):
    report, errors = cycles.check(cycle)  # the committed admission inventory
    inventory = json.loads((ROOT / cycles.INVENTORY).read_text())
    tasks = next(pack for pack in inventory["packs"] if pack["path"] == cycles.PACK)["tasks"]
    pending = [task for task in SELECTION if not tasks[task]["status"]["gpu_oracle_checked"]["value"]]
    assert errors == [f"task {task} is not admitted for its split: missing ['gpu_oracle_checked']"
                      for task in pending]
    assert report["status"] == ("refused" if pending else "ready")


def test_timing_qualification_blocks_without_the_recorded_waiver(cycle, tmp_path):
    _edit(cycle, lambda data: data["admission"].update(waived_statuses=[]))
    report, errors = cycles.check(cycle, inventory_path=_admitted_inventory(tmp_path / "inventory.json"))
    assert errors == [f"task {task} is not admitted for its split: missing ['timing_qualified']"
                      for task in SELECTION]


def test_only_timing_qualification_can_be_waived_and_never_for_a_speed_objective(cycle, tmp_path):
    inventory = _admitted_inventory(tmp_path / "inventory.json")
    _edit(cycle, lambda data: data["admission"].update(waived_statuses=["gpu_oracle_checked", "timing_qualified"]))
    assert "only ['timing_qualified'] may be waived, not ['gpu_oracle_checked']" in cycles.check(
        cycle, inventory_path=inventory)[1]
    _edit(cycle, lambda data: (data["admission"].update(waived_statuses=["timing_qualified"]),
                               data["objective"].update(name="public_correct_and_faster_task_rate")))
    errors = cycles.check(cycle, inventory_path=inventory)[1]
    assert "timing qualification cannot be waived when speed is the objective" in errors


@pytest.mark.parametrize("name", ["typed-plan.json", "dynamic-manifest.json", "profile.json"])
def test_a_changed_pinned_file_is_refused(cycle, tmp_path, name):
    (cycle.parent / name).write_text((cycle.parent / name).read_text() + "\n")
    errors = cycles.check(cycle, inventory_path=_admitted_inventory(tmp_path / "inventory.json"))[1]
    assert any("changed since the cycle was frozen" in error for error in errors)


def test_a_changed_policy_is_refused_by_the_optimizer_manifest(cycle, tmp_path):
    _edit(cycle.parent / "typed-manual.json", lambda data: data["prompts"].update(dynamic_guidance="Guess."))
    errors = cycles.check(cycle, inventory_path=_admitted_inventory(tmp_path / "inventory.json"))[1]
    assert any("anchor manual policy hash differs" in error for error in errors)


def test_unmatched_budgets_or_editable_fields_are_refused(cycle, tmp_path):
    inventory = _admitted_inventory(tmp_path / "inventory.json")
    path = cycle.parent / "dynamic-manifest.json"
    digest = _edit(path, lambda data: data["budgets"]["outer"].update(max_outer_model_calls=3))
    _edit(cycle, lambda data: data["methods"]["dynamic"]["manifest"].update(sha256=digest))
    assert any("do not have matched budgets" in error for error in cycles.check(cycle, inventory_path=inventory)[1])
    # Letting the optimizer edit dynamic's history window is not this cycle.
    digest = _edit(path, lambda data: (data["budgets"]["outer"].update(max_outer_model_calls=2),
                                       data["editable_fields"].update(controller=["recent_history_window"])))
    _edit(cycle, lambda data: data["methods"]["dynamic"]["manifest"].update(sha256=digest))
    assert "dynamic: editable_fields differs from the cycle" in cycles.check(cycle, inventory_path=inventory)[1]


def test_declared_tasks_must_be_exactly_what_the_plans_run(cycle, tmp_path):
    _edit(cycle, lambda data: data["tasks"].update(tuning=["add", "matmul"]))
    errors = cycles.check(cycle, inventory_path=_admitted_inventory(tmp_path / "inventory.json"))[1]
    assert any("screening_run_ids must run each of ['add', 'matmul'] exactly 3 times" in error for error in errors)


def test_an_unfrozen_cycle_is_refused(cycle, tmp_path):
    _edit(cycle, lambda data: data.update(status="draft"))
    errors = cycles.check(cycle, inventory_path=_admitted_inventory(tmp_path / "inventory.json"))[1]
    assert errors == ["cycle manifest is not frozen (status and frozen_on)"]


@pytest.mark.parametrize("tuning, selection, message", [
    (["add", "segmented_sum"], SELECTION, "tuning tasks must be unique development tasks"),   # reserved final task
    (["add", "dequantize_rowwise"], ["token_attn_llama2"], "tuning tasks must be unique development tasks"),
    (TUNING, ["dequantize_rowwise", "embedding"], "selection tasks must be unique selection_validation tasks"),
    (TUNING, [], "selection tasks must be unique selection_validation tasks"),
])
def test_build_refuses_tasks_outside_their_split(tmp_path, tuning, selection, message):
    oracles = {task: EVIDENCE for task in tuning + selection}
    with pytest.raises(ValueError, match=message):
        cycles.build(tmp_path / "cycle", name="bad", tuning=tuning, selection=selection, oracles=oracles,
                     evidence=EVIDENCE, frozen_on="2026-12-12")
    assert not (tmp_path / "cycle").exists()


def test_build_needs_one_oracle_per_task_and_never_overwrites(built, tmp_path):
    oracles = _oracles(tmp_path)
    oracles.pop("token_attn_llama2")
    with pytest.raises(ValueError, match="thinking must be"):
        cycles.build(tmp_path / "cycle", name="bad", tuning=TUNING, selection=SELECTION, oracles=_oracles(tmp_path),
                     evidence=EVIDENCE, frozen_on="2026-12-12", inner={**cycles.DEFAULT_MODEL, "thinking": "on"})
    with pytest.raises(ValueError, match="timeouts must record"):
        cycles.build(tmp_path / "cycle", name="bad", tuning=TUNING, selection=SELECTION, oracles=_oracles(tmp_path),
                     evidence=EVIDENCE, frozen_on="2026-12-12", timeouts={"model_seconds": 60})
    with pytest.raises(ValueError, match="oracles must name exactly"):
        cycles.build(tmp_path / "cycle", name="bad", tuning=TUNING, selection=SELECTION, oracles=oracles,
                     evidence=EVIDENCE, frozen_on="2026-12-12")
    with pytest.raises(ValueError, match="output already exists"):
        cycles.build(built / "cycle", name="again", tuning=TUNING, selection=SELECTION,
                     oracles=_oracles(tmp_path), evidence=EVIDENCE, frozen_on="2026-12-12")


def test_cli_check_reports_refusal_with_exit_status(cycle, tmp_path, capsys):
    inventory = _admitted_inventory(tmp_path / "inventory.json")
    assert cycles.main(["check", "--cycle", str(cycle), "--inventory", str(inventory)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "ready"
    _edit(cycle, lambda data: data["admission"].update(waived_statuses=[]))
    assert cycles.main(["check", "--cycle", str(cycle), "--inventory", str(inventory)]) == 1
    assert "missing ['timing_qualified']" in capsys.readouterr().err


def test_default_policies_keep_their_frozen_identities(cycle):
    for method in ("dynamic", "typed"):
        initial = json.loads((cycle.parent / f"{method}-initial.json").read_text())
        assert pc.policy_sha256(initial) == pc.policy_sha256(pc.default_config(method))
    assert pc.policy_sha256(pc.default_config("dynamic")) == (
        "6e42776bd2ca1dcb885c220278d15b9b2372c086e76cca1f25bc0769705a95df")
    assert optimizer.OBJECTIVES[2] == "public_correct_and_eligible_task_rate"


def _gpu_evidence(path, oracles, **wrong):
    rows = [{"task_id": task, "gpu_correct": True,
             "oracle_sha256": wrong.get(task, hashlib.sha256(source.read_bytes()).hexdigest())}
            for task, source in oracles.items()]
    path.write_text(json.dumps({"tasks": rows}))
    return path


def test_a_changed_oracle_is_refused(cycle, tmp_path):
    inventory = _admitted_inventory(tmp_path / "inventory.json")
    report, errors = cycles.check(cycle, inventory_path=inventory)
    assert errors == [] and set(report["oracle_sha256"]) == set(TUNING + SELECTION)
    oracle = tmp_path / "oracles" / "token_attn_llama2.py"
    oracle.write_text(oracle.read_text() + "# faster\n")
    assert "oracle token_attn_llama2 changed since the cycle was frozen" in cycles.check(
        cycle, inventory_path=inventory)[1]


def test_profile_configuration_must_load_the_pinned_oracles(cycle, tmp_path):
    other = tmp_path / "oracles" / "other.py"
    other.write_text((tmp_path / "oracles" / "token_attn_llama2.py").read_text())
    digest = _edit(cycle.parent / "profile.json",
                   lambda data: data["oracles"].update(token_attn_llama2="../oracles/other.py"))
    _edit(cycle, lambda data: data["profiling"]["config"].update(sha256=digest))
    errors = cycles.check(cycle, inventory_path=_admitted_inventory(tmp_path / "inventory.json"))[1]
    assert "the profile configuration does not load the pinned oracle sources" in errors


def test_oracles_must_be_the_sources_the_gpu_evidence_reports_correct(tmp_path):
    (tmp_path / "oracles").mkdir()
    oracles = _oracles(tmp_path / "oracles")
    with pytest.raises(ValueError, match="oracle matmul is not the source that the GPU evidence reports correct"):
        cycles.build(tmp_path / "stale", name="stale", tuning=TUNING, selection=SELECTION, oracles=oracles,
                     evidence=EVIDENCE, frozen_on="2026-12-12",
                     oracle_evidence=_gpu_evidence(tmp_path / "stale-evidence.json", oracles, matmul="0" * 64))
    assert not (tmp_path / "stale").exists()
    evidence = _gpu_evidence(tmp_path / "gpu-evidence.json", oracles)
    cycles.build(tmp_path / "cycle", name="pinned", tuning=TUNING, selection=SELECTION, oracles=oracles,
                 evidence=EVIDENCE, frozen_on="2026-12-12", oracle_evidence=evidence)
    path, inventory = tmp_path / "cycle" / "cycle.json", _admitted_inventory(tmp_path / "inventory.json")
    report, errors = cycles.check(path, inventory_path=inventory)
    assert errors == [] and report["oracle_gpu_evidence"] == "pinned"
    # Evidence regenerated for a different oracle, with the pin updated to match, is still refused.
    _gpu_evidence(evidence, oracles, add="1" * 64)
    assert "oracle GPU evidence changed since the cycle was frozen" in cycles.check(path, inventory_path=inventory)[1]
    _edit(path, lambda data: data["oracles"]["gpu_evidence"].update(
        sha256=hashlib.sha256(evidence.read_bytes()).hexdigest()))
    assert "oracle add is not the source that the GPU evidence reports correct" in cycles.check(
        path, inventory_path=inventory)[1]


@pytest.mark.parametrize("change, message", [
    (lambda data: data["inner_model"].pop("thinking"), "inner_model must record exactly"),
    (lambda data: data["outer_model"].update(temperature="hot"), "outer_model temperature must be"),
    (lambda data: data.pop("timeouts"), "cycle manifest is incomplete"),
    (lambda data: data["timeouts"].update(profile_seconds=120), "profile timeout differs from the cycle timeouts"),
    (lambda data: data["timeouts"].update(check_seconds=0), "timeouts must record"),
    (lambda data: data["oracles"]["sources"].pop("add"), "oracles must be pinned for exactly"),
    (lambda data: data.pop("oracles"), "cycle manifest is incomplete"),
])
def test_model_settings_timeouts_and_oracle_pins_are_required(cycle, tmp_path, change, message):
    _edit(cycle, change)
    errors = cycles.check(cycle, inventory_path=_admitted_inventory(tmp_path / "inventory.json"))[1]
    assert any(message in error for error in errors)


class _NoModel:
    """Stands in for the HTTP backend; records how it was built and can never be called."""
    built = []

    def __init__(self, provider, model, **settings):
        type(self).built.append({"provider": provider, "model": model, **settings})

    def complete(self, system, prompt):
        raise AssertionError("a model call was made")


@pytest.fixture
def launch(cycle, tmp_path, monkeypatch):
    """Run the launch command on the test cycle; any model construction or optimizer run is recorded."""
    _NoModel.built = []
    started = []
    monkeypatch.setattr(optimize_policy, "HTTPModelBackend", _NoModel)

    def run_optimizer(*args, **kwargs):
        started.append(kwargs)
        return {"selected_policy_sha256": None, "promoted": False,
                "costs": {"outer_search": {"outer_model": {"calls": 0, "failed_calls": 0}}}}

    monkeypatch.setattr(optimize_policy.optimizer, "run_optimizer", run_optimizer)
    monkeypatch.setattr(cycles, "INVENTORY", str(_admitted_inventory(tmp_path / "inventory.json")))

    def run(*flags, method="typed"):
        code = optimize_policy.main(["--cycle", str(cycle), "--method", method,
                                     "--output", str(tmp_path / "out"), *flags])
        return code, list(_NoModel.built), started
    return run


def test_cycle_launch_takes_model_settings_and_timeouts_from_the_cycle(launch, cycle, capsys):
    code, built, started = launch(method="dynamic")
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and started == [] and out["execution_status"] == "not_run"
    assert out["cycle_sha256"] == hashlib.sha256(cycle.read_bytes()).hexdigest()
    # Fifteen inner jobs and one outer model, all built from the cycle and never called.
    assert len(built) == 16 and all(model == {
        "provider": "deepseek", "model": "deepseek-flash", "api_key_env": None, "base_url": None,
        "api_version": None, "temperature": 0.7, "max_output_tokens": 4096, "timeout": 60,
        "thinking": "disabled"} for model in built)
    # Repeating the frozen values explicitly is accepted.
    assert launch("--temperature", "0.7", "--thinking", "disabled", "--model-timeout", "60",
                  "--outer-model", "deepseek-flash", "--device", "cuda")[0] == 0


@pytest.mark.parametrize("flags, message", [
    (["--temperature", "0.2"], "--temperature differs from the frozen cycle"),
    (["--outer-temperature", "0"], "--outer-temperature differs from the frozen cycle"),
    (["--max-output-tokens", "8192"], "--max-output-tokens differs from the frozen cycle"),
    (["--outer-max-output-tokens", "1024"], "--outer-max-output-tokens differs from the frozen cycle"),
    (["--thinking", "enabled"], "--thinking differs from the frozen cycle"),
    (["--outer-thinking", "enabled"], "--outer-thinking differs from the frozen cycle"),
    (["--provider", "anthropic"], "--provider differs from the frozen cycle"),
    (["--outer-model", "deepseek-pro"], "--outer-model differs from the frozen cycle"),
    (["--model-timeout", "600"], "--model-timeout differs from the frozen cycle"),
    (["--check-timeout", "5"], "--check-timeout differs from the frozen cycle"),
    (["--device", "cpu"], "--device differs from the frozen cycle"),
    (["--manifest", "examples/policies/offline-smoke-manifest.json"], "--manifest differs from the frozen cycle"),
    (["--base-url", "https://example.invalid"], "not allowed with --cycle"),
    (["--outer-fixture", "fixture.json"], "not allowed with --cycle"),
])
def test_a_model_setting_mismatch_is_rejected_before_any_model_call(launch, capsys, flags, message):
    code, built, started = launch(*flags, "--execute")
    assert code == 2 and built == [] and started == []
    assert message in capsys.readouterr().err


def test_a_changed_oracle_or_model_setting_in_the_cycle_is_rejected_before_any_model_call(
        launch, cycle, tmp_path, capsys):
    oracle = tmp_path / "oracles" / "dequantize_rowwise.py"
    original = oracle.read_text()
    oracle.write_text(original + "\n")
    code, built, started = launch("--execute")
    assert code == 2 and built == [] and started == []
    assert "oracle dequantize_rowwise changed since the cycle was frozen" in capsys.readouterr().err
    oracle.write_text(original)
    # A plan that names another inner model no longer matches the cycle, even with its pin updated.
    digest = _edit(cycle.parent / "typed-plan.json",
                   lambda data: [job.update(model="deepseek-pro") for job in data["jobs"]])
    _edit(cycle, lambda data: data["methods"]["typed"]["plan"].update(sha256=digest))
    code, built, started = launch("--execute")
    assert code == 2 and built == [] and started == []
    assert "cycle check refused the run" in capsys.readouterr().err


def test_an_intact_cycle_reaches_the_optimizer_with_the_frozen_settings(launch):
    code, built, started = launch("--execute")
    assert code == 0 and built[-1]["temperature"] == 0.7 and built[-1]["thinking"] == "disabled"
    assert built[-1]["timeout"] == 60 and len(started) == 1
    assert started[0]["timeout"] == 30 and started[0]["device"] == "cuda"


def test_launch_without_a_cycle_still_needs_its_own_arguments(tmp_path, capsys):
    assert optimize_policy.main(["--output", str(tmp_path / "out"), "--provider", "deepseek"]) == 2
    assert "required without --cycle: ['manifest', 'plan', 'outer_provider']" in capsys.readouterr().err
    assert optimize_policy.main(["--output", str(tmp_path / "out"), "--method", "typed"]) == 2
    assert "--method applies only with --cycle" in capsys.readouterr().err


def test_committed_first_cycle_is_frozen_and_passes_the_pre_run_check():
    path = ROOT / "experiments/rsi-cycle1/cycle.json"
    report, errors = cycles.check(path)
    assert errors == [] and report["status"] == "ready"
    data = json.loads(path.read_text())
    assert data["tasks"]["tuning"] == TUNING and data["tasks"]["selection"] == SELECTION
    assert data["repeats_per_task"] == 3 and data["admission"]["waived_statuses"] == ["timing_qualified"]
    assert data["per_run_limits"] == {"max_model_calls": 10, "max_evaluation_batches": 10, "max_profile_calls": 3}
    assert {task: row["blocking"] for task, row in report["admission"].items()} == {
        task: [] for task in TUNING + SELECTION}
    assert data["inner_model"] == data["outer_model"] == {
        "provider": "deepseek", "model": "deepseek-flash", "temperature": 0.7, "max_output_tokens": 4096,
        "thinking": "disabled"}
    assert data["timeouts"] == {"model_seconds": 60, "check_seconds": 30, "profile_seconds": 900}
    assert report["oracle_gpu_evidence"] == "pinned"
    for task in TUNING + SELECTION:  # the pinned sources are the committed example oracles
        source = ROOT / f"examples/experiments/oracles/{task}.py"
        assert report["oracle_sha256"][task] == hashlib.sha256(source.read_bytes()).hexdigest()
