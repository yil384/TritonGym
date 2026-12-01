"""Diagnostic timing-bias tooling: statistics, schema, blocked mode, and comparison.

CPU tests use fake CUDA events and CPU tensors; they never produce GPU timing
evidence. The real-CUDA test at the end skips only when CUDA is unavailable.
"""
import copy
import json
import math

import pytest
import torch

from benchmark.diagnostics import common, timing_bias as bias
from benchmark.taskpacks import core, eligibility, scoring


SMALL = {"warmup_iterations": 1, "measured_iterations": 6, "bootstrap_resamples": 200, "do_bench": False}
TORCH_ADD = "def triton_add(a, b):\n    return a + b\n"


@pytest.mark.parametrize("settings", [
    {"unknown": 1}, {"measured_iterations": 4}, {"measured_iterations": 201}, {"warmup_iterations": 0},
    {"bootstrap_resamples": 10}, {"do_bench": 1}, {"max_relative_iqr": math.nan}, {"timeout": 0},
    {"bootstrap_seed": -1}, [],
])
def test_invalid_settings_are_rejected(settings):
    result, error = bias.normalize_settings(settings)
    assert result is None and error


def test_bootstrap_is_paired_deterministic_and_rejects_bad_samples():
    numerator = [2.0, 2.2, 1.8, 2.1, 1.9, 2.0]
    denominator = [1.0, 1.1, 0.9, 1.05, 0.95, 1.0]
    first, error = bias.bootstrap_ratio(numerator, denominator, resamples=500, seed=3)
    assert error is None
    second, _ = bias.bootstrap_ratio(numerator, denominator, resamples=500, seed=3)
    assert first == second
    assert first["ratio"] == pytest.approx(2.0)
    assert first["ci95"][0] <= first["ratio"] <= first["ci95"][1]
    assert first["interval_scope"] == "within_process_rounds_not_independent_observations"
    assert bias.bootstrap_ratio(numerator, denominator[:-1], resamples=10, seed=0)[1]
    assert bias.bootstrap_ratio(numerator[:4], denominator[:4], resamples=10, seed=0)[1]
    for bad in (0.0, -1.0, math.nan, math.inf):
        assert bias.bootstrap_ratio(numerator[:-1] + [bad], denominator, resamples=10, seed=0)[1]


def test_analysis_isolates_guard_and_barrier_factors():
    settings, _ = bias.normalize_settings(SMALL)
    base = [1.0, 1.02, 0.98, 1.01, 0.99, 1.0]
    samples = {"unguarded_sync_before_end": [value * 1.5 for value in base],
               "unguarded_no_sync_before_end": base,
               "guarded_sync_before_end": [value * 3.0 for value in base],
               "guarded_no_sync_before_end": [value * 2.0 for value in base],
               "production_oracle_path": [value * 1.5 for value in base],
               "production_candidate_path": [value * 3.0 for value in base]}
    result = bias.analyze_case(samples, settings, self_vs_self=([v * 1.2 for v in base], base))
    ratios = {name: value["ratio"] for name, value in result["ratios"].items()}
    assert ratios == pytest.approx({
        "barrier_effect_unguarded": 1.5, "barrier_effect_guarded": 1.5,
        "guard_effect_with_barrier": 2.0, "guard_effect_without_barrier": 2.0,
        "production_candidate_over_oracle_path": 2.0, "replica_check_oracle_path": 1.0,
        "replica_check_candidate_path": 1.0, bias.SELF_VS_SELF: 1.2})
    assert set(result["variants"]) == set(samples) and result["analysis_errors"] == {}
    partial = bias.analyze_case({"unguarded_sync_before_end": base, "unguarded_no_sync_before_end": [1.0] * 3},
                                settings)
    assert "unguarded_no_sync_before_end" in partial["analysis_errors"]
    assert "barrier_effect_unguarded" in partial["analysis_errors"]


@pytest.fixture
def fake_cuda(monkeypatch):
    clock = {"time": 0.0}

    class Event:
        def __init__(self, *, enable_timing):
            self.stamp = None

        def record(self):
            clock["time"] += 1.0
            self.stamp = clock["time"]

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return other.stamp - self.stamp

    original = core._reference_case
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: clock.__setitem__("time", clock["time"] + 0.5))
    monkeypatch.setattr(core, "_reference_case", lambda t, c, ref, device, limit: original(t, c, ref, "cpu", limit))
    monkeypatch.setattr(eligibility, "observe_call", lambda fn, args, kwargs, **unused:
                        (fn(*args, **kwargs), {"eligible": True, "status": "eligible", "reason": "mock_only"}))
    monkeypatch.setattr(eligibility, "guarded_call", lambda fn, args, kwargs, **unused:
                        (fn(*args, **kwargs), {"eligible": True, "status": "eligible"}))
    return clock


def _task(task_id="add", cases=2):
    task = core.load_task(core.load_pack(bias.DEFAULT_PACK), task_id)
    task["cases"] = task["cases"][:cases]
    return task


def test_inline_measurement_pairs_every_variant_and_checks_outputs(fake_cuda):
    settings, _ = bias.normalize_settings(SMALL)
    result = bias._measure_inline(_task(), TORCH_ADD, settings, 8_388_608)
    assert result["status"] == "measured"
    for row in result["cases"]:
        assert set(row["samples_ms"]) == set(bias.VARIANTS)
        assert all(len(samples) == 6 and all(value > 0 for value in samples)
                   for samples in row["samples_ms"].values())
        assert row["do_bench"] == {"status": "disabled"}
        assert row["order"] == "cyclic_rotation_per_round"
    # The barrier adds one fake synchronize interval inside the event pair.
    first = result["cases"][0]["samples_ms"]
    assert first["unguarded_sync_before_end"][0] == first["unguarded_no_sync_before_end"][0] + 0.5


def test_inline_measurement_stops_on_incorrect_oracle_and_skips_guard_when_ineligible(fake_cuda, monkeypatch):
    settings, _ = bias.normalize_settings(SMALL)
    wrong = bias._measure_inline(_task(), "def triton_add(a, b):\n    return a\n", settings, 8_388_608)
    assert wrong["status"] == "incomplete" and wrong["cases"][0]["status"] == "oracle_incorrect"
    assert len(wrong["cases"]) == 1
    monkeypatch.setattr(eligibility, "observe_call", lambda fn, args, kwargs, **unused:
                        (fn(*args, **kwargs), {"eligible": False, "status": "ineligible",
                                               "reason": "forbidden_torch_operation"}))
    result = bias._measure_inline(_task(cases=1), TORCH_ADD, settings, 8_388_608)
    row = result["cases"][0]
    assert result["status"] == "measured"
    assert set(row["samples_ms"]) == set(bias.VARIANTS) - set(bias.GUARDED_VARIANTS)
    assert set(row["skipped_variants"]) == set(bias.GUARDED_VARIANTS)


def test_do_bench_is_not_applied_to_declared_mutations():
    task = core.load_task(core.load_pack(), "adam_update")
    result = bias._do_bench(None, (), {}, None, task, bias.DEFAULT_SETTINGS)
    assert result["status"] == "not_applicable_declared_mutations"


def test_blocked_without_cuda_executes_nothing(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("must not execute without CUDA")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(scoring, "profile_candidate", forbidden)
    monkeypatch.setattr(bias, "_run_worker", forbidden)
    report, error = bias.measure(tmp_path / "bias.json")
    assert error is None
    assert report["status"] == "blocked_no_cuda"
    assert report["report_kind"] == "diagnostic_bias_measurement" and report["scored_result"] is False
    assert [row["status"] for row in report["tasks"]] == ["blocked_no_cuda"] * 3
    assert json.loads((tmp_path / "bias.json").read_text()) == report
    assert bias.measure(tmp_path / "bias.json")[1].endswith("never overwritten")


def _synthetic_samples(scale=1.0):
    base = [1.0, 1.01, 0.99, 1.02, 0.98, 1.0]
    factors = {"unguarded_sync_before_end": 1.4, "unguarded_no_sync_before_end": 1.0,
               "guarded_sync_before_end": 2.0, "guarded_no_sync_before_end": 1.6,
               "production_oracle_path": 1.4, "production_candidate_path": 2.0}
    return {name: [value * factor * scale for value in base] for name, factor in factors.items()}


@pytest.fixture
def fake_measurement(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(common, "environment", lambda cuda: {"cuda_available": cuda, "gpu": "MOCK ONLY"})
    def profile(task, code, oracle, **kwargs):
        assert code == oracle  # self-vs-self through the production scorer
        timing = scoring.summarize_samples([1.0] * kwargs["settings"]["measured_iterations"], 1.0)
        return {"status": "profiled", "cases": [{"case_id": case["id"], "candidate_timing": timing,
                                                  "oracle_timing": timing} for case in task["cases"]]}
    def worker(task, code, settings, limit):
        return {"status": "measured", "precision": {"mock": True}, "cases": [
            {"case_id": case["id"], "status": "measured", "samples_ms": _synthetic_samples(),
             "order": "cyclic_rotation_per_round", "do_bench": {"status": "disabled"}}
            for case in task["cases"]]}
    monkeypatch.setattr(scoring, "profile_candidate", profile)
    monkeypatch.setattr(bias, "_run_worker", worker)


def test_measure_report_schema_and_labels(tmp_path, fake_measurement):
    report, error = bias.measure(tmp_path / "a.json", tasks=["add", "matmul"],
                                 settings={**SMALL, "measured_iterations": 6})
    assert error is None and report["status"] == "measured"
    assert report["report_kind"] == "diagnostic_bias_measurement"
    assert report["scored_result"] is False and report["leaderboard_ready"] is False
    assert "not independent" in report["sample_independence"]
    assert report["oracle_sha256"]["add"] == core.code_sha256(
        (bias.DEFAULT_ORACLE_DIR / "add.py").read_text())
    assert set(report["ratios"]) == set(bias.RATIOS) | {bias.SELF_VS_SELF}
    for task in report["tasks"]:
        assert task["production_self_vs_self"]["status"] == "profiled"
        for case in task["cases"]:
            assert set(case["ratios"]) == set(bias.RATIOS) | {bias.SELF_VS_SELF}
            assert case["ratios"]["guard_effect_with_barrier"]["ratio"] == pytest.approx(2.0 / 1.4)


def test_missing_oracle_is_explicit_not_dropped(tmp_path, fake_measurement):
    (tmp_path / "oracles").mkdir()
    (tmp_path / "oracles/add.py").write_text((bias.DEFAULT_ORACLE_DIR / "add.py").read_text())
    report, _ = bias.measure(tmp_path / "a.json", oracle_dir=tmp_path / "oracles", settings=SMALL)
    assert {row["task_id"]: row["status"] for row in report["tasks"]} == {
        "add": "measured", "log_softmax": "missing_oracle", "matmul": "missing_oracle"}
    assert report["status"] == "incomplete"
    assert bias.measure(tmp_path / "b.json", tasks=["nope"])[1]
    assert bias.measure(tmp_path / "c.json", oracle_dir=tmp_path, profile_config=tmp_path)[1]


def test_profile_config_oracle_map_is_supported(tmp_path, fake_measurement):
    report, error = bias.measure(tmp_path / "a.json", profile_config=core.REPO_ROOT /
                                 "examples/experiments/public-profile.json", tasks=["log_softmax"], settings=SMALL)
    assert error is None and report["tasks"][0]["status"] == "measured"


def test_compare_detects_consistency_ratio_changes_rankings_and_identity(tmp_path, fake_measurement):
    first, _ = bias.measure(tmp_path / "a.json", tasks=["add"], settings=SMALL)
    second, _ = bias.measure(tmp_path / "b.json", tasks=["add"], settings=SMALL)
    comparison, error = bias.compare_reports(first, second)
    assert error is None
    assert comparison["verdict"] == "consistent" and comparison["ratios_changed"] == 0
    assert comparison["report_kind"] == "diagnostic_bias_measurement"
    assert comparison["ratios_compared"] == len(first["tasks"][0]["cases"]) * (len(bias.RATIOS) + 1)

    shifted = copy.deepcopy(second)
    case = shifted["tasks"][0]["cases"][0]
    case["ratios"]["guard_effect_with_barrier"]["ratio"] *= 1.2
    case["ratios"]["guard_effect_with_barrier"]["ci95"] = [10.0, 11.0]
    case["variants"]["unguarded_no_sync_before_end"]["median_ms"] = 99.0
    changed, _ = bias.compare_reports(first, shifted, max_ratio_change=0.05)
    assert changed["verdict"] == "inconsistent_or_incomplete" and changed["ratios_changed"] == 1
    row = next(r for r in changed["ratios"] if r["changed"])
    assert row["ratio"] == "guard_effect_with_barrier" and row["ci95_overlap"] is False
    assert any(value["changed"] for value in changed["variant_rankings"].values())
    assert bias.compare_reports(first, shifted, max_ratio_change=0.5)[0]["ratios_changed"] == 0

    other = copy.deepcopy(second)
    other["oracle_sha256"]["add"] = "0" * 64
    assert "oracle_sha256" in bias.compare_reports(first, other)[1]
    other = copy.deepcopy(second)
    other["environment"]["gpu"] = "another device"
    assert "environment.gpu" in bias.compare_reports(first, other)[1]
    assert bias.compare_reports(first, {"report_kind": "scored"})[1]
    assert bias.compare_reports(first, {**second, "status": "blocked_no_cuda"})[1]
    missing = copy.deepcopy(second)
    missing["tasks"][0]["cases"].pop()
    assert bias.compare_reports(first, missing)[0]["missing_in_one_report"]


def test_kendall_tau():
    assert bias._kendall_tau(["a", "b", "c"], ["a", "b", "c"]) == 1
    assert bias._kendall_tau(["a", "b", "c"], ["c", "b", "a"]) == -1
    assert bias._kendall_tau(["a"], ["a"]) is None


def test_cli_compare_and_parsing(tmp_path, fake_measurement, capsys):
    assert bias.main(["measure", "--output", str(tmp_path / "a.json"), "--tasks", "add",
                      "--settings-json", json.dumps(SMALL)]) == 0
    assert bias.main(["measure", "--case-pack", str(bias.DEFAULT_PACK), "--output", str(tmp_path / "b.json"),
                      "--tasks", "add", "--settings-json", json.dumps(SMALL)]) == 0
    assert bias.main(["compare", str(tmp_path / "a.json"), str(tmp_path / "b.json"),
                      "--output", str(tmp_path / "cmp.json")]) == 0
    assert json.loads((tmp_path / "cmp.json").read_text())["verdict"] == "consistent"
    assert bias.main(["measure", "--output", str(tmp_path / "c.json"), "--settings-json", "{\"x\": 1}"]) == 2
    for argv in ([], ["measure"], ["measure", "--output", "x", "--oracle-dir", "a", "--profile-config", "b"],
                 ["compare", "a.json"]):
        with pytest.raises(SystemExit):
            bias.main(argv)
    capsys.readouterr()


def test_run_twice_uses_two_processes_and_saves_blocked_reports(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    comparison, error = bias.run_twice(tmp_path / "twice", ["--tasks", "add"])
    assert comparison is None and error.startswith("blocked_no_cuda")
    for index in (1, 2):
        saved = json.loads((tmp_path / f"twice/invocation-{index}.json").read_text())
        assert saved["status"] == "blocked_no_cuda" and saved["report_kind"] == bias.REPORT_KIND
    assert bias.run_twice(tmp_path / "twice", [])[1].endswith("choose a new path")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="timing-bias measurement requires a real CUDA GPU")
def test_real_cuda_timing_bias_measurement(tmp_path):
    """Diagnostic path must run end to end on CUDA; no bias threshold is asserted."""
    report, error = bias.measure(tmp_path / "bias.json", tasks=["add"],
                                 settings={"warmup_iterations": 2, "measured_iterations": 10,
                                           "bootstrap_resamples": 200, "do_bench_rep_ms": 20})
    assert error is None and report["status"] == "measured", report
    case = report["tasks"][0]["cases"][0]
    assert set(case["samples_ms"]) == set(bias.VARIANTS)
    assert set(case["ratios"]) == set(bias.RATIOS) | {bias.SELF_VS_SELF}
    assert case["do_bench"]["status"] == "measured"
    assert all(math.isfinite(value["ratio"]) and value["ratio"] > 0 for value in case["ratios"].values())
