"""CPU checks for the old-versus-repaired evaluator reliability study (no GPU, no Triton, no network)."""
import csv
import io
import json
from pathlib import Path

import pytest

from benchmark.reliability import analysis, corpus, revisions, study
from benchmark.reliability.probes import PROBES

REPO = Path(__file__).resolve().parents[2]
LEGACY = revisions.KNOWN_REVISIONS["legacy"]["commit"]
REPAIRED = revisions.KNOWN_REVISIONS["repaired"]["commit"]


def _have(commit):
    sha, err = revisions.resolve_commit(REPO, commit)
    return err is None


needs_history = pytest.mark.skipif(
    not (_have(LEGACY) and _have(REPAIRED)),
    reason="pinned evaluator commits are absent (shallow clone); CI checks out full history")


# ----------------------------------------------------------------------------- manifest freezing

def _natural_root(tmp_path):
    root = tmp_path / "generated_code"
    for model, method, op, body in [
        ("org/model-a", "oneshot", "add", "def triton_add(input, other):\n    return input + other\n"),
        ("model-b", "geak", "add", "def triton_add(input, other):\n    return (input + other).unsqueeze(0)\n"),
        ("model-b", "geak", "not_a_task", "x = 1\n"),
    ]:
        path = root / model / method / f"{op}_code.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    (root / "aa_leader_123.py").write_text("x = 1\n")  # unlabelled: excluded, not guessed
    (root / "model-c" / "unknownmethod").mkdir(parents=True, exist_ok=True)
    (root / "model-c" / "unknownmethod" / "add_code.py").write_text("x = 1\n")
    return root


def test_freeze_records_hashes_provenance_and_semantics(tmp_path):
    out = tmp_path / "study"
    out.mkdir()
    manifest, err = corpus.build_manifest(REPO, out, natural_roots=[("lab", _natural_root(tmp_path))],
                                          suites=["data_v2"], spec_commit="HEAD")
    assert err is None, err
    by_prov = manifest["counts"]["by_provenance"]
    assert by_prov == {corpus.NATURAL: 2, corpus.PROBE: len(PROBES)}
    natural = [c for c in manifest["candidates"] if c["provenance"] == corpus.NATURAL]
    assert {c["labels"]["model"] for c in natural} == {"org/model-a", "model-b"}
    assert {c["labels"]["corpus"] for c in natural} == {"lab"}
    for cand in manifest["candidates"]:
        data = (out / cand["source_path"]).read_bytes()
        assert corpus.sha256_bytes(data) == cand["source_sha256"]
        assert cand["semantics_reference"]["reference_sha256"]
    probe_rows = [c for c in manifest["candidates"] if c["provenance"] == corpus.PROBE]
    assert all(c["construction"]["semantics"] in ("correct", "incorrect", "debatable") for c in probe_rows)
    assert manifest["exclusions"]["natural:task_not_in_selected_suites"] == 1
    assert any("unlabelled_file" in k for k in manifest["exclusions"])
    assert any("unknown_method_directory" in k for k in manifest["exclusions"])
    spec = json.loads((out / manifest["spec_file"]["path"]).read_text())
    assert "add" in spec and "rs_fft" in spec and "relu" in spec

    again, err = corpus.build_manifest(REPO, out, natural_roots=[("lab", _natural_root(tmp_path))],
                                       suites=["data_v2"], spec_commit="HEAD")
    assert err is None and again["corpus_sha256"] == manifest["corpus_sha256"]


def test_frozen_corpus_cannot_change_silently(tmp_path):
    out = tmp_path / "study"
    out.mkdir()
    manifest, err = corpus.build_manifest(REPO, out, suites=["data_v2"], spec_commit="HEAD")
    assert err is None
    _, err = corpus.build_manifest(REPO, out, natural_roots=[("lab", _natural_root(tmp_path))],
                                   suites=["data_v2"], spec_commit="HEAD")
    assert err and "different frozen corpus" in err
    victim = out / manifest["candidates"][0]["source_path"]
    victim.write_text(victim.read_text() + "\n# edited\n")
    _, err = corpus.load_manifest(out)
    assert err and "missing or changed" in err


def test_first_case_numel_follows_the_legacy_shape_rule():
    assert corpus.first_case_numel([[[4, 8], [4, 8]], [[1024], [1024]]]) == 64
    assert corpus.first_case_numel([[3, 5], [5]]) == 20
    assert corpus.first_case_numel([7, 3]) == 21


# ----------------------------------------------------------------------------- revision pinning

def test_revision_arguments():
    chosen, err = revisions.parse_revision_args(None)
    assert err is None and list(chosen) == ["legacy", "pr6", "repaired"]
    assert revisions.parse_revision_args(["legacy"])[1]
    assert revisions.parse_revision_args(["legacy", "legacy"])[1]
    chosen, err = revisions.parse_revision_args(["old=abc123", "repaired"])
    assert err is None and chosen["old"] == "abc123"
    assert revisions.resolve_commit(REPO, "0" * 40)[1]


@needs_history
def test_materialized_revisions_are_the_pinned_bytes(tmp_path):
    legacy, err = revisions.materialize_revision(REPO, "legacy", LEGACY, tmp_path)
    assert err is None, err
    repaired, err = revisions.materialize_revision(REPO, "repaired", REPAIRED, tmp_path)
    assert err is None, err
    assert legacy["commit"] == LEGACY and repaired["commit"] == REPAIRED
    # The shared comparison module did not exist before PR #6.
    assert "benchmark/eval/correctness.py" not in legacy["files"]
    assert "benchmark/eval/correctness.py" in repaired["files"]
    legacy_tools = Path(legacy["tree"]) / "benchmark" / "eval" / "tools.py"
    assert "nan_to_num" in legacy_tools.read_text() and "compare_outputs" not in legacy_tools.read_text()
    # A modified cached tree is re-extracted rather than trusted.
    legacy_tools.write_text("# tampered\n")
    again, err = revisions.materialize_revision(REPO, "legacy", LEGACY, tmp_path)
    assert err is None
    assert again["files"] == legacy["files"]
    assert "nan_to_num" in legacy_tools.read_text()


@pytest.fixture(scope="module")
def scored_probes(tmp_path_factory):
    if not (_have(LEGACY) and _have(REPAIRED)):
        pytest.skip("pinned evaluator commits are absent (shallow clone)")
    out = tmp_path_factory.mktemp("reliability")
    manifest, err = corpus.build_manifest(REPO, out, suites=["data_v2"], spec_commit="HEAD")
    assert err is None, err
    records = {}
    for label, commit in (("legacy", LEGACY), ("repaired", REPAIRED)):
        records[label], err = revisions.materialize_revision(REPO, label, commit, out / "revisions")
        assert err is None, err
    wanted = {"probe/add_correct", "probe/add_extra_leading_dim", "probe/adam_do_nothing",
              "probe/adam_correct_out_of_place", "probe/log_nan_to_zero"}
    counts, err = study.score_corpus(out, manifest, records, "cpu", jobs=4, timeout=120, candidate_ids=wanted)
    assert err is None and all(c["ran"] == len(wanted) for c in counts.values()), counts
    _, err = study.run_independent(out, manifest, {"probe/adam_do_nothing", "probe/log_correct"} | wanted, "cpu",
                                   jobs=4, timeout=120)
    assert err is None
    return out, manifest, records


def _rows(out, manifest, records):
    from benchmark.reliability.report import load_independent, load_revision_rows
    return load_revision_rows(out, manifest, records, "cpu"), load_independent(out, manifest, "cpu")


@needs_history
def test_old_revision_really_is_the_old_code(scored_probes):
    out, manifest, records = scored_probes
    rows, _ = _rows(out, manifest, records)
    legacy, repaired = rows["legacy"], rows["repaired"]
    for cid in legacy:
        assert legacy[cid]["evaluator_loaded_from"].startswith(records["legacy"]["tree"])
        assert repaired[cid]["evaluator_loaded_from"].startswith(records["repaired"]["tree"])
    assert analysis.accepted(legacy["probe/add_correct"]) and analysis.accepted(repaired["probe/add_correct"])
    # Known behavioural differences of the legacy rule:
    assert analysis.accepted(legacy["probe/add_extra_leading_dim"])        # broadcast hides the shape
    assert analysis.outcome_category(repaired["probe/add_extra_leading_dim"]) == "wrong_shape"
    assert analysis.accepted(legacy["probe/adam_do_nothing"])               # shared inputs hide the no-op
    assert not analysis.accepted(repaired["probe/adam_do_nothing"])
    assert not analysis.accepted(legacy["probe/adam_correct_out_of_place"])  # and reject a correct answer
    assert analysis.accepted(repaired["probe/adam_correct_out_of_place"])
    assert analysis.accepted(legacy["probe/log_nan_to_zero"])               # NaN mapped to zero error
    assert analysis.outcome_category(repaired["probe/log_nan_to_zero"]) == "nonfinite"


@needs_history
def test_scoring_is_resumable_without_rerunning(scored_probes):
    out, manifest, records = scored_probes
    before = {label: study.results_path(out, label, "cpu").read_text() for label in records}
    counts, err = study.score_corpus(out, manifest, records, "cpu", jobs=2, timeout=120,
                                     candidate_ids={"probe/add_correct", "probe/adam_do_nothing"})
    assert err is None and all(c["pending_before"] == 0 for c in counts.values())
    assert before == {label: study.results_path(out, label, "cpu").read_text() for label in records}


@needs_history
def test_independent_recomputation_and_disagreement_causes(scored_probes):
    out, manifest, records = scored_probes
    rows, independent = _rows(out, manifest, records)
    noop = independent["probe/adam_do_nothing"]
    assert noop["status"] == "ok" and noop["reference_mutated_args"] == [0, 2]
    assert noop["candidate_mutated_args"] == [] and noop["problems"] == ["tolerance"]
    assert independent["probe/log_correct"]["reference_repeatable"]  # NaN == NaN for repeatability
    assert independent["probe/log_correct"]["problems"] == []
    cause = analysis.disagreement_cause(rows["legacy"]["probe/adam_do_nothing"],
                                        rows["repaired"]["probe/adam_do_nothing"], noop)
    assert cause == ("missing_mutation", "independent_recomputation")
    cause = analysis.disagreement_cause(rows["legacy"]["probe/adam_correct_out_of_place"],
                                        rows["repaired"]["probe/adam_correct_out_of_place"],
                                        independent["probe/adam_correct_out_of_place"])
    assert cause[0] == "shared_input_aliasing"
    assert analysis.auto_suggestion(independent["probe/adam_correct_out_of_place"]) == "consistent_with_float64_reference"

    from benchmark.reliability.report import build_report
    report, err = build_report(out, manifest, records, "cpu", [("legacy", "repaired")], bootstrap=0)
    assert err is None, err
    table = report["pairwise"]["legacy->repaired"][corpus.PROBE]["table"]
    assert table["older_accepts_only"] == 3 and table["newer_accepts_only"] == 1
    sheet = json.loads((out / "adjudication.json").read_text())
    assert {r["semantic_verdict"] for r in sheet["rows"]} == {analysis.UNADJUDICATED}
    # A reviewer's verdict survives regeneration; the automatic suggestion never fills it.
    sheet["rows"][0].update(semantic_verdict="semantically_incorrect", adjudicator="reviewer")
    (out / "adjudication.json").write_text(json.dumps(sheet))
    build_report(out, manifest, records, "cpu", [("legacy", "repaired")], bootstrap=0)
    again = json.loads((out / "adjudication.json").read_text())["rows"]
    assert again[0]["semantic_verdict"] == "semantically_incorrect" and again[0]["adjudicator"] == "reviewer"
    assert all(r["semantic_verdict"] == analysis.UNADJUDICATED for r in again[1:])
    header = next(csv.reader(io.StringIO((out / "adjudication.csv").read_text())))
    assert "semantic_verdict" in header and "legacy_accepted" in header


# ----------------------------------------------------------------------------- category assignment

def _row(outcome, message="", notes=""):
    return {"outcome": outcome, "verifier_message": message, "notes": notes}


@pytest.mark.parametrize("row, expected", [
    (_row("accepted"), "accepted"),
    (_row("timeout"), "timeout"),
    (_row("process_crash"), "process_crash"),
    (_row("rejected", "compile failed", "import failure"), "compile_error"),
    (_row("rejected", "compile failed", "reference runtime failure"), "evaluator_error"),
    (_row("rejected", "runtime error: boom", "runtime failure"), "runtime_error"),
    (_row("rejected", "runtime error: output count mismatch: got 2 vs reference 1", "metric aggregation failure"), "output_count"),
    (_row("rejected", "runtime error: correctness evaluation failure: x", "correctness failure"), "comparison_error"),
    (_row("rejected", "runtime error: symbol triton_add missing"), "compile_error"),
    (_row("rejected", "output mismatch: output shape (1, 4) differs from reference shape (4,)"), "wrong_shape"),
    (_row("rejected", "output mismatch: 3 of 4 values are NaN or infinity where the reference is not, or the reverse"), "nonfinite"),
    (_row("rejected", "output mismatch: integer outputs require exact equality"), "integer_exactness"),
    (_row("rejected", "output mismatch: output and reference must have the same complex/real category"), "dtype_category"),
    (_row("rejected", "tolerance exceeded (max_abs=1.0)"), "tolerance"),
    (None, "missing"),
])
def test_outcome_categories_come_from_each_revisions_own_message(row, expected):
    assert analysis.outcome_category(row) == expected


ACCEPT = _row("accepted")


@pytest.mark.parametrize("newer, independent, expected", [
    (_row("rejected", "output mismatch: output shape (2, 4) differs from reference shape (4,)"), None, "wrong_shape_broadcast"),
    (_row("rejected", "output mismatch: 1 of 4 values are NaN or infinity"), None, "nonfinite"),
    (_row("rejected", "output mismatch: a floating-point reference requires a floating-point output"), None, "dtype_complex_cast"),
    (_row("rejected", "output mismatch: integer outputs require exact equality"),
     {"status": "ok", "outputs": [{"ref_max_abs_value": 2 ** 53 + 5}]}, "integer_precision_above_2_53"),
    (_row("rejected", "output mismatch: integer outputs require exact equality"), None, "integer_exactness"),
    (_row("rejected", "tolerance exceeded (max_abs=2)"), None, "tolerance_only"),
    (_row("rejected", "tolerance exceeded (max_abs=2)"),
     {"status": "ok", "reference_repeatable": False, "outputs": []}, "nondeterministic_reference"),
    (_row("rejected", "tolerance exceeded (max_abs=2)"),
     {"status": "ok", "outputs": [{"ref_dtype": "torch.complex128", "problem": "tolerance"}]}, "dtype_complex_cast"),
    (_row("rejected", "tolerance exceeded (max_abs=2)"),
     {"status": "ok", "reference_mutated_args": [0], "mutation_checks": [{"arg": 0, "matches_reference_post_state": False}],
      "outputs": []}, "missing_mutation"),
    (_row("rejected", "tolerance exceeded (max_abs=2)"),  # mutated, but differently: not "missing"
     {"status": "ok", "reference_mutated_args": [0], "candidate_mutated_args": [0], "outputs": []},
     "shared_input_aliasing"),
    (_row("rejected", "tolerance exceeded (max_abs=2)"),
     {"status": "ok", "reference_consumes_global_rng": True, "reference_mutated_args": [2], "outputs": []},
     "nondeterministic_reference"),
    (_row("timeout"), None, "crash_timeout"),
    (_row("evaluator_error"), None, "evaluator_error"),
])
def test_disagreement_causes(newer, independent, expected):
    cause, basis = analysis.disagreement_cause(ACCEPT, newer, independent)
    assert cause == expected and basis
    assert analysis.disagreement_cause(ACCEPT, ACCEPT) == ("", "")


def test_resume_identity_is_the_mode_protocol():
    old_sha = "9ce41821f75b54f2337c4523c678fc7982e97be523ff2c22d324adbc78e8cb7d"
    assert study.record_protocol({"worker_sha256": old_sha}, "score") == study.SCORE_PROTOCOL
    assert study.record_protocol({"worker_sha256": old_sha}, "independent") != study.INDEPENDENT_PROTOCOL
    rows = [{"candidate_id": "c", "source_sha256": "s", "commit": None, "worker_sha256": old_sha, "status": "old"},
            {"candidate_id": "c", "source_sha256": "s", "commit": None, "protocol": study.INDEPENDENT_PROTOCOL,
             "status": "new"},
            {"candidate_id": "c", "source_sha256": "s", "commit": None, "protocol": study.INDEPENDENT_PROTOCOL,
             "outcome": "interrupted"}]
    assert study.latest_by_candidate(rows, None, {"c": "s"}, "independent")["c"]["status"] == "new"
    assert study.latest_by_candidate(rows[:1], None, {"c": "s"}, "independent") == {}


def test_auto_suggestion_is_only_a_suggestion():
    assert analysis.auto_suggestion({"status": "ok", "problems": [], "reference_consumes_global_rng": True}) \
        == "manual_review_reference_draws_global_rng"
    assert analysis.auto_suggestion(None) == "independent_check_not_run"
    assert analysis.auto_suggestion({"status": "ok", "problems": []}) == "consistent_with_float64_reference"
    assert analysis.auto_suggestion({"status": "ok", "problems": ["shape"], "outputs": [{"problem": "shape"}]}) \
        == "inconsistent_with_float64_reference:shape"
    assert analysis.auto_suggestion({"status": "ok", "problems": ["category"],
                                     "outputs": [{"problem": "category", "values_equal_ignoring_dtype": True}]}) \
        == "manual_review_values_match_but_dtype_category_differs"


# ----------------------------------------------------------------------------- ranking sensitivity

def test_kendall_tau_b_matches_the_reference_formula_with_ties():
    x = {"a": 0.5, "b": 0.4, "c": 0.4, "d": 0.1, "e": 0.3}
    y = {"a": 0.2, "b": 0.4, "c": 0.3, "d": 0.1, "e": 0.3}
    res, err = analysis.kendall_tau_b(x, y)
    assert err is None
    assert res["tau_b"] == pytest.approx(0.2222222222222222)  # scipy.stats.kendalltau (tau-b)
    assert (res["concordant"], res["discordant"]) == (5, 3)
    assert res["order_flips"] == [["a", "b"], ["a", "c"], ["a", "e"]]
    assert analysis.kendall_tau_b(x, x)[0]["tau_b"] == pytest.approx(1.0)
    assert analysis.kendall_tau_b(x, {k: -v for k, v in x.items()})[0]["tau_b"] == pytest.approx(-1.0)
    assert analysis.kendall_tau_b({"a": 1}, {"a": 1})[1]
    assert analysis.average_ranks(x) == {"a": 1.0, "b": 2.5, "c": 2.5, "e": 4.0, "d": 5.0}


def test_ranking_sensitivity_on_synthetic_labels():
    """Synthetic: method A wins only through false acceptances that the newer revision removes."""
    cands, old, new = [], {}, {}
    plan = {  # method -> per-task (old accepted, new accepted)
        "A": [(1, 0), (1, 0), (1, 1), (1, 1)],
        "B": [(1, 1), (1, 1), (1, 1), (0, 0)],
        "C": [(0, 0), (1, 1), (0, 0), (0, 0)],
    }
    for method, outcomes in plan.items():
        for i, (o, n) in enumerate(outcomes):
            cid = f"synthetic/{method}/t{i}"
            cands.append({"candidate_id": cid, "task": f"t{i}", "provenance": corpus.NATURAL,
                          "labels": {"model": "m", "method": method}})
            old[cid] = _row("accepted") if o else _row("rejected", "tolerance exceeded (max_abs=1)")
            new[cid] = _row("accepted") if n else _row("rejected", "tolerance exceeded (max_abs=1)")
    # Method C never submitted t3 in this variant: a missing candidate counts as a failure.
    cands = [c for c in cands if c["candidate_id"] != "synthetic/C/t3"]
    res, err = analysis.ranking_sensitivity(cands, old, new, lambda c: c["labels"]["method"], bootstrap=200, seed=1)
    assert err is None
    assert res["task_universe"] == 4
    assert res["systems"]["A"]["older"]["rate"] == 1.0 and res["systems"]["A"]["newer"]["rate"] == 0.5
    assert res["systems"]["C"]["older"]["submitted"] == 3
    assert (res["systems"]["A"]["rank_older"], res["systems"]["A"]["rank_newer"]) == (1.0, 2.0)
    assert res["kendall"]["order_flips"] == [["A", "B"]]
    assert res["max_abs_rank_change"] == 1.0
    assert res["bootstrap"]["resamples"] == 200 and res["bootstrap"]["unit"] == "task"
    again, _ = analysis.ranking_sensitivity(cands, old, new, lambda c: c["labels"]["method"], bootstrap=200, seed=1)
    assert again == res  # deterministic


def test_aggregated_systems_count_every_model_not_the_last_one():
    """A method-level system pools all its models: two models x two tasks = four slots."""
    cands, rows = [], {}
    for model, results in (("m1", (1, 1)), ("m2", (0, 0))):
        for i, ok in enumerate(results):
            cid = f"x/{model}/t{i}"
            cands.append({"candidate_id": cid, "task": f"t{i}", "labels": {"model": model, "method": "A"}})
            rows[cid] = _row("accepted") if ok else _row("rejected", "tolerance exceeded (max_abs=1)")
    cands.append({"candidate_id": "x/m3/t0", "task": "t0", "labels": {"model": "m3", "method": "B"}})
    rows["x/m3/t0"] = _row("accepted")
    scores = analysis.system_scores(cands, rows, ["t0", "t1"], lambda c: c["labels"]["method"])
    assert scores["A"] == {"accepted": 2, "units": 2, "tasks": 2, "slots": 4, "submitted": 4, "rate": 0.5}
    assert scores["B"]["rate"] == 0.5 and scores["B"]["submitted"] == 1


def test_cli_parser_exposes_both_devices():
    import importlib.util
    spec = importlib.util.spec_from_file_location("reliability_cli", REPO / "scripts" / "reliability_study.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = module.build_parser().parse_args(["score", "--out", "/nonexistent", "--device", "cuda"])
    assert args.device == "cuda" and args.revision is None and not args.triton_interpret
