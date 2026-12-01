"""Proposed family split manifest: invariants, pinned hashes, and leak refusal (CPU only)."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

from benchmark.splits import cli as split_cli
from benchmark.splits import manifest as sm
from benchmark.taskpacks import core

ROOT = Path(__file__).resolve().parents[2]


def _load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


planner = _load_script("split_test_planner", "scripts/plan_harness_experiments.py")
builder = _load_script("split_test_builder", "scripts/build_split_manifest.py")
DEV_PACK = ROOT / "benchmark/taskpacks/development.json"


@pytest.fixture(scope="module")
def committed():
    manifest, error = sm.load_json(sm.MANIFEST)
    assert error is None, error
    return manifest


@pytest.fixture
def manifest(committed):
    return copy.deepcopy(committed)


def _tamper_error(manifest):
    summary, error = sm.check_invariants(manifest)
    assert summary is None
    return error


def test_committed_manifest_is_current_and_valid(committed):
    assert builder.main(["--check"]) == 0
    summary, error = sm.validate_manifest(committed)
    assert error is None, error
    assert summary["status"] == "proposed_not_frozen"
    assert committed["approval"]["approved"] is False
    assert "No method results exist" in committed["results_state_at_proposal"]


def test_starting_tasks_and_their_families_are_development(committed):
    for task in ("add", "log_softmax", "matmul"):
        assert committed["pack_tasks"]["development"][task]["split"] == "development"
    for family in ("elementwise", "normalization", "matrix_multiplication"):
        assert committed["family_splits"][family] == "development"


def test_close_variant_families_share_a_split(committed):
    splits = committed["family_splits"]
    assert splits["cross_entropy"] == splits["normalization"]
    assert splits["activation"] == splits["elementwise"]
    assert splits["indexed_gather"] == splits["cache_update"] == splits["indexed_reduction"]


def test_families_are_disjoint_and_every_pack_task_assigned_once(committed):
    seen = {}
    for split in sm.SPLITS:
        for family in committed["splits"][split]["families"]:
            assert family not in seen
            seen[family] = split
    dev = core.load_pack(DEV_PACK)
    assert set(seen) == {task["family"] for task in dev["tasks"]}
    listed = [t for split in sm.SPLITS for t in committed["splits"][split]["pack_tasks"]]
    assert sorted(listed) == sorted(task["id"] for task in dev["tasks"])
    assert all(committed["splits"][s]["pack_tasks"] for s in sm.SPLITS)
    for pack in committed["packs"]:
        loaded = core.load_pack(ROOT / pack["path"])
        assert sorted(committed["pack_tasks"][pack["name"]]) == sorted(t["id"] for t in loaded["tasks"])


def test_pinned_hashes_match_task_fingerprints(committed):
    for pack in committed["packs"]:
        for task in core.load_pack(ROOT / pack["path"])["tasks"]:
            row = committed["pack_tasks"][pack["name"]][task["id"]]
            fingerprints = core.task_fingerprints(task)
            assert row["task_definition_sha256"] == fingerprints["task_definition_sha256"]
            assert row["reference_sha256"] == fingerprints["reference_sha256"]


def test_every_legacy_operator_assigned_once_and_aliases_follow_canonical_task(committed):
    total = 0
    for dataset in committed["legacy_datasets"]:
        names = json.loads((ROOT / dataset["path"]).read_text())
        total += len(names)
        for name in names:
            assert f"{dataset['prefix']}/{name}" in committed["legacy_operators"]
    assert total == len(committed["legacy_operators"]) == 164
    dev = json.loads(DEV_PACK.read_text())
    for legacy, canonical in dev["legacy_to_canonical_task"].items():
        row = committed["legacy_operators"][legacy]
        assert row["canonical_task"] == canonical
        assert row["split"] == committed["pack_tasks"]["development"][canonical]["split"]
    for name in ("standard/flash_decode2_llama", "standard/flash_decode2_phi"):
        assert committed["legacy_operators"][name]["canonical_task"] == "flash_decode2"


def test_assignment_follows_recorded_rule(committed):
    clusters = {c["id"]: c for c in committed["clusters"]}
    assert clusters["attention"]["rule_step"] == "2_shared_core_with_development"
    for cid, row in clusters.items():
        if row["split"] == "final_heldout":
            for link in committed["links"]:
                if cid in link["clusters"] and link["kind"] == "shared_core":
                    other = next(c for c in link["clusters"] if c != cid)
                    assert clusters[other]["split"] != "development"


def test_assign_splits_toy_rule():
    links = [{"clusters": ["d", "x"], "kind": "shared_core"},
             {"clusters": ["p", "q"], "kind": "shared_core"},
             {"clusters": ["r", "d"], "kind": "shared_minor"}]
    counts = {"d": 2, "x": 1, "p": 1, "q": 0, "r": 1, "l": 0}
    legacy = {"d": 3, "x": 2, "p": 1, "q": 4, "r": 1, "l": 2}
    first, error = sm.assign_splits(list(counts), links, development=["d"], seed="s",
                                    pack_task_counts=counts, legacy_counts=legacy)
    assert error is None
    again, _ = sm.assign_splits(list(counts), links, development=["d"], seed="s",
                                pack_task_counts=counts, legacy_counts=legacy)
    assert first == again
    assert first["d"]["split"] == "development"
    assert first["x"]["split"] == "selection_validation"
    assert first["r"]["split"] != "development"  # shared_minor does not block
    assert first["p"]["split"] == first["q"]["split"]  # components move together
    assert first["l"]["rule_step"] == "4b_balanced_legacy_operators"
    _, error = sm.assign_splits(["a"], [], development=["zzz"], seed="s",
                                pack_task_counts={"a": 1}, legacy_counts={"a": 0})
    assert "unknown development" in error


@pytest.mark.parametrize("mutate,needle", [
    (lambda m: m["family_splits"].__setitem__("indexed_gather", "development"), "split disagrees"),
    (lambda m: m["pack_tasks"]["development"]["embedding"].__setitem__("split", "development"),
     "split disagrees"),
    (lambda m: m["splits"]["development"]["families"].append("indexed_gather"), "is in"),
    (lambda m: m["splits"]["final_heldout"]["pack_tasks"].append("add"), "exactly one split"),
    (lambda m: m["legacy_operators"]["standard/iv_dependent_matmul"].__setitem__(
        "cluster", "attention"), "split"),
    (lambda m: next(c for c in m["clusters"] if c["id"] == "indexed_row_movement").__setitem__(
        "split", "selection_validation"), "split disagrees"),
    (lambda m: m["rule"].__setitem__("seed", "a different seed"), None),
])
def test_tampered_manifest_is_rejected(manifest, mutate, needle):
    mutate(manifest)
    summary, error = sm.validate_manifest(manifest)
    assert summary is None and error
    if needle:
        assert needle in error


def _move_cluster(manifest, cid, split):
    """Move one cluster and every derived field consistently (only the rule can object)."""
    cluster = next(c for c in manifest["clusters"] if c["id"] == cid)
    cluster["split"] = split
    for rows in manifest["pack_tasks"].values():
        for row in rows.values():
            if row["cluster"] == cid:
                row["split"] = split
    for row in manifest["legacy_operators"].values():
        if row["cluster"] == cid:
            row["split"] = split
    for family in cluster["pack_families"]:
        manifest["family_splits"][family] = split
    for name in sm.SPLITS:
        members = [c for c in manifest["clusters"] if c["split"] == name]
        manifest["splits"][name].update({
            "clusters": [c["id"] for c in members],
            "families": sorted(f for c in members for f in c["pack_families"]),
            "pack_tasks": sorted(t for c in members for t in c["pack_tasks"]),
            "legacy_only_clusters": [c["id"] for c in members if c["legacy_only"]],
            "legacy_operator_count": sum(c["legacy_operator_count"] for c in members),
        })


def test_moving_every_member_consistently_still_violates_rule(manifest):
    _move_cluster(manifest, "quantization", "final_heldout")
    assert _tamper_error(manifest) == "recorded assignment does not follow the recorded rule"


def test_split_lists_must_match_cluster_assignment(committed):
    """Finding: check_invariants itself (not only the rebuild) must catch split lists
    that disagree with each cluster's recorded split."""
    for key, value in (("families", "indexed_gather"), ("clusters", "indexed_row_movement")):
        tampered = copy.deepcopy(committed)
        tampered["splits"]["final_heldout"][key].remove(value)
        target = "selection_validation" if key == "families" else "development"
        tampered["splits"][target][key] = sorted(tampered["splits"][target][key] + [value])
        error = _tamper_error(tampered)
        assert f"splits.final_heldout.{key} disagrees with the cluster assignment" in error
    tampered = copy.deepcopy(committed)
    tampered["splits"]["final_heldout"]["families"].remove("indexed_gather")
    tampered["splits"]["selection_validation"]["families"].append("indexed_gather")
    tampered["splits"]["final_heldout"]["clusters"].remove("indexed_row_movement")
    tampered["splits"]["development"]["clusters"].append("indexed_row_movement")
    assert "disagrees with the cluster assignment" in _tamper_error(tampered)
    tampered = copy.deepcopy(committed)
    tampered["splits"]["selection_validation"]["legacy_only_clusters"].pop()
    assert "legacy_only_clusters disagrees" in _tamper_error(tampered)
    tampered = copy.deepcopy(committed)
    tampered["splits"]["final_heldout"]["legacy_operator_count"] += 1
    assert "legacy_operator_count disagrees" in _tamper_error(tampered)
    loaded, error = sm.load_manifest(validate=False)
    assert error is None
    loaded["splits"]["final_heldout"]["families"].remove("indexed_gather")
    assert "disagrees with the cluster assignment" in _tamper_error(loaded)


def test_starting_task_outside_development_is_rejected(manifest):
    manifest["rule"]["starting_tasks"] = ["add", "embedding"]
    assert "starting task embedding must be development" in _tamper_error(manifest)


def test_stale_hash_is_rejected(manifest):
    manifest["pack_tasks"]["development"]["embedding"]["task_definition_sha256"] = "0" * 64
    summary, error = sm.validate_manifest(manifest)
    assert summary is None and "stale" in error


def test_builder_rejects_overlapping_or_incomplete_taxonomy(tmp_path):
    taxonomy = json.loads(sm.TAXONOMY.read_text())
    broken = copy.deepcopy(taxonomy)
    broken["clusters"][0]["pack_families"].append("optimizer")
    path = tmp_path / "taxonomy.json"
    path.write_text(json.dumps(broken))
    manifest, error = sm.build_manifest(path)
    assert manifest is None and "more than one cluster" in error
    broken = copy.deepcopy(taxonomy)
    broken["clusters"][0]["legacy_operators"].remove("standard/add")
    path.write_text(json.dumps(broken))
    manifest, error = sm.build_manifest(path)
    assert manifest is None and "standard/add is in no cluster" in error
    broken = copy.deepcopy(taxonomy)
    broken["status"] = "frozen"
    path.write_text(json.dumps(broken))
    manifest, error = sm.build_manifest(path)
    assert manifest is None and "approval" in error
    path.write_text('{"a": 1, "a": 2}')
    value, error = sm.load_json(path)
    assert value is None and "duplicate" in error


def test_check_task_ids(committed):
    ok, error = sm.check_task_ids(committed, ["add", "matmul"], "development")
    assert error is None and ok["task_splits"] == {"add": "development", "matmul": "development"}
    ok, error = sm.check_task_ids(committed, ["token_attn_llama2"], "selection")
    assert error is None
    for purpose in ("development", "selection", "development_and_selection"):
        refused, error = sm.check_task_ids(committed, ["add", "embedding"], purpose)
        assert refused is None and "embedding is final_heldout" in error
    refused, error = sm.check_task_ids(committed, ["token_attn_llama2"], "development")
    assert refused is None and "selection_validation" in error
    refused, error = sm.check_task_ids(committed, ["embedding"], "final_evaluation")
    assert refused is None and "frozen" in error
    refused, error = sm.check_task_ids(committed, ["not_a_task"], "development")
    assert refused is None and "not in pack" in error
    refused, error = sm.check_task_ids(committed, ["add"], "tuning")
    assert refused is None and "unknown purpose" in error


def _plan(**kwargs):
    return planner.build_plan(DEV_PACK, model="placeholder-model", **kwargs)


def test_default_pilot_plan_is_allowed(committed):
    report, error = sm.check_plan(committed, _plan())
    assert error is None, error
    assert report["jobs_by_split"] == {"development": 27}
    assert any("segmented_sum" in w for w in report["partition_warnings"])
    refused, error = sm.check_plan(committed, _plan(), strict_partitions=True)
    assert refused is None and "segmented_sum" in error


def test_plan_scheduling_final_task_is_refused(committed):
    refused, error = sm.check_plan(committed, _plan(operators=["add", "embedding"]))
    assert refused is None and "schedules final_heldout task embedding" in error


def test_plan_must_label_selection_families_as_selection(committed):
    refused, error = sm.check_plan(committed, _plan(operators=["token_attn_llama2"]))
    assert refused is None and "manifest says selection_validation" in error
    selection = committed["splits"]["selection_validation"]["families"]
    report, error = sm.check_plan(committed, _plan(operators=["add", "token_attn_llama2"],
                                                   validation_families=selection))
    assert error is None, error
    assert report["jobs_by_split"] == {"development": 9, "selection_validation": 9}
    refused, error = sm.check_plan(committed, _plan(operators=["add"], validation_families=selection),
                                   purpose="selection")
    assert refused is None and "for selection" in error


def test_plan_for_unpinned_pack_is_refused(committed):
    plan = _plan()
    plan["pack_sha256"] = "f" * 64
    refused, error = sm.check_plan(committed, plan)
    assert refused is None and "matches no pack" in error
    refused, error = sm.check_plan(committed, _plan(), purpose="final_evaluation")
    assert refused is None


def test_admission_gaps_name_final_requirements(committed):
    inventory = json.loads((ROOT / "benchmark/taskpacks/admission.json").read_text())
    report, error = sm.admission_gaps(committed, inventory)
    assert error is None
    for task_id in committed["splits"]["final_heldout"]["pack_tasks"]:
        row = report["packs"]["development"][task_id]
        assert row["tracked"] and "final_evaluation_ready" in row["missing_before_use"]
    for cid, row in report["legacy_only_clusters"].items():
        assert row["missing_before_use"][0].startswith("canonical")


def test_cli_exit_codes(tmp_path, capsys):
    assert split_cli.main(["validate"]) == 0
    assert split_cli.main(["check-tasks", "--purpose", "development", "--tasks", "add"]) == 0
    assert split_cli.main(["check-tasks", "--purpose", "development_and_selection",
                           "--tasks", "segmented_sum"]) == 1
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(_plan(operators=["embedding"])))
    assert split_cli.main(["check-plan", "--plan", str(plan_path)]) == 1
    plan_path.write_text(json.dumps(_plan()))
    out = tmp_path / "check.json"
    assert split_cli.main(["--output", str(out), "check-plan", "--plan", str(plan_path)]) == 0
    assert json.loads(out.read_text())["jobs_by_split"] == {"development": 27}
    assert split_cli.main(["admission-gaps"]) == 0
    assert "proposed_not_frozen" in capsys.readouterr().err


def test_pointwise_kernels_are_not_held_out_as_separate_families(committed):
    """Finding: adam_update and rotary meet elementwise_map's pointwise merge
    criterion, so they must be development variants, not unseen-family transfer."""
    clusters = {c["id"]: c for c in committed["clusters"]}
    pointwise = [cid for cid, c in clusters.items() if c["dominant_computation"] == "pointwise"]
    assert pointwise == ["elementwise_map"]
    assert committed["family_splits"]["optimizer"] == "development"
    assert committed["pack_tasks"]["development"]["adam_update"]["cluster"] == "elementwise_map"
    for name in ("standard/adam_update", "standard/rope_transform", "standard/rotary_emb"):
        assert committed["legacy_operators"][name]["cluster"] == "elementwise_map"
        assert committed["legacy_operators"][name]["split"] == "development"
    for cid, row in clusters.items():
        if row["split"] == "final_heldout":
            assert row["dominant_computation"] not in {
                clusters[d]["dominant_computation"] for d in committed["splits"]["development"]["clusters"]}


def _write_taxonomy(tmp_path, taxonomy):
    path = tmp_path / "taxonomy.json"
    path.write_text(json.dumps(taxonomy))
    return path


def test_builder_enforces_one_overlap_criterion(tmp_path):
    taxonomy = json.loads(sm.TAXONOMY.read_text())
    clusters = {c["id"]: c for c in taxonomy["clusters"]}
    # A second pointwise cluster (the old separate optimizer family) is refused.
    broken = copy.deepcopy(taxonomy)
    em = next(c for c in broken["clusters"] if c["id"] == "elementwise_map")
    em["pack_families"].remove("optimizer")
    em["legacy_operators"].remove("standard/adam_update")
    broken["clusters"].append({"id": "optimizer", "title": "t", "dominant_computation": "pointwise",
                               "pack_families": ["optimizer"],
                               "legacy_operators": ["standard/adam_update"], "merge_rationale": "r"})
    manifest, error = sm.build_manifest(_write_taxonomy(tmp_path, broken))
    assert manifest is None and "more than one pointwise cluster" in error
    # A same-class link cannot be downgraded to shared_minor (D3 needs a class change).
    broken = copy.deepcopy(taxonomy)
    for link in broken["links"]:
        if set(link["clusters"]) == {"quantization", "softmax_normalization"}:
            link["kind"] = "shared_minor"
    manifest, error = sm.build_manifest(_write_taxonomy(tmp_path, broken))
    assert manifest is None and "joins two in_tile_reduction clusters" in error
    # Dropping the blocking link entirely is refused too.
    broken["links"] = [l for l in broken["links"]
                       if set(l["clusters"]) != {"quantization", "softmax_normalization"}]
    manifest, error = sm.build_manifest(_write_taxonomy(tmp_path, broken))
    assert manifest is None and "quantization shares class in_tile_reduction" in error
    # Reclassifying segmented_sum's cluster as an in-tile reduction forces a core link.
    broken = copy.deepcopy(taxonomy)
    next(c for c in broken["clusters"] if c["id"] == "indexed_row_movement")[
        "dominant_computation"] = "in_tile_reduction"
    manifest, error = sm.build_manifest(_write_taxonomy(tmp_path, broken))
    assert manifest is None and "indexed_row_movement" in error
    broken = copy.deepcopy(taxonomy)
    del broken["computation_classes"]["counter_rng"]
    manifest, error = sm.build_manifest(_write_taxonomy(tmp_path, broken))
    assert manifest is None and "computation_classes" in error
    assert clusters["indexed_row_movement"]["dominant_computation"] == "index_addressed_movement"


def test_segmented_sum_reduction_is_reviewed_explicitly(committed):
    """Finding: segmented_sum's summation must be linked and classified against
    both reduction clusters under the same standard as quantization (D3)."""
    links = {frozenset(l["clusters"]): l for l in committed["links"]}
    for other in ("reduction", "softmax_normalization"):
        link = links[frozenset({"indexed_row_movement", other})]
        assert link["kind"] == "shared_minor"
        assert "segmented_sum" in link["evidence"] and "D3" in link["rationale"]
    assert links[frozenset({"quantization", "softmax_normalization"})]["kind"] == "shared_core"


def test_plan_jobs_need_fingerprints_and_the_pinned_pack(committed):
    """Finding: per-job fingerprints were optional and job pack_sha256 was unread."""
    plan = _plan(operators=["add"])
    for job in plan["jobs"]:
        del job["task_definition_sha256"], job["reference_sha256"]
    refused, error = sm.check_plan(committed, plan)
    assert refused is None
    assert "missing task_definition_sha256" in error and "missing reference_sha256" in error
    plan = _plan(operators=["add"])
    for job in plan["jobs"]:
        job["pack_sha256"] = "0" * 64
    refused, error = sm.check_plan(committed, plan)
    assert refused is None and "differs from the plan's pinned pack" in error
    plan = _plan(operators=["add"])
    del plan["jobs"][0]["pack_sha256"]
    refused, error = sm.check_plan(committed, plan)
    assert refused is None and "job 0: pack_sha256 None" in error
    plan = _plan(operators=["add"])
    plan["jobs"][0]["reference_sha256"] = "1" * 64
    refused, error = sm.check_plan(committed, plan)
    assert refused is None and "reference_sha256 differs" in error


def test_every_partition_label_is_checked(committed):
    """Finding: strict mode only looked at development/selection_validation labels."""
    plan = _plan(operators=["add"])
    plan["partitions"]["tuning"] = {"task_ids": ["embedding"]}
    plan["partitions"]["development"]["task_ids"] = ["add"]
    plan["partitions"]["selection_validation"]["task_ids"] = []
    report, error = sm.check_plan(committed, plan)
    assert error is None
    assert any("unknown partition label 'tuning'" in w for w in report["partition_warnings"])
    assert any("labels embedding tuning, manifest says final_heldout" in w
               for w in report["partition_warnings"])
    refused, error = sm.check_plan(committed, plan, strict_partitions=True)
    assert refused is None and "embedding" in error and "tuning" in error
    plan["partitions"]["tuning"] = {"task_ids": "embedding"}
    refused, error = sm.check_plan(committed, plan)
    assert refused is None and "task_ids must be a list" in error
    clean = _plan(operators=["add"], validation_families=committed["splits"]["selection_validation"]["families"])
    clean["partitions"]["development"]["task_ids"] = ["add"]
    clean["partitions"]["selection_validation"]["task_ids"] = ["token_attn_llama2"]
    report, error = sm.check_plan(committed, clean, strict_partitions=True)
    assert error is None and report["partition_warnings"] == []
