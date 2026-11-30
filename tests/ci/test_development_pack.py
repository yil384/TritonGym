"""Composition and migration checks for the public development collection."""
import json
from pathlib import Path

import pytest

from benchmark.taskpacks.core import REPO_ROOT, load_pack, materialize_case, load_reference, validate_pack
from scripts import build_development_pack
from scripts.build_development_pack import build


def test_committed_pack_matches_source_contracts():
    path = REPO_ROOT / "benchmark/taskpacks/development.json"
    assert json.loads(path.read_text()) == build()
    pack = load_pack(path)
    assert len(pack["tasks"]) == 20
    assert sum(len(task["cases"]) for task in pack["tasks"]) == 80
    assert len({task["id"] for task in pack["tasks"]}) == 20
    assert all(task["family"] for task in pack["tasks"])


def test_every_nondeterministic_legacy_source_has_an_explicit_successor():
    mapping = build()["legacy_to_canonical_task"]
    names = ["cache_transform", "copy_kv_to_blocked_cache", "cross_entropy_loss", "embedding",
             "fast_ce_loss", "flash_decode2_llama", "flash_decode2_phi", "iv_dependent_matmul",
             "multinomial_sampling", "quantize_kv_transform", "token_attn_llama2"]
    assert all(f"standard/{name}" in mapping for name in names)
    assert "ood/blocksparse_matmul" in mapping
    assert mapping["standard/flash_decode2_llama"] == mapping["standard/flash_decode2_phi"]
    assert mapping["standard/iv_dependent_matmul"] == "matmul"
    assert mapping["standard/fill_kv_cache"] == mapping["standard/copy_kv_to_blocked_cache"]


def test_close_variants_share_families():
    tasks = {task["id"]: task for task in build()["tasks"]}
    for a, b in [("matmul", "blocksparse_matmul"), ("cross_entropy_loss", "fast_ce_loss"),
                 ("log_softmax", "masked_softmax"), ("token_attn_llama2", "flash_decode2"),
                 ("dequantize_rowwise", "quantize_kv_transform")]:
        assert tasks[a]["family"] == tasks[b]["family"]


def test_all_development_references_are_healthy():
    report = validate_pack(load_pack(REPO_ROOT / "benchmark/taskpacks/development.json"))
    assert report["all_healthy"], report
    assert report["task_count"] == 20 and report["case_count"] == 80
    assert report["oracle_validation"] == "not_run"


@pytest.mark.parametrize("filename", build_development_pack.SOURCES)
@pytest.mark.parametrize("use_symlink", [False, True])
def test_cli_rejects_source_output_without_changing_sources(tmp_path, monkeypatch, capsys,
                                                          filename, use_symlink):
    originals = {name: (build_development_pack.PACKS / name).read_bytes()
                 for name in build_development_pack.SOURCES}
    for name, content in originals.items():
        (tmp_path / name).write_bytes(content)
    monkeypatch.setattr(build_development_pack, "PACKS", tmp_path)
    output = tmp_path / filename
    if use_symlink:
        alias = tmp_path / "output.json"
        alias.symlink_to(output)
        output = alias
    with pytest.raises(SystemExit) as exc:
        build_development_pack.main(["--output", str(output)])
    assert exc.value.code == 2
    assert "output must not overwrite a source fragment" in capsys.readouterr().err
    assert all((tmp_path / name).read_bytes() == content
               for name, content in originals.items())
