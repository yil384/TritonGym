"""Test orchestration with fakes; these tests do not claim GPU execution."""
import copy
import json

import pytest

from benchmark.taskpacks import gpu_validate as gate
from benchmark.taskpacks.core import DEFAULT_PACK, PackError, load_pack


def one_task_pack(tmp_path):
    pack = copy.deepcopy(load_pack())
    pack["tasks"] = pack["tasks"][:1]
    path = tmp_path / "pack.json"
    path.write_text(json.dumps(pack))
    return path


def test_no_cuda_writes_blocked_report_without_running_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "_environment", lambda: {"cuda_available": False})
    monkeypatch.setattr(gate.core, "check_candidate", lambda *a, **k: pytest.fail("must not fall back to CPU"))
    output = tmp_path / "gpu.json"
    report = gate.validate_gpu(DEFAULT_PACK, output=output, reference_only=True)
    assert report["status"] == "blocked_no_cuda"
    assert not report["all_gpu_correct"] and not report["leaderboard_ready"]
    assert json.loads(output.read_text())["tasks"] == []


def test_reference_smoke_does_not_claim_oracle_or_performance(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "_environment", lambda: {"cuda_available": True, "gpu": "fake"})
    monkeypatch.setattr(gate.core, "check_candidate", lambda *a, **k: {"all_correct": True})
    report = gate.validate_gpu(one_task_pack(tmp_path), output=tmp_path / "r.json", reference_only=True)
    assert report["all_gpu_correct"]
    assert report["tasks"][0]["status"] == "reference_only_passed"
    assert "oracle_correctness" in report["pending_qualification"]
    assert not report["leaderboard_ready"] and report["timing_status"] == "not_measured"


def test_missing_oracle_fails_and_checkpoint_is_retained(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "_environment", lambda: {"cuda_available": True, "gpu": "fake"})
    monkeypatch.setattr(gate.core, "check_candidate", lambda *a, **k: {"all_correct": True})
    output = tmp_path / "r.json"
    report = gate.validate_gpu(one_task_pack(tmp_path), output=output, oracle_dir=tmp_path)
    assert not report["all_gpu_correct"]
    assert report["tasks"][0]["status"] == "missing_oracle"
    assert json.loads(output.read_text())["status"] == "failed"


def test_resume_reuses_only_matching_successful_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "_environment", lambda: {"cuda_available": True, "gpu": "fake"})
    calls = []
    def check(*a, **k):
        calls.append(a)
        return {"all_correct": True}
    monkeypatch.setattr(gate.core, "check_candidate", check)
    pack_path = one_task_pack(tmp_path)
    output = tmp_path / "r.json"
    source = tmp_path / "add.py"
    source.write_text("def triton_add(a,b): return a+b\n")
    gate.validate_gpu(pack_path, output=output, oracle_dir=tmp_path)
    assert len(calls) == 2
    gate.validate_gpu(pack_path, output=output, oracle_dir=tmp_path, resume=True)
    assert len(calls) == 2
    source.write_text("def triton_add(a,b): return b+a\n")
    gate.validate_gpu(pack_path, output=output, oracle_dir=tmp_path, resume=True)
    assert len(calls) == 4
    monkeypatch.setattr(gate, "_environment", lambda: {"cuda_available": True, "gpu": "different"})
    with pytest.raises(PackError, match="identity changed"):
        gate.validate_gpu(pack_path, output=output, oracle_dir=tmp_path, resume=True)


def test_no_cuda_resume_preserves_a_successful_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "_environment", lambda: {"cuda_available": True, "gpu": "fake"})
    monkeypatch.setattr(gate.core, "check_candidate", lambda *a, **k: {"all_correct": True})
    path, output = one_task_pack(tmp_path), tmp_path / "r.json"
    gate.validate_gpu(path, output=output, reference_only=True)
    original = output.read_bytes()
    monkeypatch.setattr(gate, "_environment", lambda: {"cuda_available": False})
    with pytest.raises(PackError, match="identity changed"):
        gate.validate_gpu(path, output=output, reference_only=True, resume=True)
    assert output.read_bytes() == original


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), float("-inf")])
def test_invalid_timeout_cannot_reuse_or_overwrite_checkpoint(tmp_path, monkeypatch, timeout):
    monkeypatch.setattr(gate, "_environment", lambda: {"cuda_available": True, "gpu": "fake"})
    monkeypatch.setattr(gate.core, "check_candidate", lambda *a, **k: {"all_correct": True})
    path, output = one_task_pack(tmp_path), tmp_path / "r.json"
    gate.validate_gpu(path, output=output, reference_only=True, timeout=120)
    original = output.read_bytes()
    monkeypatch.setattr(gate.core, "check_candidate", lambda *a, **k: pytest.fail("invalid timeout must not run checks"))
    with pytest.raises(PackError, match="timeout must be finite and positive"):
        gate.validate_gpu(path, output=output, reference_only=True, resume=True, timeout=timeout)
    assert output.read_bytes() == original


def test_changed_timeout_cannot_reuse_or_overwrite_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "_environment", lambda: {"cuda_available": True, "gpu": "fake"})
    monkeypatch.setattr(gate.core, "check_candidate", lambda *a, **k: {"all_correct": True})
    path, output = one_task_pack(tmp_path), tmp_path / "r.json"
    report = gate.validate_gpu(path, output=output, reference_only=True, timeout=120)
    assert report["identity"]["timeout"] == 120
    original = output.read_bytes()
    monkeypatch.setattr(gate.core, "check_candidate", lambda *a, **k: pytest.fail("changed timeout must not reuse or run checks"))
    with pytest.raises(PackError, match="identity changed"):
        gate.validate_gpu(path, output=output, reference_only=True, resume=True, timeout=60)
    assert output.read_bytes() == original
