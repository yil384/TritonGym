"""Reference audit checks: failures stay visible and one process cannot poison another."""
import pytest

from scripts.audit_benchmark_health import first_case, input_elements, probe_reference, run_probe, summarize


def request(source, operator="test"):
    return {"operator": operator, "source": source, "shapes": [[4, 4]], "device": "cpu", "seed": 42, "max_memory_mb": 0}


def test_independent_inputs_and_output_snapshots_for_in_place_reference():
    result = probe_reference(request("def torch_test(x):\n    x.add_(2)\n    return x\n"))
    assert result["status"] == "reference_ok"
    assert result["repeated_outputs_equal"]
    assert result["mutated_arg_indices"] == [0]


def test_internal_randomness_is_not_hidden_by_reseeding():
    result = probe_reference(request("import torch\ndef torch_test(x):\n    return x + torch.rand_like(x)\n"))
    assert result["status"] == "reference_nondeterministic"


def test_nonfinite_outputs_and_weak_zero_cases_have_distinct_statuses():
    nonfinite = probe_reference(request("import torch\ndef torch_test(x):\n    return torch.full_like(x, float('nan'))\n"))
    zero = probe_reference(request("import torch\ndef torch_test(x):\n    return torch.zeros_like(x)\n"))
    assert nonfinite["status"] == "reference_nonfinite"
    assert not nonfinite["zero_output_within_legacy_tolerance"]
    assert zero["status"] == "reference_degenerate"


def test_error_is_not_a_passing_or_missing_row():
    result = probe_reference(request("def torch_test(x):\n    raise ValueError('invalid domain')\n"))
    result.update(dataset="standard", operator="test")
    summary = summarize([result])
    assert summary["operators"] == 1
    assert summary["by_status"] == {"reference_error": 1}
    assert result["phase"] == "execute"


def test_missing_requested_entrypoint_is_explicit():
    result = probe_reference(request("def unrelated(x):\n    return x\n"))
    assert result["phase"] == "entrypoint"


def test_boolean_reference_outputs_are_audited_without_cast_errors():
    result = probe_reference(request("import torch\ndef torch_test(x):\n    return torch.isfinite(x)\n"))
    assert result["status"] == "reference_ok"
    assert result["outputs"][0]["dtype"] == "torch.bool"


def test_shape_normalization_and_size_limit_inputs():
    assert first_case([2, 3]) == [[2, 3]]
    assert first_case([[2, 3], [3, 4]]) == [[2, 3], [3, 4]]
    assert first_case([[[2, 3]], [[3, 4]]]) == [[2, 3]]
    assert input_elements([[2, 3], [3, 4]]) == 18
    with pytest.raises(ValueError, match="invalid input shape"):
        input_elements([[-1, 3]])


def test_timeout_is_reported_and_next_worker_still_runs():
    blocked = run_probe(request("def torch_test(x):\n    while True: pass\n"), timeout=0.1)
    assert blocked["status"] == "timeout"
    good = run_probe(request("def torch_test(x):\n    return x * 2\n"), timeout=20)
    assert good["status"] == "reference_ok"
