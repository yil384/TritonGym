"""CPU regression for losing an imaginary component in the legacy verifier.

Exercise the agent-facing evaluator factory, without replacing its correctness
rule. A complex result with the right real part and a nonzero imaginary part
must not pass a real-valued addition task.
"""

import pytest
import torch

from benchmark.eval import tools as eval_tools


REFERENCE = "def torch_add(a, b):\n    return a + b\n"
CANDIDATE = """import torch

def triton_add(a, b):
    result = a + b
    return {expression}
"""


@pytest.fixture
def add_evaluator(monkeypatch):
    # Keep this verifier regression independent of GPU availability and of
    # benchmark.json's shapes; the actual factory and verifier stay in use.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        eval_tools, "_load_spec", lambda op: (REFERENCE, [[[3, 4], [3, 4]]])
    )
    return eval_tools._make_evaluator("add")


@pytest.mark.parametrize(
    "expression, should_pass",
    [
        ("result", True),
        ("torch.complex(result, torch.ones_like(result))", False),
    ],
    ids=["correct_real_output", "nonzero_imaginary_output"],
)
def test_legacy_verifier_preserves_imaginary_error(add_evaluator, expression, should_pass):
    source = CANDIDATE.format(expression=expression)
    result = add_evaluator.evaluate_code(source)
    assert result.compile_success, result.metrics
    # A rejected candidate must have actually run; an unrelated import/runtime
    # failure would not demonstrate that the correctness rule caught this bug.
    assert result.runtime_ms is not None, result.metrics
    message = eval_tools.verifier(source, add_evaluator)
    assert (message == "") is should_pass, {
        "verifier_message": message,
        "metrics": result.metrics,
    }
