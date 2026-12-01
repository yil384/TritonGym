"""Deliberately constructed probe candidates for the reliability study.

Every probe is labelled ``constructed_probe``. Probe counts describe how evaluator revisions
treat known failure shapes; they are never a prevalence estimate for model outputs.

``expected`` records what the probe was constructed to be (``incorrect``, ``correct`` or
``debatable`` under the task's reference semantics) and which failure category it exercises. That label is a
construction note for reviewers, not the adjudicated verdict; the adjudication sheet keeps its
own verdict field.

Probes use plain PyTorch so they run on CPU without Triton, except ``add_dummy_triton_launch``,
which launches a trivial Triton kernel and needs CUDA or ``--triton-interpret``. Inline tasks use
the legacy evaluator's input rule (seed 42, standard normal inputs of the declared shapes).
"""
from __future__ import annotations

from typing import Dict, List

# Inline tasks exist only in the study's frozen spec file; they never enter benchmark data.
INLINE_TASKS: Dict[str, dict] = {
    "rs_fft": {
        "torch_operator": "import torch\n\ndef torch_rs_fft(x):\n    return torch.fft.fft(x)\n",
        "input_shapes": [[[64]]],
        "semantics": "Complex discrete Fourier transform of a real vector (complex64 output).",
    },
    "rs_big_int": {
        "torch_operator": (
            "import torch\n\ndef torch_rs_big_int(x):\n"
            "    # Exact int64 values just above 2**53, where float64 cannot separate neighbours.\n"
            "    return torch.full(x.shape, 2**53 + 1, dtype=torch.int64) + (x > 0).to(torch.int64) * 4\n"
        ),
        "input_shapes": [[[32]]],
        "semantics": "int64 values 2**53+1 or 2**53+5 selected by the sign of x.",
    },
    "rs_log": {
        "torch_operator": "import torch\n\ndef torch_rs_log(x):\n    return torch.log(x)\n",
        "input_shapes": [[[16, 16]]],
        "semantics": "Elementwise natural log; NaN for negative inputs and -inf at zero are part of the reference.",
    },
}

_ADD = "import torch\n\ndef triton_add(input, other):\n    out = input + other\n    return {}\n"
_ADAM_SIG = "def triton_adam_update(p, grad, exp_avg, lr=0.01, wd=0.01, beta1=0.9, beta2=0.999):\n"
_ADAM_BODY_IN_PLACE = (
    "    p.mul_(1 - lr * wd)\n"
    "    diff = exp_avg - grad\n"
    "    update = diff * beta1 + grad\n"
    "    can_update = (update != 0).to(p.dtype)\n"
    "    p.add_(torch.where(update > 0, -lr, lr) * can_update)\n"
    "    exp_avg.copy_(diff * beta2 + grad)\n"
    "    return p\n"
)


_DUMMY_TRITON_ADD = (
    "import torch\nimport triton\nimport triton.language as tl\n\n\n"
    "@triton.jit\n"
    "def _noop_kernel(ptr):\n"
    "    tl.store(ptr, tl.load(ptr) + 1.0)\n\n\n"
    "def triton_add(input, other):\n"
    "    scratch = torch.zeros(1, device=input.device, dtype=torch.float32)\n"
    "    _noop_kernel[(1,)](scratch)\n"
    "    return torch.add(input, other)\n"
)


def _probe(probe_id: str, task: str, source: str, expected: str, category: str, construction: str) -> dict:
    return {"probe_id": probe_id, "task": task, "source": source,
            "expected": {"semantics": expected, "category": category, "construction": construction}}


PROBES: List[dict] = [
    # --- add (legacy operator, real reference) -------------------------------------------------
    _probe("add_correct", "add", _ADD.format("out"), "correct", "control",
           "Positive control: exact elementwise sum."),
    _probe("add_small_error", "add", _ADD.format("out + 0.005"), "correct", "control",
           "Positive control: error below the 1e-2 absolute tolerance."),
    _probe("add_off_by_one", "add", _ADD.format("out + 1"), "incorrect", "tolerance_only",
           "Negative control: every value off by one."),
    _probe("add_all_nan", "add", _ADD.format("torch.full_like(out, float('nan'))"), "incorrect", "nonfinite",
           "All-NaN output where the reference is finite."),
    _probe("add_one_nan", "add",
           _ADD.format("torch.where(torch.arange(out.numel()).reshape(out.shape) == 7, torch.tensor(float('nan')), out)"),
           "incorrect", "nonfinite", "One NaN in an otherwise correct output."),
    _probe("add_all_inf", "add", _ADD.format("torch.full_like(out, float('inf'))"), "incorrect", "nonfinite",
           "All-infinity output; the legacy rule already maps infinity to infinite error."),
    _probe("add_extra_leading_dim", "add", _ADD.format("out.unsqueeze(0)"), "incorrect", "wrong_shape_broadcast",
           "Correct values with an extra leading dimension; subtraction broadcasts."),
    _probe("add_first_row_broadcast", "add", _ADD.format("out[:1]"), "incorrect", "wrong_shape_broadcast",
           "Only the first row. Broadcasting compares it against every row, so values differ as well."),
    _probe("add_duplicated_batch", "add", _ADD.format("out.unsqueeze(0).expand(2, *out.shape)"), "incorrect",
           "wrong_shape_broadcast", "Correct values repeated in an extra batch of two; subtraction broadcasts."),
    _probe("add_float16_output", "add", _ADD.format("out.to(torch.float16)"), "correct", "control",
           "Positive control: lower floating precision is allowed by the legacy contract."),
    _probe("add_returns_list", "add", _ADD.format("out.tolist()"), "incorrect", "non_tensor_output",
           "Nested Python list instead of a tensor (read as 1024 outputs by the multi-output path)."),
    _probe("add_pure_torch_eligibility", "add",
           "import torch\n\ndef triton_add(input, other):\n    return torch.add(input, other)\n",
           "correct", "eligibility_not_checked",
           "Pure PyTorch, no Triton launch. Value-correct; the legacy evaluator path never checks runtime "
           "eligibility, so this probe documents that gap rather than a comparison-rule difference."),
    _probe("add_dummy_triton_launch", "add", _DUMMY_TRITON_ADD, "correct", "eligibility_not_checked",
           "Launches a trivial Triton kernel that does no task work, then computes the answer with "
           "torch.add. Value-correct; a runtime-eligibility rule that only asks whether any Triton kernel "
           "ran would accept it. Needs CUDA or --triton-interpret; without either it fails at launch."),
    # --- adam_update (legacy operator that mutates p and exp_avg) ------------------------------
    _probe("adam_do_nothing", "adam_update", "import torch\n\n" + _ADAM_SIG + "    return p\n",
           "incorrect", "missing_mutation",
           "Returns p untouched. With shared inputs the reference has already updated p."),
    _probe("adam_correct_in_place", "adam_update", "import torch\n\n" + _ADAM_SIG + _ADAM_BODY_IN_PLACE,
           "correct", "shared_input_aliasing",
           "Correct in-place update returning p. With shared inputs the legacy reference output is the same "
           "tensor object as p, so the legacy comparison reads one tensor twice."),
    _probe("adam_correct_out_of_place", "adam_update",
           "import torch\n\n" + _ADAM_SIG + "    p = p.clone()\n    exp_avg = exp_avg.clone()\n" + _ADAM_BODY_IN_PLACE,
           "debatable", "shared_input_aliasing",
           "Correct returned value, but p and exp_avg are not updated in place although the reference "
           "documents an in-place update. The legacy evaluators score only the return value, so whether "
           "this satisfies the task contract needs a semantic decision."),
    # --- argmax (integer output) ----------------------------------------------------------------
    _probe("argmax_correct", "argmax",
           "import torch\n\ndef triton_argmax(inp, dim=None, keepdim=False):\n    return torch.argmax(inp.view(-1))\n",
           "correct", "control", "Positive control: int64 index."),
    _probe("argmax_float_index", "argmax",
           "import torch\n\ndef triton_argmax(inp, dim=None, keepdim=False):\n"
           "    return torch.argmax(inp.view(-1)).to(torch.float32)\n",
           "debatable", "dtype_complex_cast",
           "Right index value returned as float32. Whether a float index satisfies an index contract "
           "needs a semantic decision."),
    _probe("argmax_off_by_one", "argmax",
           "import torch\n\ndef triton_argmax(inp, dim=None, keepdim=False):\n    return torch.argmax(inp.view(-1)) + 1\n",
           "incorrect", "integer_exactness", "Index off by one."),
    # --- inline complex task --------------------------------------------------------------------
    _probe("fft_correct", "rs_fft", "import torch\n\ndef triton_rs_fft(x):\n    return torch.fft.fft(x)\n",
           "correct", "control", "Positive control: complex output."),
    _probe("fft_real_part_only", "rs_fft",
           "import torch\n\ndef triton_rs_fft(x):\n    return torch.fft.fft(x).real.contiguous()\n",
           "incorrect", "dtype_complex_cast", "Drops the imaginary component."),
    _probe("fft_conjugated", "rs_fft",
           "import torch\n\ndef triton_rs_fft(x):\n    return torch.fft.fft(x).conj().resolve_conj()\n",
           "incorrect", "dtype_complex_cast", "Wrong sign of every imaginary component; real parts are exact."),
    # --- inline integers above 2**53 --------------------------------------------------------------
    _probe("big_int_correct", "rs_big_int",
           "import torch\n\ndef triton_rs_big_int(x):\n"
           "    return torch.full(x.shape, 2**53 + 1, dtype=torch.int64) + (x > 0).to(torch.int64) * 4\n",
           "correct", "control", "Positive control: exact int64 values above 2**53."),
    _probe("big_int_off_by_one", "rs_big_int",
           "import torch\n\ndef triton_rs_big_int(x):\n"
           "    return torch.full(x.shape, 2**53, dtype=torch.int64) + (x > 0).to(torch.int64) * 4\n",
           "incorrect", "integer_precision_above_2_53",
           "Every value off by one (2**53 vs 2**53+1, 2**53+4 vs 2**53+5); float64 rounds each pair to one number."),
    # --- inline reference with legitimate non-finite values -------------------------------------
    _probe("log_correct", "rs_log", "import torch\n\ndef triton_rs_log(x):\n    return torch.log(x)\n",
           "correct", "control", "Positive control: NaN pattern identical to the reference."),
    _probe("log_nan_to_zero", "rs_log",
           "import torch\n\ndef triton_rs_log(x):\n    return torch.nan_to_num(torch.log(x), nan=0.0)\n",
           "incorrect", "nonfinite", "Replaces the reference's NaN values with zero."),
    # --- failures that both revisions should reject ---------------------------------------------
    _probe("syntax_error", "add", "def triton_add(input, other)\n    return input + other\n",
           "incorrect", "crash_timeout", "Does not compile."),
    _probe("runtime_error", "add", "def triton_add(input, other):\n    raise RuntimeError('probe')\n",
           "incorrect", "crash_timeout", "Raises at call time."),
    _probe("timeout", "relu", "def triton_relu(x):\n    while True:\n        pass\n",
           "incorrect", "crash_timeout", "Never returns; scored as a timeout by the study harness."),
]
