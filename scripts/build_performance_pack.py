#!/usr/bin/env python3
"""Compose the public performance pack deterministically; --check detects drift.

Task semantics (reference, entry point, tolerances, observed arguments, family)
are copied from the development pack and pinned by its file hash and per-task
definition hash. Only the public cases differ. Admission status lives in
benchmark/taskpacks/admission.json, never in this hash-identified pack.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.taskpacks import core, performance  # noqa: E402


PACKS = ROOT / "benchmark/taskpacks"
PARENT = "benchmark/taskpacks/development.json"
PROTOCOL_VERSION = "tritongym-2-performance-v1"
TASK_IDS = ("add", "log_softmax", "matmul")
MAX_INPUT_ELEMENTS = performance.SCORER_DEFAULT_MAX_INPUT_ELEMENTS


def _arg(shape, dtype, layout="contiguous"):
    spec = {"shape": list(shape), "dtype": dtype, "distribution": "normal"}
    if layout != "contiguous":
        spec["layout"] = layout
    return spec


def _case(case_id, seed, args, rationale, kwargs=None):
    return {"id": case_id, "seed": seed, "args": args, "kwargs": kwargs or {}}, rationale


# (case, rationale). Every case's total input elements is at most 8,388,608, the
# scorer, session, and profile-config default, so no runner limit must change.
CASES = {
    "add": [
        _case("flat_4m_fp32", 1001, [_arg([4_194_304], "float32")] * 2,
              "Bandwidth-bound baseline: 2 x 4M FP32 elements, power-of-two length."),
        _case("activation_1024x4096_bf16", 1002, [_arg([1024, 4096], "bfloat16")] * 2,
              "LLM residual add: 1024 tokens x 4096 hidden in BF16."),
        _case("activation_512x8192_fp16", 1003, [_arg([512, 8192], "float16")] * 2,
              "LLM residual add: 512 tokens x 8192 hidden in FP16."),
        _case("prime_tail_fp16", 1004, [_arg([4_194_301], "float16")] * 2,
              "Awkward 1-D length; leaves a partial final block for any power-of-two tile."),
        _case("odd_rows_2047x2049_fp32", 1005, [_arg([2047, 2049], "float32")] * 2,
              "Non-power-of-two rows and columns, contiguous."),
        _case("transposed_lhs_2049x2047_fp32", 1006,
              [_arg([2049, 2047], "float32", "transposed"), _arg([2049, 2047], "float32")],
              "Mixed layouts: transposed (noncontiguous) left input, contiguous right input."),
        _case("transposed_both_1531x2731_bf16", 1007,
              [_arg([1531, 2731], "bfloat16", "transposed")] * 2,
              "Both inputs noncontiguous with odd extents; output must keep the logical shape."),
        _case("batched_7x1025x583_fp16", 1008,
              [_arg([7, 1025, 583], "float16", "transposed"), _arg([7, 1025, 583], "float16")],
              "Rank-3 batch with odd inner extents and a transposed last two axes."),
    ],
    "log_softmax": [
        _case("attention_rows_2048x4096_fp16", 2001, [_arg([2048, 4096], "float16")],
              "Attention-score-like rows of length 4096 in FP16."),
        _case("hidden_rows_1024x8192_fp32", 2002, [_arg([1024, 8192], "float32")],
              "Wide FP32 rows (8192), typical LLM hidden width."),
        _case("vocab_slice_512x16384_bf16", 2003, [_arg([512, 16384], "bfloat16")],
              "Widest row the example oracle supports (16384); full LLM vocabularies are excluded."),
        _case("odd_width_2731x3071_fp32", 2004, [_arg([2731, 3071], "float32")],
              "Odd row count and odd, non-power-of-two width."),
        _case("near_limit_width_601x13001_fp16", 2005, [_arg([601, 13001], "float16")],
              "Odd width just above 2^13; a power-of-two tile leaves a large masked tail."),
        _case("many_short_rows_131071x63_fp32", 2006, [_arg([131071, 63], "float32")],
              "Many short odd rows; stresses launch/grid overhead rather than bandwidth per row."),
        _case("column_axis_4096x2047_fp32", 2007, [_arg([4096, 2047], "float32")],
              "Reduction over dim=0 of contiguous storage: strided reduction axis.", {"dim": 0}),
        _case("transposed_storage_dim0_8191x1023_fp16", 2008,
              [_arg([8191, 1023], "float16", "transposed")],
              "Noncontiguous input; dim=0 is contiguous in storage, output stays contiguous.",
              {"dim": 0}),
        _case("middle_axis_32x1999x131_fp32", 2009, [_arg([32, 1999, 131], "float32")],
              "Rank-3 reduction over the middle axis with odd extents.", {"dim": 1}),
        _case("batched_16x255x2049_bf16", 2010, [_arg([16, 255, 2049], "bfloat16")],
              "Rank-3 batch, last-axis reduction with an odd width just above 2^11."),
    ],
    "matmul": [
        _case("square_1024_fp16", 3001, [_arg([1024, 1024], "float16")] * 2,
              "Square FP16 inputs, FP32 accumulation, FP16 output."),
        _case("square_2048_fp16", 3002, [_arg([2048, 2048], "float16")] * 2,
              "Largest square product within the default 8,388,608-element input limit."),
        _case("square_2048_fp32", 3003, [_arg([2048, 2048], "float32")] * 2,
              "FP32 inputs with IEEE FP32 accumulation (TF32 is not allowed by the contract)."),
        _case("square_1536_bf16", 3004, [_arg([1536, 1536], "bfloat16")] * 2,
              "BF16 inputs, a multiple of 512 but not a power of two."),
        _case("linear_512x4096_by_weight_1024x4096_fp16", 3005,
              [_arg([512, 4096], "float16"), _arg([1024, 4096], "float16")],
              "LLM linear layer: activations times an [out, in] weight with transpose_b=True.",
              {"transpose_b": True}),
        _case("decode_m16_k4096_n2032_fp16", 3006,
              [_arg([16, 4096], "float16"), _arg([4096, 2032], "float16")],
              "Decode-like skinny product (M=16); N is not a power of two."),
        _case("k_tail_3000x1100x4000_bf16", 3007,
              [_arg([3000, 1100], "bfloat16"), _arg([1100, 4000], "bfloat16")],
              "K=1100 leaves a partial reduction tile for 32/64/128-wide tiles."),
        _case("odd_strided_1531x1023x2047_fp32", 3008,
              [_arg([1531, 1023], "float32", "transposed"),
               _arg([1023, 2047], "float32", "transposed")],
              "Odd M/K/N with noncontiguous storage for both operands."),
        _case("transpose_flags_2051x1027x1999_fp16", 3009,
              [_arg([1027, 2051], "float16"), _arg([1999, 1027], "float16")],
              "Both transpose flags with odd M/K/N; flags change the mathematical operands.",
              {"transpose_a": True, "transpose_b": True}),
    ],
}

PRECISION_NOTES = {
    "add": {
        "accumulation": "Compute each sum in at least FP32 and cast once to the input dtype.",
        "tolerance_rationale": (
            "atol=rtol=0 is inherited. For FP32 inputs an FP32 add is correctly rounded. For "
            "FP16/BF16 the exact sum of two inputs is representable in FP32 unless the exponent "
            "gap exceeds the spare mantissa bits; then the smaller addend is below half an output "
            "ulp, so a single cast still yields the correctly rounded result. Exact equality "
            "is therefore attainable by a correct kernel."),
    },
    "log_softmax": {
        "accumulation": "Max and sum-of-exponentials in FP32; one cast to the input dtype.",
        "tolerance_rationale": (
            "atol=1e-3, rtol=1e-2 are inherited. Outputs are about -log(width) +/- a few units. "
            "One BF16 ulp is at most 2^-7 (< 1e-2) relative, and one FP16 ulp at most 2^-10, so "
            "a final-rounding difference fits; FP32 reduction-order effects are far smaller."),
    },
    "matmul": {
        "accumulation": "FP32 accumulation (IEEE, not TF32) and one cast to FP16 output.",
        "tolerance_rationale": (
            "atol=1e-3, rtol=1e-2 are inherited. The output standard deviation is sqrt(K) "
            "(64 at K=4096). FP32 reduction-order error is ~1e-4 absolute at K=4096, and a single "
            "FP16 output rounding is at most 2^-11 relative. TF32 inputs (10-bit mantissa) would "
            "add errors comparable to the tolerance and are outside this contract."),
        "device_settings": "Reference requires torch.backends.cuda.matmul.allow_tf32=False and "
                           "float32_matmul_precision='highest' (PyTorch defaults; the shared "
                           "scorer pins them in profile workers).",
    },
}


def build(parent_path: Path | None = None):
    parent_path = parent_path or ROOT / PARENT
    raw = parent_path.read_bytes()
    parent = core.load_pack(parent_path)
    sources = {task["id"]: task for task in parent["tasks"]}
    tasks, source_contracts = [], {}
    for task_id in TASK_IDS:
        source = sources[task_id]
        task = {field: copy.deepcopy(source[field])
                for field in performance.INHERITED_FIELDS if field in source}
        task["precision_notes"] = PRECISION_NOTES[task_id]
        task["case_rationale"] = {case["id"]: rationale for case, rationale in CASES[task_id]}
        task["cases"] = [copy.deepcopy(case) for case, _ in CASES[task_id]]
        for case in task["cases"]:
            count = performance.case_input_elements(case)
            if count > MAX_INPUT_ELEMENTS:
                raise ValueError(f"{task_id}/{case['id']}: {count} input elements > {MAX_INPUT_ELEMENTS}")
        source_contracts[task_id] = core.task_fingerprints(source)
        tasks.append(task)
    return {
        "schema_version": 1,
        "protocol_version": PROTOCOL_VERSION,
        "pack_kind": "public_performance",
        "purpose": (
            "Public representative and awkward workloads for GPU correctness and diagnostic "
            "timing of the same add/log_softmax/matmul contracts as the development pack. "
            "Not a private final test; admission status is tracked separately."),
        "parent_pack": {"path": PARENT, "protocol_version": parent["protocol_version"],
                        "sha256": hashlib.sha256(raw).hexdigest()},
        "source_contracts": source_contracts,
        "inherited_fields": list(performance.INHERITED_FIELDS),
        "status_inventory": "benchmark/taskpacks/admission.json",
        "limits": {
            "max_input_elements": MAX_INPUT_ELEMENTS,
            "rationale": (
                "Equal to the scorer, session correctness-check, and profile-config default, so "
                "existing runners need no larger limit. It bounds square matmul at 2048 and "
                "excludes [2048, 32000]-style vocabulary rows; those require a separately "
                "reviewed limit and an oracle supporting rows wider than 16384."),
        },
        "dtype_policy": "FP32, FP16, and BF16 only: supported by each reference contract and "
                        "by the example oracles. No FP8/INT8 or mixed-dtype operand cases.",
        "layout_policy": "Contiguous plus 'transposed' (noncontiguous last-two-axes) storage, "
                         "which every inherited contract and example oracle accepts.",
        "cpu_ci_policy": performance.DOWNSCALE_POLICY,
        "tasks": tasks,
    }


def render(pack):
    return json.dumps(pack, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=PACKS / "performance.json")
    args = parser.parse_args(argv)
    protected = {(ROOT / PARENT).resolve(), (PACKS / "pilot.json").resolve()}
    if args.output.resolve() in protected:
        parser.error("output must not overwrite a source pack")
    pack = build()
    text = render(pack)
    if args.check:
        if not args.output.exists() or args.output.read_text() != text:
            print("Performance pack is stale. Run python scripts/build_performance_pack.py")
            return 1
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    accounting, error = performance.size_accounting(pack)
    if error:
        print(error)
        return 1
    print(f"{len(pack['tasks'])} tasks / {sum(len(t['cases']) for t in pack['tasks'])} public cases / "
          f"largest case {accounting['largest_case_input_elements']:,} of "
          f"{accounting['max_input_elements']:,} input elements")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
