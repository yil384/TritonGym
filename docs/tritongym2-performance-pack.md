# TritonGym 2.0 public performance pack

`benchmark/taskpacks/performance.json` (protocol `tritongym-2-performance-v1`)
holds **3 tasks and 27 public cases** for `add`, `log_softmax`, and `matmul`:
representative large workloads plus deliberately awkward sizes and layouts.
It is a separate, versioned pack. The small development pack and every CI
behavior that uses it are unchanged.

**What is established:** the pack definition, its source-contract links, its
case-size accounting, and deterministic inputs. The full-size CPU reference
checks passed in local runs (reports under
`/nvme2n1/yichen/tritongym-evidence/scratch/performance-pack/`), but
`cpu_checked` in `admission.json` stays false until GitHub CI runs the
full-size step.
**What is not established:** any GPU result. No reference, oracle, eligibility,
or timing has been run on a GPU for this pack. It is not a private final test.

## Relationship to the development contracts

The builder copies `id`, `description`, `reference`, `entry_point`, `atol`,
`rtol`, `observe_args`, `family`, and `contract_changes` verbatim from
`development.json`. Only `cases` differ. The pack records:

- `parent_pack.sha256`: the hash of the `development.json` file it was built from;
- `source_contracts[task]`: each source task's `task_definition_sha256` and
  `reference_sha256`.

`python scripts/build_performance_pack.py --check` fails if the committed pack
is stale. `performance.check_source_contracts` (and the CLI below) fails if the
parent file, a source task hash, or any inherited field differs. Tolerances are
inherited unchanged and must not be loosened to admit a kernel. A new shape in
this pack is not a new mathematical task.

Each task also carries `precision_notes` (accumulation contract and tolerance
rationale) and `case_rationale` (why each case exists):

| Task | Accumulation contract | Tolerance (inherited) | Rationale |
| --- | --- | --- | --- |
| `add` | At least FP32 per sum, one cast to input dtype | exact (`0`, `0`) | A single cast of the FP32 sum is the correctly rounded result for FP32/FP16/BF16 inputs, so exact equality is attainable. |
| `log_softmax` | FP32 max and sum-of-exponentials, one cast | `atol=1e-3`, `rtol=1e-2` | One BF16 ulp is at most 2^-7 relative (< 1e-2); FP32 reduction-order effects are far smaller. |
| `matmul` | IEEE FP32 accumulation (no TF32), one cast to FP16 | `atol=1e-3`, `rtol=1e-2` | Output s.d. is sqrt(K); FP32 order error is ~1e-4 at K=4096; TF32 would be comparable to the tolerance and is outside the contract. |

The `matmul` reference assumes PyTorch defaults:
`torch.backends.cuda.matmul.allow_tf32 = False` and
`float32_matmul_precision = "highest"`. The shared scorer pins both.

## Cases

All inputs are seeded `normal` draws in FP32, FP16, or BF16; one dtype per case.
Layouts are contiguous or `transposed` (noncontiguous last two axes). Each task
covers all three dtypes, at least one noncontiguous input, odd extents, and at
least one case with at least 4M input elements.

| Task | Representative | Awkward |
| --- | --- | --- |
| `add` (8) | 4M FP32 flat; 1024x4096 BF16 and 512x8192 FP16 activations | prime-like 4,194,301 length; 2047x2049; transposed left input; both inputs transposed with odd extents; rank-3 7x1025x583 with mixed layouts |
| `log_softmax` (10) | 2048x4096 FP16 attention-like rows; 1024x8192 FP32; 512x16384 BF16 | odd 2731x3071; width 13001; 131071 rows of width 63; `dim=0` on contiguous and transposed storage; middle-axis rank-3; 16x255x2049 BF16 |
| `matmul` (9) | 1024 and 2048 FP16 squares; 2048 FP32; 1536 BF16; 512x4096 by a 1024x4096 `[out, in]` weight (`transpose_b`) | decode-like M=16, N=2032; K=1100 reduction tail; odd strided FP32 operands; both transpose flags with odd M/K/N |

### Size limit

Every case has at most **8,388,608 total input elements**, the default of the
scorer, the session correctness check, and the profile configuration. No runner
limit changes. The pack records this as `limits.max_input_elements`. The limit
excludes square `matmul` above 2048 and full LLM vocabulary rows (for example
32000 wide). The example `log_softmax` oracle also supports widths only up to
16384. Adding these workloads needs a separately reviewed limit, an oracle that
supports them, and a new pack version. Run
`python -m benchmark.taskpacks.performance accounting` for per-case counts.

## Admission status

Status is **not** stored in the hash-identified pack. The inventory
`benchmark/taskpacks/admission.json` has exactly one entry for each task in
`development.json` (20) and `performance.json` (3). Each entry has six ordered
statuses: `specified`, `cpu_checked`, `gpu_reference_checked`,
`gpu_oracle_checked`, `timing_qualified`, and `final_evaluation_ready`.
Each status has a `value`, an `evidence` pointer or `null`, and an optional
`note`.

Rules enforced by `python -m benchmark.taskpacks.admission` (exit 1 on error)
and `tests/ci/test_admission_inventory.py`:

- a true status needs evidence: `;`-separated pointers, each starting with an
  `https://` URL (a CI run or artifact) or a repository path that exists on a
  clean checkout. Paths under the gitignored `reports/` are rejected; commit a
  reviewed report under `benchmark/taskpacks/evidence/` instead. A pointer
  `<file> step '<name>'` must name an existing workflow step;
- statuses are monotone: none may be true after an earlier false one;
- the recorded pack hash and each task-definition hash must match the current
  files. A changed pack invalidates its inventory until someone reviews it again;
- duplicate, missing, or unknown task entries are errors.

Current state:

| Pack | specified | cpu_checked | GPU, timing, final |
| --- | ---: | ---: | ---: |
| development | 20 | 20 (CI reference health) | 0, pending lab GPU |
| performance | 3 | 0 | 0, pending lab GPU |

Performance `cpu_checked` stays false until GitHub CI runs the new full-size
step, "Check and validate public performance cases". To promote it, cite that
step and the passing run URL. A test enforces the rule, not the current
snapshot: `cpu_checked` may be true only when its evidence names a `ci.yml`
step that runs `cli validate --device cpu` on that pack. That step takes about 45
seconds single-threaded on a local CPU. The pytest suite checks only a
downscaled derivation, which never counts for the full-size cases. A paper count
must name the status it uses.

## CPU validation

```bash
python scripts/build_performance_pack.py --check
python -m benchmark.taskpacks.admission
python -m benchmark.taskpacks.cli validate \
  --pack benchmark/taskpacks/performance.json --device cpu \
  --output reports/performance-cpu.json
python -m benchmark.taskpacks.performance cpu-semantics --full-size \
  --output reports/performance-cpu-semantics.json
```

`cli validate` checks that each reference is repeatable, has finite outputs,
rejects an all-zero answer, and does not mutate undeclared inputs.
`cpu-semantics` compares each CPU reference output with an independent float64
computation cast once to the output dtype, using the task tolerances.
Without `--full-size`, it uses the CI downscale: each dimension `d` becomes
`max(1, ceil(d/f))` and stays odd if `d` was odd, with the smallest `f` that
gives at most 16,384 input elements. Seeds, dtypes, layouts, and kwargs are
unchanged, and equal dimensions stay equal. The report then records
`validates_full_size_cases: false`.

## GPU commands for the lab server

Use the lab's CUDA environment (handoff Section 3.1). Pick an otherwise idle GPU
after checking `nvidia-smi`. The largest case allocates tens of MB per tensor.
Keep every output; never overwrite evidence.

```bash
export GPU=<idle device index>
# 1. Reference and checker on the actual device (not an oracle check).
CUDA_VISIBLE_DEVICES=$GPU python -m benchmark.taskpacks.gpu_validate \
  --pack benchmark/taskpacks/performance.json --reference-only \
  --timeout 600 --max-input-elements 8388608 \
  --output reports/handoff/performance-gpu-reference.json

# 2. Example-oracle correctness on all 27 full-size cases.
CUDA_VISIBLE_DEVICES=$GPU python -m benchmark.taskpacks.gpu_validate \
  --pack benchmark/taskpacks/performance.json \
  --oracle-dir examples/experiments/oracles \
  --timeout 600 --max-input-elements 8388608 \
  --output reports/handoff/performance-gpu-oracles.json --resume
CUDA_VISIBLE_DEVICES=$GPU python -m pytest \
  tests/ci/test_performance_pack.py::test_real_cuda_performance_pack_example_oracle_correctness \
  -q --junitxml=reports/handoff/performance-oracles-gpu.xml

# 3. Timing stability and candidate-guard bias: two separate processes.
CUDA_VISIBLE_DEVICES=$GPU python scripts/profile_performance_oracles.py \
  --label run-1 --output reports/handoff/performance-self-profile-1.json
CUDA_VISIBLE_DEVICES=$GPU python scripts/profile_performance_oracles.py \
  --label run-2 --output reports/handoff/performance-self-profile-2.json
```

`gpu_validate`'s own default input limit is 16,777,216. Pass 8,388,608 to match
the scorer. The real-CUDA pytest gate skips only when CUDA is unavailable; on a
CUDA host, missing Triton or a wrong case fails.

`scripts/profile_performance_oracles.py` profiles each oracle against itself
through the unchanged shared scorer. It uses
`examples/experiments/performance-profile.json`, which has the same settings and
caps as `public-profile.json` with a 900 s timeout; that timeout is a CPU-side
estimate and has not been measured on a GPU. Because both sides run the same
source, `candidate_over_oracle_median` measures the candidate-only
runtime-guard overhead on each shape, and the relative IQRs measure stability.
Quantify that bias before making any publication timing claim. Do not remove
candidate checks to improve a number.

Mark a status true in `admission.json` only after reviewing its report. Copy
the reviewed report from `reports/handoff/` (gitignored) to
`benchmark/taskpacks/evidence/`, commit it, and point to that path and the exact
commit that produced it. Keep failing rows: a failed oracle case is
evidence, not a reason to drop the case.

### Harness runs on this pack

Use this only after steps 1 to 3 qualify. The planner and runner accept the pack
path. The runner checks that the plan's pack hash matches `--pack`. Full-size
correctness batches need a longer `--check-timeout` than the 30 s default; 600
is a starting estimate. Settings are part of run identity, so use a new output
root.

```bash
python scripts/plan_harness_experiments.py \
  --pack benchmark/taskpacks/performance.json --model YOUR_EXACT_MODEL_VERSION \
  --output reports/handoff/performance-plan.json
CUDA_VISIBLE_DEVICES=$GPU python -m benchmark.experiments.runner \
  --plan reports/handoff/performance-plan.json \
  --pack benchmark/taskpacks/performance.json \
  --output reports/handoff/performance-profile-runs \
  --profile-config examples/experiments/performance-profile.json \
  --check-timeout 600 --provider deepseek --device cuda --max-output-tokens 4096
```

The command previews only. Add `--execute` under the approved allocation.
