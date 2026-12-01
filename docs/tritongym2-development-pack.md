# Expanded TritonGym 2.0 development pack

The development pack contains **20 tasks, 80 public cases, and 12 families**.
It composes the original ten-task pilot with ten explicit-input contracts.
These are public development cases with CPU regression coverage. GPU oracle
correctness, Triton eligibility, timing, and private final evaluation require
separate evidence before any scored admission.

## What changed

The legacy audit found twelve references whose results changed on identical
inputs. Every one now has a declared successor. Internal labels, indices,
sequence lengths, and random draws become candidate-visible inputs. Related
wrappers share one canonical task. The original datasets, their signatures,
the pilot file, and historical scores are unchanged.

| Canonical task | Legacy source(s) | Explicit contract |
| --- | --- | --- |
| `cache_transform` | Standard `cache_transform` | Sequence lengths are inputs; prompt and decode return both cosine and sine. |
| `embedding` | Standard `embedding` | IDs are inputs; table rows determine shard size; out-of-shard IDs return zero. |
| `cross_entropy_loss` | Standard `cross_entropy_loss` | Explicit labels, ignored rows, smoothing, LSE regularization, and float32 outputs. |
| `fast_ce_loss` | Standard `fast_ce_loss` | Explicit labels, scaling before softcap, strided logits, and defined all-ignored normalization. |
| `token_attn_llama2` | Standard `token_attn_llama2` | Explicit key locations and sequence lengths; padded scores are zero. This is indexed dot-product scoring, not a full attention operator. |
| `multinomial_sampling` | Standard `multinomial_sampling` | Explicit uniform draws with defined inverse-CDF boundaries and int64 indices. This tests a deterministic sampling computation, not statistical distribution quality. |
| `paged_kv_cache_update` | Standard `copy_kv_to_blocked_cache`, `fill_kv_cache` | Explicit unique physical slots; both K/V caches are mutated and observed, including untouched slots. Quantized and alternate cache layouts are outside this contract. |
| `flash_decode2` | Standard `flash_decode2_llama`, `flash_decode2_phi` | One merge task with explicit lengths, partial last blocks, zero-length behavior, and float32 accumulation. |
| `quantize_kv_transform` | Standard `quantize_kv_transform` | Explicit destination permutation; returns int8 values and float32 scales; truncation and zero vectors are defined. |
| `blocksparse_matmul` | OOD `blocksparse_matmul` | Explicit output-block mask and partial edge tiles. This is output-tile sparsity, not sparsity over the reduction dimension. |
| Existing `matmul` | Standard `iv_dependent_matmul` | Uses the supplied matrices; the re-randomizing wrapper adds no new mathematical task. |

Each of the ten additions has four cases. Cases cover valid input domains,
irregular shapes, selected precision modes, and boundary behavior. They are
small enough for CI and are not a representative performance suite. Legacy
Triton oracles may require signature and semantic changes before reuse.
The separately versioned [performance pack](tritongym2-performance-pack.md)
reuses the `add`, `log_softmax`, and `matmul` contracts with large and awkward
cases. Per-task admission status for both packs is in
`benchmark/taskpacks/admission.json`.

## Build and validate locally

```bash
python scripts/build_development_pack.py --check
python -m pytest tests/ci -q
python -m benchmark.taskpacks.cli validate \
  --pack benchmark/taskpacks/development.json --device cpu \
  --output reports/development-cpu.json
python -m benchmark.taskpacks.cli check \
  --pack benchmark/taskpacks/development.json --task embedding \
  --code /path/to/embedding.py --device cpu
```

Edit the source fragments `pilot.json`, `repairs_indexed.json`, or
`repairs_stateful.json`, then regenerate with
`python scripts/build_development_pack.py`. Do not edit the composed JSON by
hand. CI checks generated-file consistency and reference health for all eighty
cases; it publishes the test report, reference reports, and an unexecuted
example experiment plan.

The new integer generators support bounded ranges, unique permutations, and
explicit literal values. Transposed storage preserves declared logical values.
Sampling draws are explicit inputs and reference calls leave the global RNG
state unchanged. All required cache outputs and mutations are compared; a
kernel that leaves the cache unchanged cannot satisfy the contract.

## Run CUDA correctness checks

Use the lab GPU environment with its pinned CUDA-enabled PyTorch and Triton.
Start with reference execution on the actual device:

```bash
python -m benchmark.taskpacks.gpu_validate \
  --pack benchmark/taskpacks/development.json --reference-only \
  --output reports/gpu/reference-smoke.json
```

`--reference-only` uses a wrapper around the reference to exercise device
execution and evaluator compatibility. It is not an independent oracle check.
Next provide one candidate file per task named `<task_id>.py`, with the entry
point and signature specified by the task:

```bash
python -m benchmark.taskpacks.gpu_validate \
  --pack benchmark/taskpacks/development.json \
  --oracle-dir /path/to/oracles --timeout 120 \
  --output reports/gpu/oracles.json --resume
```

The runner checkpoints after each task. It reuses only successful results with
unchanged pack, evaluator, runner, references, environment, resource limits,
and candidate source. Oracle files must be self-contained apart from the
recorded runtime packages: imported local helpers are not dependency-hashed.
If helpers change, start a fresh report without `--resume`. A missing oracle,
timeout, or failed case fails qualification. With no CUDA device, the runner
returns `blocked_no_cuda` and a nonzero exit code; it never substitutes a CPU
pass. A resume identity mismatch preserves the existing report and fails.

Even a successful CUDA correctness report has `leaderboard_ready: false`.
The opt-in [shared GPU profiler](tritongym2-gpu-scoring.md) additionally checks
runtime Triton eligibility and repeated execution, and provides diagnostic
timing. Its real-device admission and measurement-bias gates remain required;
small CI cases do not establish useful performance. The
[experiment runner](tritongym2-experiment-runner.md) applies this tool with
separate finite profile caps and validated cost evidence. The provided
[three-task example configuration](../examples/experiments/public-profile.json)
is an unadmitted starting point; run its actual GPU gates before using the
oracle sources in a comparison. Private cases and frozen submissions use the separate
[evaluation contract](tritongym2-evaluation-contract.md). Process separation
and source hashes alone do not enforce a security sandbox.

## Harness integration and experiments

The `load_pack`, `load_task`, `public_task`, and `check_candidate` interfaces are
unchanged. Pass the selected pack's `protocol_version` through the adapter and
retain task, reference, candidate, and pack hashes in experiment metadata.
Yogya's initial milestone remains `add`, `log_softmax`, and `matmul`; expansion
does not block the Dec 6 draft or require implementing all twenty oracles at once.

```bash
python scripts/plan_harness_experiments.py \
  --pack benchmark/taskpacks/development.json \
  --model YOUR_EXACT_MODEL_VERSION --output reports/plan.json
```

The default manifest schedules dynamic, fixed, and resampling policies on three
operators with three repeats: 27 runs, at most 270 model calls, 270 evaluation
batches, and 1,080 individual case checks. It executes nothing, makes no API
calls, and labels every run `not_run`. A repeat index does not promise
deterministic provider behavior.

Family metadata keeps close variants together. `--validation-families` splits
the entire public pack for development/selection, while `--operators` chooses
jobs to schedule. This does not create a hidden final suite. A proposed
(not yet frozen) family split manifest with leak checks is described in
[the split proposal](tritongym2-splits.md). Follow the
[research protocol](tritongym2-research-protocol.md) for matched-budget controls,
outer-optimization cost, family-disjoint transfer, and process-scoring trials.
