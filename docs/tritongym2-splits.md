# Proposed family split manifest (not frozen)

**Status: proposal `tritongym2-split-proposal-v1`, `proposed_not_frozen`.**
It is written for Yichen to approve, change, or reject. Nothing in this
document freezes a partition. The manifest's own `status` and `approval`
fields stay `proposed_not_frozen` / `approved: false` until the approver
changes them in the taxonomy and rebuilds the manifest.

**No method results exist.** No live-model policy, Leader, or optimizer run has
been executed, and every planned job is `not_run`. The only executed runs are
a scripted offline fixture smoke and the admission and diagnostic checks in
[the December 1 evidence](evidence/2026-12-01-gpu-admission.md). None of them
compares methods, and no outcome from them was used to build this taxonomy or
the rule. The rule and seed below were fixed before the first assignment was
computed. The seed has not been re-drawn.

This implements the split and contamination controls in handoff section 7,
the benchmark admission work in section 4, and the Dec 7–13 milestone,
"Freeze family partitions". It does not change any task pack, evaluator rule,
tolerance, eligibility rule, timing protocol, or resource limit.

## What is implemented and what is not

| Implemented here (CPU only, tested) | Still required (GPU, live model, or a decision) |
| --- | --- |
| Hand-reviewed taxonomy: 13 overlap clusters covering all 12 development-pack families and all 164 legacy operators (`benchmark/splits/taxonomy-v1.json`) | Yichen's approval of the clusters, overlap judgments, rule, and seed (see [open decisions](#open-decisions-for-yichen)) |
| Deterministic split rule and generated manifest with pinned hashes (`benchmark/splits/proposal-v1.json`, `scripts/build_split_manifest.py --check`) | GPU admission of every selection and final task: independent oracles, timing qualification, private final cases |
| Validation: disjoint families, aliases kept together, each pack task assigned once, hashes current, assignment reproducible from the rule | A restricted-execution final evaluator. The current API and hash boundary is not a sandbox |
| Leak refusal: `check_task_ids` / `check_plan` and the `python -m benchmark.splits.cli` commands | Wiring the check into the planner, runner, and optimizer (owned by other work; [integration point](#integration-point-planner-and-optimizer) below) |
| Live admission-gap report per split (`admission-gaps`) | Canonical contracts for legacy-only clusters assigned to a split (for example `rotary_embedding`) |
| 26 CPU tests (`tests/ci/test_split_manifest.py`) | KernelBench overlap audit against a pinned KernelBench commit |

## Proposed assignment

Splits are assigned per **cluster**. A cluster contains one or more pack
families plus every legacy operator with the same or closely related
semantics. No individual task or variant is assigned on its own.

| Split | Cluster | Pack families | Development-pack tasks | Legacy ops | Rule step |
| --- | --- | --- | --- | ---: | --- |
| development | `elementwise_map` | elementwise, activation | add, dropout, fused_bias_gelu | 29 | 1 (starting task) |
| development | `softmax_normalization` | normalization, cross_entropy | log_softmax, masked_softmax, cross_entropy_loss, fast_ce_loss | 27 | 1 |
| development | `matrix_multiplication` | matrix_multiplication | matmul, blocksparse_matmul | 25 | 1 |
| selection_validation | `attention` | attention | token_attn_llama2, flash_decode2 | 24 | 2 (shared core with dev) |
| selection_validation | `categorical_sampling` | categorical_sampling | multinomial_sampling | 1 | 2 |
| selection_validation | `quantization` | quantization | dequantize_rowwise, per_block_int8, quantize_kv_transform | 8 | 2 |
| selection_validation | `reduction` (legacy only) | — | — | 6 | 2 |
| selection_validation | `scan_and_linear_recurrence` (legacy only) | — | — | 21 | 2 |
| selection_validation | `convolution` (legacy only) | — | — | 1 | 2 |
| selection_validation | `random_generation` (legacy only) | — | — | 1 | 2 |
| final_heldout | `optimizer` | optimizer | adam_update | 1 | 4a (balance) |
| final_heldout | `indexed_row_movement` | indexed_gather, cache_update, indexed_reduction | segmented_sum, cache_transform, embedding, paged_kv_cache_update | 11 | 4a |
| final_heldout | `rotary_embedding` (legacy only) | — | — | 9 | 4b (balance) |

Totals by development-pack task: **development 9 tasks / 5 families,
selection_validation 6 / 3, final_heldout 5 / 4**. By legacy operator: 81 / 62
/ 21. The performance pack (`add`, `log_softmax`, `matmul`) and the derived
`starting-oracles` pack are entirely development. Their tasks carry the same
split as their canonical task.

The final split is small. Five tasks in four families cannot support narrow
intervals, and family-level reporting must say so. The final split also
contains no compute-bound family (decision D4).

## Assignment rule (`split-rule-v1`)

Seed: `tritongym2-split-proposal-v1/2026-12-01` (fixed before computing).

1. A cluster containing a starting task (`add`, `log_softmax`, `matmul`) is
   **development**. These tasks are already used for development.
2. Any other cluster with a `shared_core` link to a development cluster is
   **selection_validation**. A held-out family must not share its dominant
   computation with the most-tuned families.
3. Remaining clusters are grouped into connected components of `shared_core`
   links among themselves. Each component is assigned as one unit.
4. a. Components with at least one pack task, ordered by
   `sha256(seed + ":" + "+".join(sorted cluster ids))`, each go to whichever of
   selection_validation or final_heldout currently holds fewer
   development-pack tasks. A tie goes to final_heldout.
   b. Legacy-only components, in the same order, are balanced the same way
   by legacy-operator count.

Link kinds:

- `shared_core`: the dominant non-pointwise computation of one cluster is a
  major stage of the other. Examples are row softmax/LSE, GEMM or dot tiles,
  row or block reductions, prefix scans, and counter-based RNG. This kind
  blocks final eligibility next to development.
- `shared_minor`: pointwise maps, auxiliary index loads, single-element
  gathers, or prologue/epilogue fusion. These links are recorded for the
  audit but do not block.

**The seed has no effect on this proposal.** After step 2, selection already
holds six pack tasks, so both step-4a components (`optimizer`,
`indexed_row_movement`) go to final in either order. The seed would matter
under decision D3. With the `quantization` link downgraded, step 4a balances
`quantization`, `optimizer`, and `indexed_row_movement`. That gives final
`indexed_row_movement` + `quantization` + `rotary_embedding` (7 pack tasks),
and `optimizer` moves to selection.

## Semantic-overlap review

### Merges (close variants, always co-assigned)

| Cluster | Merged because |
| --- | --- |
| `softmax_normalization` | Cross-entropy is log_softmax plus a label gather and optional smoothing or mean. The pack already names softmax "normalization". Legacy LayerNorm, RMSNorm, L2/L4, and min-max (`softindex`) normalizers share the one-row reduce-then-rescale structure. `token_softmax_*` are variable-length softmax wrappers. `logsumexp_fwd` is the log_softmax normalizer. |
| `elementwise_map` | `fused_bias_gelu` is a broadcast bias add followed by a pointwise map, the same load-compute-store pattern as add and dropout. Legacy GLU, activation, cast, copy, transpose, and KL-div pointwise wrappers belong here too. |
| `matrix_multiplication` | Linear, GEMM, GEMV, LoRA bgmv/sgmv, and epilogue- or prologue-fused products (activation, dequantized operands, RMS + rotary) share the multiply-accumulate tile core. `iv_dependent_matmul` is already an alias of `matmul`. `blocksparse_matmul` is output-tile-masked GEMM. `matmul_max_reduce` is kept here conservatively. |
| `attention` | The development builder already merged the fragments' `indexed_attention` and `attention_decode` labels into `attention`. All softmax and activation attention, decode stages, and paged/token attention wrappers belong here. |
| `indexed_row_movement` | Gather (embedding, cache_transform), scatter (paged_kv_cache_update, `destindex_copy_kv*`), and scatter-add (segmented_sum) are inverse addressings of index-driven row movement. The legacy set contains forward/backward pairs (`index_select_cat` / `index_select_bwd`). |
| `quantization` | Row, block, and global scale quantize/dequantize. `quantize_copy_kv` and `quantize_kv_copy` are close variants of `quantize_kv_transform`. |
| `scan_and_linear_recurrence` | A cumulative sum is the decay-1 case of a diagonal linear recurrence (`diag_ssm`). Chunked linear attention, retention, GLA, and delta-rule kernels are chunked forms of the same recurrence. |

Every alias in `legacy_to_canonical_task`, for example
`copy_kv_to_blocked_cache` and `fill_kv_cache` → `paged_kv_cache_update`, and
`flash_decode2_llama` and `flash_decode2_phi` → `flash_decode2`, is in its
canonical task's cluster. The validator enforces this.

### Cross-cluster links (requested examples included)

| Clusters | Kind | Shared computation | Splits |
| --- | --- | --- | --- |
| softmax vs log_softmax vs cross-entropy | merged | log_softmax ⊂ CE | dev / dev |
| matmul vs linear/GEMM/GEMV/LoRA variants | merged | MAC tiles | dev / dev |
| attention variants (full, decode, token, paged, activation, DSL) | merged | — | selection |
| quantization variants (row, block, global, KV) | merged | — | selection |
| `attention` / `softmax_normalization` | shared_core | row softmax / LSE | selection / dev |
| `attention` / `matrix_multiplication` | shared_core | dot / GEMM tiles | selection / dev |
| `attention` / `indexed_row_movement` | shared_minor | index-addressed K/V loads | selection / final |
| `categorical_sampling` / `softmax_normalization` | shared_core | FP32 row softmax | selection / dev |
| `categorical_sampling` / `scan_and_linear_recurrence` | shared_core | CDF prefix sum | selection / selection |
| `quantization` / `softmax_normalization` | shared_core | row/block max-abs reduce, then rescale (D3) | selection / dev |
| `quantization` / `elementwise_map` | shared_minor | pointwise rescale / cast | selection / dev |
| `quantization` / `indexed_row_movement` | shared_minor | destination-row scatter | selection / final |
| `optimizer` / `elementwise_map` | shared_minor | fused pointwise in-place update | final / dev |
| `indexed_row_movement` / `softmax_normalization` | shared_minor | CE single-element label gather | final / dev |
| `reduction` / `softmax_normalization` | shared_core | row max/sum/mean | selection / dev |
| `scan_and_linear_recurrence` / `matrix_multiplication` | shared_core | chunk-local GEMMs | selection / dev |
| `scan_and_linear_recurrence` / `attention` | shared_core | q/k/v contraction | selection / selection |
| `convolution` / `matrix_multiplication` | shared_core | implicit GEMM | selection / dev |
| `rotary_embedding` / `indexed_row_movement` | shared_minor | position-indexed cos/sin loads | final / final |
| `rotary_embedding` / `elementwise_map` | shared_minor | pairwise pointwise rotation | final / dev |
| `rotary_embedding` / `matrix_multiplication` | shared_minor | rotary prologue in `rms_rbe_matmul` | final / dev |
| `random_generation` / `elementwise_map` | shared_core | Philox RNG (`seeded_dropout`) | selection / dev |

Every final cluster's links to development are `shared_minor`: pointwise
structure, a label gather, or a fused prologue. Reports on final transfer must
name these links. "Unseen family" here means unseen under this taxonomy. It
does not mean an unseen GPU programming idiom.

## Use restrictions

- **Final families and cases must not select** prompts, policies, controller
  settings, model versions, oracle repairs, thresholds, budgets, or
  hyperparameters. No final result may be returned to a policy. Repeated
  selection-validation use is development data, not untouched evidence.
- **Held out from tuning is not absence from pretraining data.** Every legacy
  operator comes from public Triton/PyTorch sources that a model may have
  seen. The manifest supports "not used for selection", not "unseen by the
  model". Known source overlap is audited here. Pretraining contamination is
  not ruled out.
- Hidden shapes within development families and unseen-family transfer
  answer different questions. Report them separately.
- The planner's `--validation-families` still creates only public
  development/selection partitions of the whole pack. It never creates a
  private final suite. Final cases live outside the agent workspace, per the
  [evaluation contract](tritongym2-evaluation-contract.md).

## Admission work before each split can be used

Required statuses (manifest field `required_admission_before_use`):

| Split | Required statuses |
| --- | --- |
| development | `specified`, `cpu_checked` (plus the GPU statuses before any timing claim) |
| selection_validation | through `timing_qualified` |
| final_heldout | all six, including `final_evaluation_ready` |

Snapshot of `admission.json` on 2026-12-01: every development-pack task is
`specified` and `cpu_checked` only. The final split still needs the following
work. All of it requires the GPU or private infrastructure, and none of it is
done here.

| Final task(s) | Remaining work |
| --- | --- |
| adam_update, segmented_sum, cache_transform, embedding, paged_kv_cache_update | `gpu_reference_checked`: the Dec 1 GPU reference smoke passed for all 20 tasks, but it is not yet recorded as admission evidence. `gpu_oracle_checked`: no independent Triton oracle exists for any of the five (17 of 20 are `missing_oracle`), and legacy oracles need signature and semantic changes. `timing_qualified`: stable eligible oracle timing with measured instrumentation bias; timing on the shared host is currently `timing_unstable`. `final_evaluation_ready`: genuinely distinct private cases outside the agent workspace, a frozen-submission outer runner, and restricted execution. |
| `rotary_embedding` (9 legacy ops) | A canonical explicit-input contract that collapses the aliases into one or two tasks, a versioned pack entry, then all six statuses. |

The selection split needs the same GPU work through `timing_qualified` for
its six tasks, plus contracts for its four legacy-only clusters if they are
used. For the live view, run `python -m benchmark.splits.cli admission-gaps`.

## Commands

```bash
CUDA_VISIBLE_DEVICES="" python scripts/build_split_manifest.py --check   # drift check
CUDA_VISIBLE_DEVICES="" python -m benchmark.splits.cli validate         # invariants + hashes
CUDA_VISIBLE_DEVICES="" python -m benchmark.splits.cli check-tasks \
  --purpose development_and_selection --tasks add token_attn_llama2
CUDA_VISIBLE_DEVICES="" python -m benchmark.splits.cli check-plan --plan reports/plan.json
CUDA_VISIBLE_DEVICES="" python -m benchmark.splits.cli admission-gaps
```

Edit only `taxonomy-v1.json`, then run `python scripts/build_split_manifest.py`.
The generated manifest pins the SHA-256 of each pack file, each task
definition and reference (the same definitions as `core.task_fingerprints`),
each legacy operator entry, each legacy dataset file, and the taxonomy.
Changing any of them makes `validate` and `--check` fail until the manifest is
rebuilt and re-reviewed.

A plan matching this proposal schedules selection families with
`--validation-families attention categorical_sampling quantization`. The
planner still labels final-split tasks "development" in its whole-pack
partition metadata. `check-plan` reports that as `partition_warnings`, and
`--strict-partitions` turns the warnings into errors. A job that schedules a
final task, or a job whose split label differs from the manifest, is always
refused. The default 27-run pilot plan passes.

## Integration point: planner and optimizer

The planner, runner, and policy optimizer files were not modified. To enforce
the split:

- **Planner** (`scripts/plan_harness_experiments.py`): after `build_plan`,
  call `benchmark.splits.manifest.load_manifest()` and then
  `check_plan(manifest, plan)`, and refuse to write the plan on error. A later
  change could derive the partitions from the manifest instead of
  `--validation-families`.
- **Runner** (`benchmark/experiments/runner.load_plan`): the same
  `check_plan` call before any model call.
- **Policy optimizer**: before evaluating proposals, call
  `check_task_ids(manifest, task_ids, "development")` for training feedback
  and `check_task_ids(manifest, task_ids, "selection")` for acceptance
  decisions. `final_evaluation` is refused until the manifest is `frozen`.

## Open decisions for Yichen

- **D1 Cluster merges.** Approve the merges above, especially:
  - gather, scatter, and scatter-add combined into `indexed_row_movement`
  - LayerNorm/RMSNorm placed with softmax in `softmax_normalization`
  - `fused_bias_gelu` placed with `add`
- **D2 Attention placement.** `attention` and `categorical_sampling` are
  forced to selection by their softmax/GEMM links to development. Moving
  attention to final would make a more attractive paper target but a weaker
  transfer claim.
- **D3 Quantization link.** Is the quantization–normalization "reduce then
  rescale" link `shared_core` (this proposal) or `shared_minor`? If it is
  minor, final becomes `indexed_row_movement` + `quantization` +
  `rotary_embedding` (7 pack tasks), and `optimizer` moves to selection.
- **D4 Final composition.** Final is memory-bound and indexing-heavy, plus
  one pointwise optimizer. Every compute-bound cluster links to `matmul` or
  softmax. Choose one: accept this and report the scope; admit new canonical
  tasks for a compute-bound held-out family; or rely on KernelBench for
  compute-bound transfer.
- **D5 Legacy-only clusters.** Should legacy-only clusters receive splits now
  (proposed, so that later additions cannot be chosen after seeing results)?
  Should a `rotary_embedding` contract be written for final before Dec 13?
- **D6 Admission thresholds.** Is `timing_qualified` required for every
  selection task, or only for performance-based selection?
- **D7 Pack scope.** Pack coverage is limited to development, performance,
  and `derived/starting-oracles`. `pilot.json` and the repair fragments are
  covered through the development pack's recorded source hashes.
- **D8 Wiring.** Should `check_plan` be wired into the planner and runner now
  (files under concurrent edit), and should partition warnings become errors
  by default?
- **D9 Rule and seed.** Approve or replace the rule and seed before any method
  result exists. Then set `status: "frozen"` and record `approval` in the
  taxonomy, rebuild, and commit. After that, a split change is a new manifest
  version, never an edit.
- **D10 KernelBench audit.** The KernelBench overlap audit (task-to-cluster
  mapping, exclusions) still needs a pinned KernelBench commit.
