# KernelBench transfer adapter (level 1, pinned)

December 1, 2026. This adapter turns a pinned subset of KernelBench into
TritonGym task packs. It is for transfer runs within the kernel domain, as
required by the handoff (section 4, "Held-out family and KernelBench adapters",
and section 7, "Split and contamination controls"). **No method has been run on
these tasks. Nothing here establishes GPU correctness, a timing result, or a
transfer result.**

## What is implemented

| Item | State |
| --- | --- |
| Pinned source | KernelBench `423217d9fda91e0c2d67e4a43bf62f96f6d104f1` (2026-03-05), shallow clone at `/nvme2n1/yichen/tritongym-evidence/external/KernelBench`. The adapter reads the commit from `.git` files and refuses to build from any other commit. Because HEAD says nothing about local edits, it also checks the LICENSE and all 100 level-1 files against `benchmark/transfer/kernelbench_pinned_files.json` (git blob sha1 and sha256 of each file, taken from the clone's object store with `git ls-tree`/`git cat-file`, not from its working tree). A modified, added, or missing file fails the build. The clone was read as data only: no KernelBench script, installer, or `uv` command was run. |
| License | MIT ("Copyright (c) 2023 Anne Ouyang, Simon Guo, Azalia Mirhoseini"). The 21 selected problem files are vendored unmodified. Each reference file keeps the upstream bytes, then a marked, generated wrapper. The LICENSE sha256 is recorded in the manifest, and the full license text is vendored as `benchmark/transfer/kernelbench/LICENSE-KernelBench`. |
| Selection rule | `benchmark/transfer/kernelbench_selection_rule.json`, committed (34ca760) before any adapter output existed. No TritonGym method has been run on KernelBench, so no result could have influenced the rule. Its sha256 is stored in each pack and in the manifest. |
| Adapter | `benchmark/transfer/kernelbench.py` parses problems with `ast` and never imports upstream code. It applies the rule, emits packs that the unchanged `core.load_pack`/`check_candidate`/`validate_pack` path runs, wraps KernelBench `ModelNew` submissions as TritonGym entry points, and provides KernelBench's own `fast_p` and `allclose` rule as separately named helpers. |
| Builder | `scripts/build_kernelbench_pack.py` writes the generated files. `--check` detects drift, and `--cpu-smoke` runs CPU reference validation of the reduced pack. |
| Outputs | `benchmark/transfer/kernelbench/`: `level1/<task_id>.py` (21 references), `level1_reduced.json`, `level1_actual.json`, `manifest.json` (covers all 100 level-1 problems), and `overlap.json`. |
| Overlap review | `benchmark/transfer/kernelbench_overlap_review.py` holds hand-reviewed relations. `overlap.json` is generated and machine-readable. |
| Transfer guard | `benchmark/transfer/guard.py`. `check_plan_not_tuning_on_transfer` refuses a development or selection_validation plan over a pack with `pack_kind: "external_transfer"`. `build_transfer_plan` builds a plan only from a frozen policy file, binds the file's sha256 into every job, covers every task, and sets `tuning_allowed: false`. See "Tuning guard" below for what this does and does not enforce. |
| Tests | `tests/ci/test_kernelbench_transfer.py` has 36 CPU tests (the rebuild-from-checkout comparison skips on machines without the pinned clone). Fixture problems in `tests/ci/fixtures/kernelbench_level1/` were written for these tests in KernelBench's format and are not KernelBench content. |

No existing pack, evaluator, tolerance, eligibility check, timing protocol,
or resource limit was changed. `admission.json` has no KernelBench entries yet;
status lives in `manifest.json` (`status_fields`).

## Why a pack (and not a separate path)

KernelBench's contract is `Model(*get_init_inputs())(*get_inputs())`, compared
against `ModelNew` under the same seed. Every operand of a **parameter-free**
level-1 problem is an explicit input, so the current pack schema can express it
without a new checker:

* The reference file is the upstream program plus
  `kernelbench_reference(*inputs, **scalars) = Model(*get_init_inputs())(*inputs, **scalars)`.
  `public_task` therefore shows the agent the full KernelBench program.
* `torch.rand(*dims)` becomes `uniform[0, 1)`, and `torch.randn(*dims)` becomes
  `normal`, both float32. Trailing static scalar inputs become keyword arguments
  named by `Model.forward`'s parameters.
* The entry point is `kernelbench_forward`. The tolerance is KernelBench's fp32
  tolerance at this commit: `atol = rtol = 1e-4`.

Problems that construct learnable modules cannot be expressed this way: conv,
BatchNorm, GroupNorm, and LayerNorm. KernelBench gives them identical weights
by seeding torch before both constructors, while a TritonGym case has no
hidden seeded state. Adding them needs a separate adapter path that passes
weights as explicit inputs; this branch does not implement one.

Rule E2 as predeclared is a literal constructor allowlist (only Max/AvgPool
modules), not a test for learnable state. It therefore also excludes two
problems that have **no** parameters: 34 (`nn.InstanceNorm2d(num_features)`,
which defaults to `affine=False, track_running_stats=False`) and 99
(`TripletMarginLoss`). Problem 99 is also excluded by E3 (its anchor is scaled
by a random scalar). Problem 34 fails only E2. It could be expressed as a pack
task: with InstanceNorm2d added to the allowlist (checked on CPU by rerunning
the selection only), it is eligible, reduces to 14×64×16×16, and replaces 38
(L1Norm) under the normalization cap. v1 keeps the predeclared rule, so the
subset leaves out this harder normalization problem because of the allowlist's
wording, not because of weights. A versioned v2 rule could allow
parameter-free normalization constructors.

## Pinned definitions (`manifest.json` → `kernelbench_protocol`, `tritongym_protocol`)

| Field | KernelBench at the pinned commit | TritonGym adapter |
| --- | --- | --- |
| Reference mode | PyTorch eager `Model`, fp32 (`use_torch_compile=False`) | Same program, eager, fp32 |
| Correctness | 5 trials. Each trial reseeds and calls `get_inputs()`, checks the shape, then `torch.allclose(ref, new, atol=tol, rtol=tol)` | 5 public cases per task with the same shapes and distribution but different seeds. `compare_tree` checks structure, dtype, device, finiteness, and read-only inputs, then applies the value tolerance |
| Tolerance | fp32 1e-4; fp16/bf16 1e-2; v0/v0.1 used 1e-2 for fp32 | 1e-4 (pinned value) |
| Tolerance scaling | `torch.allclose` scales `rtol` by \|candidate\| | `rtol` scales by \|reference\| (unchanged core semantics; a test shows a case where the two disagree) |
| Input values | `torch.manual_seed` stream | Case seed `sha256('kernelbench:<commit>:<file>:<trial>')`. Same distribution, different values |
| Math mode | No TF32/matmul-precision setting; PyTorch defaults; `no_grad` | `no_grad`; defaults |
| Timing | `cuda_event`, 3 warmups, 100 trials, discard first, L2 cleared each trial, mean | Not implemented for these tasks. The shared profiler has its own protocol and has not been qualified on them |
| Timeout | 180 s per evaluation job | `check_candidate` default 30 s, unchanged |
| Metric | `fast_p` = count(correct and `t_ref/t_new > p`) / all problems | Named `tritongym_correct_and_faster_p` and `tritongym_speedup_vs_torch_eager`; never called `fast_p` or `Perf@1` |
| Oracle | None (the baseline is PyTorch) | None. No `speedup_vs_oracle` or `Perf@1` exists for these tasks |
| Allowed tools | n/a (single-shot generation upstream) | The frozen policy's TritonGym tools (public check, and the shared profiler only if enabled) under the same caps as other methods. No KernelBench scripts, prompts, or baselines, and no web access |

`kernelbench.fast_p` and `kernelbench.kernelbench_allclose` reproduce the
upstream definitions for a KernelBench-faithful report. They are pure helpers
and are not wired into any scorer.

## Subset and size policy

Rule summary (see the JSON for the exact text):

* E1: static parse.
* E2: parameter-free, implemented literally as "the only `nn` constructors are Max/AvgPool" (this also excludes the parameter-free 34 and 99; see above).
* E3: inputs are only `torch.rand`/`torch.randn` with static dims, or static scalars.
* E4: static init inputs.
* E5: tensor inputs come before scalar inputs.
* E6: the Model does not read a module constant that the reduction would change. The check follows derived constants (`total = batch_size * dim`), lambdas, and module-level functions or classes the Model reaches, transitively. None of the 100 problems changes status from this (the generated files are byte-identical).
* E7: the reduction is feasible.

The rule assigns a category by an ordered filename regex, then takes the 3
lowest problem ids per category.

Counts over all 100 level-1 problems: **21 selected, 30 eligible but not
selected (cap), 49 excluded**. Of the exclusions, 40 have E2 as their first
reason: 35 conv problems; BatchNorm (33), GroupNorm (35), and LayerNorm (40),
which have learnable weights; and InstanceNorm (34) and TripletMarginLoss (99),
which have none and are excluded only by the literal allowlist (99 also fails
E3). The other 9 are E3: 13 and 15 build symmetric or triangular
matrices, 14 uses `torch.triu`/`tril` inputs, 93 a mask, 94/96/98 scale by a
random scalar or apply softmax to the inputs, 95 uses class indices, and 100
uses ±1 targets. Each excluded or unselected problem keeps its reasons in
`manifest.json`. None was dropped silently.

The exclusions are not neutral. The subset leaves out every convolution, every
learnable normalization, and InstanceNorm, which are among the harder level-1
problems.
Report KernelBench transfer results as covering this subset only.

| id | task_id | category | KernelBench shapes | reduced shapes |
| --- | --- | --- | --- | --- |
| 1 | kb_l1_1_square_matrix_multiplication | matmul | 4096×4096, 4096×4096 | 256×256, 256×256 |
| 2 | kb_l1_2_standard_matrix_multiplication | matmul | 2048×8192, 8192×4096 | 256×256, 256×512 |
| 3 | kb_l1_3_batched_matrix_multiplication | matmul | 128×512×1024, 128×1024×2048 | 32×64×64 ×2 |
| 19 | kb_l1_19_relu | activation | 4096×393216 | 512×384 |
| 20 | kb_l1_20_leakyrelu | activation | 4096×393216 | 512×384 |
| 21 | kb_l1_21_sigmoid | activation | 4096×393216 | 512×384 |
| 23 | kb_l1_23_softmax | softmax | 4096×393216 | 512×384 |
| 24 | kb_l1_24_logsoftmax | softmax | 4096×393216 | 512×384 |
| 36 | kb_l1_36_rmsnorm | normalization | 112×64×512×512 | 14×64×16×16 |
| 37 | kb_l1_37_frobeniusnorm | normalization | 112×64×512×512 | 28×16×16×32 |
| 38 | kb_l1_38_l1norm | normalization | 32768×65535 | 512×511 |
| 41 | kb_l1_41_max_pooling_1d | pooling | 64×192×65536 | 64×48×64 |
| 42 | kb_l1_42_max_pooling_2d | pooling | 32×64×512×512 | 16×16×32×32 |
| 43 | kb_l1_43_max_pooling_3d | pooling | 16×32×128³ | 8×8×16³ |
| 47 | kb_l1_47_sum_reduction_over_a_dimension | reduction | 128×4096×4095 | 64×64×63 |
| 48 | kb_l1_48_mean_reduction_over_a_dimension | reduction | 128×4096×4095 | 64×64×63 |
| 49 | kb_l1_49_max_reduction_over_a_dimension | reduction | 128×4096×4095 | 64×64×63 |
| 89 | kb_l1_89_cumsum | scan | 32768×32768 | 512×512 |
| 90 | kb_l1_90_cumprod | scan | 32768×32768 | 512×512 |
| 91 | kb_l1_91_cumsum_reverse | scan | 32768×32768 | 512×512 |
| 97 | kb_l1_97_scaleddotproductattention | attention | 32×32×512×1024 ×3 | 16×16×16×16 ×3 |

* **Reduced pack** (`tritongym-2-kernelbench-l1-reduced-v1`): at most 262,144
  input elements per case. The rule repeatedly halves the largest scalable
  module constant and keeps odd values odd. It never scales constants that
  `get_init_inputs` uses, such as kernel sizes or `dim`. This pack is for CPU
  checks and policy plumbing. Its cases are not KernelBench's workload, and
  speed measured on them must not be reported as KernelBench speed.
* **Actual pack** (`tritongym-2-kernelbench-l1-actual-v1`): KernelBench's own
  shapes. Every task exceeds TritonGym's default 8,388,608-element limit. The
  inputs range from 33.6M elements (0.13 GB, problem 1) to 2.15G elements
  (8.6 GB fp32, problems 38 and 47–49). `materialize_case` refuses these
  cases unless a caller passes a larger `max_input_elements`. Raising the
  limit is a resource decision this adapter does not make. A check also holds
  2 reference clones, a candidate clone, and the outputs at the same time;
  check that against the 70% GPU-memory rule before running.

## Overlap with TritonGym (`overlap.json`)

The catalog is 197 entries: the pilot, development, and performance pack tasks
plus the legacy `data_v2`, `data_ood_v2`, and `data_dsl_v2` operators. Each
selected problem has scan regexes over task ids, reference symbols, and legacy
names (operator names plus the functions their PyTorch references define).
Every scan hit has a reviewed relation: `same_contract`, `close_variant`
(counted as overlapping), or `reviewed_distinct`. An unreviewed hit makes the
table `needs_review`, and a test fails.

* **Overlapping: 17 of 21.**
  * 11 have a `same_contract` match:
    * matmul 1 and 2, e.g. development/performance `matmul` and legacy `matmul`.
    * batched matmul 3, e.g. legacy `bmm_optimized`.
    * ReLU 19, e.g. legacy `relu`.
    * Softmax 23, e.g. legacy `softmax`.
    * LogSoftmax 24, e.g. pilot/development/performance `log_softmax`.
    * Mean 48, legacy `mean_reduction`.
    * Max 49, legacy `matrix_reduction`.
    * cumsum 89, legacy `chunk_cumsum_*`.
    * reverse cumsum 91, legacy `reversed_cumsum*`.
    * SDPA 97, legacy `attention_llama`.
  * 6 have only close variants: LeakyReLU 20, RMSNorm 36, Frobenius 37, L1 38,
    Sum 47, and cumprod 90.
* **Disjoint at the contract level: 4.** These are Sigmoid 21 and max pooling
  41/42/43. "Disjoint" means only that the reviewed catalog has no match. It is
  not a claim about pretraining data.
* **Family level:** 12 problems fall in a development-pack family
  (matrix_multiplication, activation, normalization, attention). 9 do not:
  pooling, reduction, and scan. Reduction and scan still overlap legacy
  operators.

These counts are a review of mathematical contracts, not a contamination test.
The 17 overlapping problems test transfer to a new source and harness. They are
not independent unseen-family tasks. Only the 3 pooling problems are new
families with no catalog match, and Sigmoid has a contract match in no catalog
entry but falls in the development activation family. Report these groups
separately.

## Tuning guard

The handoff requires a frozen policy for KernelBench and no tuning on final
results. The packs set `pack_kind: "external_transfer"`. The existing planner
(`scripts/plan_harness_experiments.build_plan`) does not read that field: given
these packs it labels every task `development` (or `selection_validation`),
the splits the policy optimizer tunes and selects on. `runner.load_plan`
accepts that plan. This branch leaves the planner, runner, and policy files
unchanged and adds `benchmark/transfer/guard.py`:

* `check_plan_not_tuning_on_transfer(plan, pack_path)` returns an error for any
  plan over an external transfer pack that has development or
  selection_validation jobs or partitions. It is **opt-in**: the optimizer and
  runner do not call it yet. Until they do, the rule is procedural. These packs
  must not go through development or selection planning, and transfer runs
  happen only after the policy, model version, caps, and prompts are frozen.
* `build_transfer_plan(pack_path, policy_path=..., model=...)` builds a not-run
  plan for a frozen policy file. It requires every task of the pack (failures
  count), binds the policy file's sha256 into the plan and every job, and labels
  jobs `external_transfer` with `tuning_allowed: false`. The policy file is any
  nonempty JSON object; it is not yet tied to the optimizer's policy format.
  No runner executes these plans: `runner.load_plan` rejects them, and a
  transfer runner is remaining work.

## Findings from the CPU work

* **Weak upstream inputs.** KernelBench feeds `torch.rand` (nonnegative)
  inputs. On every case, the identity function passes ReLU (19) and LeakyReLU
  (20) at the pinned tolerance. A test records this. The adapter keeps
  KernelBench's distribution so the task stays the KernelBench task. Report
  both tasks' correctness as weak evidence.
* **Cumprod (90) is weak as well.** `torch.cumprod` over 512 (reduced) or
  32768 (actual) uniform values underflows to zero after a short prefix. The
  task rejects an all-zero return, but a candidate that computes cumprod over
  only the first 32 columns and returns zeros elsewhere passes `check_candidate`
  on all 5 reduced cases (a test records this; an 8-column prefix fails). Such
  a candidate does about 1/16 of the work at 512 columns and about 1/1000 at
  32768. That actual-size figure is arithmetic, not a run. Report 90's
  correctness as weak evidence next to 19 and 20. Its timing cannot be trusted
  as evidence of a real cumprod kernel unless the submission is reviewed or
  checked on inputs that do not underflow; that would be a different task and
  is not implemented. The upstream input distribution is kept.
* A first draft of rule E6 treated method parameters named like module
  constants as module reads. That draft excluded LogSoftmax (24) because its
  `__init__` parameter `dim` shares a name with the shape constant `dim`. This
  was an implementation bug, not a rule change: the committed rule refers to
  module constants. It was fixed with scope-aware name resolution before
  anything was run on any task.

## Commands

All commands are CPU-only and make no model calls:

```bash
# Rebuild from the pinned checkout (refuses any other commit), or check for drift.
CUDA_VISIBLE_DEVICES="" python scripts/build_kernelbench_pack.py
CUDA_VISIBLE_DEVICES="" python scripts/build_kernelbench_pack.py --check

# CPU reference smoke on the 21 reduced tasks (105 cases); the report goes outside the repo.
CUDA_VISIBLE_DEVICES="" python scripts/build_kernelbench_pack.py --cpu-smoke \
  --report /nvme2n1/yichen/tritongym-evidence/reports/kernelbench-l1-reduced-cpu.json

# Tests
CUDA_VISIBLE_DEVICES="" python -m pytest tests/ci/test_kernelbench_transfer.py -q

# Re-obtain the pinned source if needed (data only; do not run its scripts).
git clone --depth 1 https://github.com/ScalingIntelligence/KernelBench.git \
  /nvme2n1/yichen/tritongym-evidence/external/KernelBench   # HEAD must be 423217d9…
```

What has actually run:

* The CPU smoke above: `all_healthy=True`, 21 tasks, 105 cases, torch
  2.10.0+cu128 on CPU. Every task rejects an all-zero return.
* The 36 tests in `tests/ci/test_kernelbench_transfer.py` (including the rebuild comparison against the pinned clone).
* `check_candidate` on CPU for ReLU, LogSoftmax, Max-reduction, and a
  `ModelNew`-format MaxPool1d candidate.
* `build_transfer_plan` on the reduced pack with a placeholder policy file:
  63 not-run jobs for 21 tasks × 3 methods, all labelled `external_transfer`.
  `runner.load_plan` rejects that plan (it accepts only development/selection
  plans). `check_plan_not_tuning_on_transfer` rejects the planner's ordinary
  plan over the same pack.

## What remains (requires a GPU or live models)

1. **GPU reference check (reduced pack).** Run
   `python -m benchmark.taskpacks.cli validate --pack benchmark/transfer/kernelbench/level1_reduced.json --device cuda --output <evidence dir>`
   on the lab GPU, then record `gpu_reference_checked` per task.
2. **Actual-size decision and GPU reference check.** Decide whether to pass a
   larger `--max-input-elements` for `level1_actual.json` or to define a
   GPU-scale intermediate size with a written rule. Check memory against the
   70% rule. Run `validate --device cuda` before any timing.
3. **Timing.** Either qualify the shared TritonGym profiler on these tasks
   (bias measurement as in the GPU qualification docs) for
   `tritongym_speedup_vs_torch_eager`, or run KernelBench's own timing protocol
   on frozen submissions for a faithful `fast_p`. Keep the two separately
   named. No oracle exists, so there is no `Perf@1` here.
4. **Frozen-policy runs.** Freeze the policy, model version, caps, and prompts
   before viewing any KernelBench result. Plan with `build_transfer_plan`. A
   runner that executes `external_transfer` plans, and a call to
   `check_plan_not_tuning_on_transfer` inside the optimizer's planning path, are
   not implemented. Run all 21 tasks (failures count as
   failures) and report overlapping and disjoint problems separately.
5. **Optional extensions.** These need new rule versions and do not change v1:
   * a weights-as-inputs path for conv and normalization (E2);
   * an E2 allowlist that admits parameter-free constructors such as
     `InstanceNorm2d` with default arguments (34 would then replace 38);
   * an input-domain path for E3 problems (triangular, mask, index, and
     probability inputs).
