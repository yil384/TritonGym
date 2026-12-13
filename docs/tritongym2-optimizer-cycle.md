# Matched optimizer cycle: frozen manifest and pre-run checks

A *cycle* runs the [bounded policy optimizer](tritongym2-policy-optimizer.md)
once for `typed` and once for `dynamic` under identical conditions, so the two
methods can be compared before and after optimization. One `cycle.json`
freezes the whole experiment and pins every other file by hash.
`scripts/optimizer_cycle.py` builds and checks it. Neither command calls a
model, an evaluator, or the GPU.

Nothing here has been run with a live model.

## What a cycle fixes

| Item | First cycle |
| --- | --- |
| Tuning tasks (development split) | `add`, `log_softmax`, `matmul` |
| Policy-selection tasks (selection split) | `dequantize_rowwise`, `token_attn_llama2` |
| Reserved for final evaluation, never scheduled | `segmented_sum`, `cache_transform`, `embedding`, `paged_kv_cache_update`; KernelBench |
| Search, per method | 1 round, 2 proposals, 1 finalist |
| Repeats | 3 per task |
| Per-run limits | 10 model calls, 10 evaluation batches, 3 profile calls |
| Editable fields, both methods | `prompts.system`, `prompts.dynamic_guidance` (one guidance paragraph) |
| Frozen | controller logic and every controller setting, including `dynamic`'s `recent_history_window` |
| Objective | `public_correct_and_eligible_task_rate`, with no drop in public correctness |
| Speed | diagnostic only |

With four candidates per method (initial, manual, two proposals) this is at
most 36 tuning runs and 12 selection runs per method: 480 inner model calls,
144 profile calls, and 2 outer model calls.

## Rules recorded in the manifest

- Only tuning traces are shown to the outer model. Selection-task traces are
  never read for prompt editing.
- Selection tasks choose the final policy. Their results are selection data
  and are not presented as untouched test results.
- The three tuning tasks were also used to design the typed controller, so
  they are tuning tasks only.
- `prior_use_of_selection_tasks` records whether either selection task was
  used locally before the freeze.
- **Timing qualification.** The split manifest requires selection tasks to be
  admitted through `timing_qualified`. A cycle may waive that one status, and
  only while speed does not screen, select, or promote a policy. The waiver
  and its reason are written in `admission`. `gpu_reference_checked` and
  `gpu_oracle_checked` cannot be waived, and a speed objective cannot be
  combined with the waiver.

## Build

```bash
CUDA_VISIBLE_DEVICES="" python scripts/optimizer_cycle.py build \
  --output experiments/<name> --name <name> --frozen-on <YYYY-MM-DD> \
  --tuning add log_softmax matmul \
  --selection dequantize_rowwise token_attn_llama2 \
  --oracle add=examples/experiments/oracles/add.py ... \
  --qualification-evidence <GPU oracle evidence file>
```

It writes, in one new directory: the default and manual policy of each
method (the manual policy changes only the guidance paragraph), one plan and
one optimizer manifest per method, the shared profile configuration, and
`cycle.json`. It refuses a task outside its split, a missing oracle, and an
existing output directory. A frozen cycle is never rebuilt in place.

## Check before any live run

```bash
CUDA_VISIBLE_DEVICES="" python scripts/optimizer_cycle.py check --cycle experiments/<name>/cycle.json
```

Exit status 0 means ready, 1 means refused. The check:

- recomputes the hash of the pack, the split manifest, both plans, both
  optimizer manifests, the profile configuration, and its evidence file;
- validates both optimizer manifests with the optimizer's own loader;
- runs the split manifest's `check_plan` on each plan, confirms each declared
  task runs exactly the declared number of times in the right stage, and that
  no reserved task is scheduled;
- confirms both methods have the same objective, search, editable fields,
  budgets, trace context, tasks, and per-run limits;
- reads `benchmark/taskpacks/admission.json` and refuses any task that lacks
  a status its split requires, apart from the recorded waiver.

The check does not bind the model command line. The inner and outer model
settings in `cycle.json` are the declared settings; the run records what was
actually used in each `identity.json` and in `optimizer.json`.

## First cycle: `experiments/rsi-cycle1/`

Frozen on 2026-12-12. `check` reports `ready`.

- Oracles for the two selection tasks are
  `examples/experiments/oracles/dequantize_rowwise.py` and
  `token_attn_llama2.py`. Both read their inputs through strides and make no
  host-side copy.
- On the lab H100 (2026-12-13, Triton 3.6.0) both passed every public case
  through `gpu_validate --oracle-dir`, and a self-profile through the shared
  scorer reported `eligible_under_runtime_policy_v1` with CUDA kernel events
  on every case. Evidence:
  `benchmark/taskpacks/evidence/development-gpu-oracles-485ad41.json` and
  `development-selection-oracle-eligibility-485ad41.json`. `admission.json`
  records `gpu_oracle_checked` for both tasks.
- The timing in that self-profile used permissive smoke settings and is not a
  timing qualification. `timing_qualified` stays false and is waived for this
  cycle as described above.
- `prior_use_of_selection_tasks` is "none".

## Not yet done

- No live optimizer run. The model command line (provider, model, temperature,
  output cap, thinking switch) must match `inner_model` and `outer_model` in
  `cycle.json`.
- Timing qualification of the selection tasks, needed before speed is used
  for selection.
