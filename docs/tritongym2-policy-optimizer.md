# TritonGym 2.0 bounded policy optimizer

This document covers handoff Section 5, the "P1 Bounded policy optimizer"
backlog row, and research-protocol hypothesis 3. **No live optimizer run has
been executed.** Everything below has been run only with scripted (offline)
inner and outer models on CPU. Those runs test the wiring and do not measure
model quality.

## What "RSI" means here

Here, "RSI" means *bounded, trace-driven optimization of a versioned policy
configuration*. An outer model reads development-split traces. It may then
propose edits to prompt text segments and a few bounded controller settings.
It is **not** unrestricted recursive self-improvement:

- The optimizer cannot change the evaluator, tasks, references, splits,
  metrics, objective, tool contracts (the dynamic action protocol and the
  profiling-tool text), or resource limits. Changing any of these is
  benchmark work that needs a new evaluation version and a rerun.
- Search is finite. It runs at most 2 rounds with at most 3 proposals per
  round, using budgets declared before execution.
- The optimizer never edits controller code. Code-level search is a later
  extension. It requires restricted editable files, regression gates, and a
  Meta-Harness-style code-search baseline.

## Policy configuration (`benchmark/experiments/policy_config.py`)

A policy configuration is a JSON object. Validation checks every field and
range before any model or evaluator call:

| Field | Allowed values |
| --- | --- |
| `schema_version` | `1` |
| `kind` | `"tritongym_policy_config"` |
| `name` | `[A-Za-z0-9][A-Za-z0-9_.-]{0,63}`; a label that is not hashed |
| `method` | `dynamic`, `fixed`, `resampling`, `typed` |
| `description` | string of at most 2000 characters; not hashed |
| `prompts.system` | 1–8000 characters. Base system text. The default differs for `typed` (`policy_config.TYPED_SYSTEM`) |
| `prompts.dynamic_guidance` | 0–4000 characters. When nonempty, it is appended after a newline to the dynamic or typed system text, after the tool descriptions |
| `prompts.task_instruction` | 1–2000 characters. Prefix of the task prompt (fixed and resampling) |
| `prompts.revision_instruction` | 1–2000 characters. Prefix that introduces earlier feedback (fixed) |
| `prompts.last_issue_prefix` | 1–500 characters. Prefix for the last response issue (fixed) |
| `controller.recent_history_window` | integer 0–8. Number of history entries shown to the dynamic policy |
| `controller.revision_history_window` | integer 1–4. Feedback entries shown to the fixed policy (1 = original single object) |
| `controller.profile_after_correct` | boolean. Fixed/resampling profile-after-correct schedule |
| `controller.profile_min_remaining_model_calls` | integer 0–100. Gate for that schedule |

The combined length of all prompt segments is capped at 16,000 characters.
Prompt segments cannot contain control characters other than tab and
newline. `policy_sha256` is the canonical SHA-256 of
`{schema_version, method, prompts, controller}`.

Each method reads only some fields (`policy_config.ACTIVE_FIELDS`, checked
against `run_policy` request-for-request by a CPU test):

| Method | Prompt fields read | Controller fields read |
| --- | --- | --- |
| `dynamic` | `system`, `dynamic_guidance` | `recent_history_window` |
| `fixed` | `system`, `task_instruction`, `revision_instruction`, `last_issue_prefix` | `revision_history_window`, `profile_after_correct`*, `profile_min_remaining_model_calls`* |
| `resampling` | `system`, `task_instruction` | `profile_after_correct`*, `profile_min_remaining_model_calls`* |
| `typed` | `system`, `dynamic_guidance` | none |

\* Read only when the public profiling tool is enabled; the min-remaining
gate is read only while `profile_after_correct` is true.
`effective_sha256(config, profiling=...)` hashes the configuration with every
unread field reset to its default; two configs with equal effective hashes
send identical model requests.

- `examples/policies/initial.json` is the frozen starting policy (dynamic):
  `6e42776bd2ca1dcb885c220278d15b9b2372c086e76cca1f25bc0769705a95df`.
  Tests check that running it gives the same prompts, traces, identities,
  `experiment.json` bytes, and comparison signatures as running without a
  config, for all three methods, on the scripted smoke.
- `examples/policies/manual.json` is the manually tuned anchor. It adds
  diagnosis and stop guidance and uses `recent_history_window: 4`. It was
  written before any optimizer run and **has not been evaluated**.
- `policies.run_policy(method, session, config=None)`: `None` and any
  default-equivalent config behave exactly as before.
- `runner --policy-config PATH` / `execute_plan(..., policy_config=...)`
  normalizes a default-equivalent config to `None`. Plan IDs, run IDs,
  identities, and the CI smoke therefore do not change. A non-default config
  adds `policy_config` and `policy_config_sha256` to run metadata, adds
  `policy_config_sha256` to `experiment.json` and to the report's comparison
  signature, and must match every planned method. The report rejects a
  tampered or default-labeled config identity.

## Optimizer manifest

The manifest, plan, anchors, and budgets are all validated before any call.
Paths are relative to the manifest file. Example:
`examples/policies/offline-smoke-manifest.json`.

```json
{
  "schema_version": 1, "kind": "tritongym_policy_optimizer_manifest",
  "name": "offline-smoke", "method": "dynamic",
  "plan_id": "<plan fingerprint>", "pack_sha256": "<pack hash>",
  "anchors": {"initial": {"path": "initial.json", "policy_sha256": "..."},
              "manual":  {"path": "manual.json",  "policy_sha256": "..."}},
  "search": {"rounds": 2, "proposals_per_round": 2, "finalists": 1},
  "screening_run_ids": ["<development-split run ids>"],
  "selection_run_ids": ["<selection_validation-split run ids>"],
  "objective": {"name": "public_all_case_correct_task_rate"},
  "correctness_constraint": "no_public_correctness_regression_vs_incumbent",
  "tie_rule": "keep_incumbent",
  "budgets": {"screening": {"max_model_calls": 24, "max_evaluation_batches": 24,
                            "max_individual_case_checks": 96, "max_profile_calls": 0},
              "selection_validation": {"max_model_calls": 4, "max_evaluation_batches": 4,
                                       "max_individual_case_checks": 16, "max_profile_calls": 0},
              "outer": {"max_outer_model_calls": 4}},
  "profiling": null,
  "trace_context": {"max_runs": 4, "max_characters_per_run": 4000}
}
```

Validation enforces these rules:

- `rounds` ≤ 2, `proposals_per_round` ≤ 3, and
  1 ≤ `finalists` ≤ 1 + rounds × proposals.
- The plan is pinned by `plan_id` and `pack_sha256`, and every plan job must
  use the manifest method.
- Screening IDs must be `development`-split jobs. Selection IDs must be
  `selection_validation`-split jobs, as recorded in the validated plan.
- The `initial` anchor must be the default policy, and `manual` must differ
  from it in a field the method reads (effective hash).
- Each stage budget must cover its required evaluations. Screening must cover
  the 2 anchors. Selection must cover the incumbent plus the finalists. Each
  evaluation costs the summed per-job limits of that stage, plus the profile
  cap when profiling is enabled.
- The objective is either `public_all_case_correct_task_rate` or
  `public_correct_and_faster_task_rate` with one `speedup_threshold` ≥ 1.
  The faster objective also requires `profiling`, which contains a
  `config_path` and hash-pinned `qualification_evidence`. Weighted mixes of
  time, tokens, and calls are rejected.
- A third objective, `public_correct_and_eligible_task_rate`, takes no
  parameters and also requires `profiling`. A run succeeds only if its
  submission is public-correct **and** the latest profile of that submission
  reports `candidate_correctness: true` and
  `triton_eligibility: eligible_under_runtime_policy_v1`, which the scorer
  sets only after every public case passed the runtime eligibility policy.
  An unprofiled, inconclusive, or ineligible submission is a failure. Timing
  stability (`qualified`) is not required, so this objective can be used
  before a task is timing-qualified; speed stays diagnostic.
- Optional `editable_fields` (`{"prompts": [...], "controller": [...]}`)
  narrows what the optimizer may change to a subset of the fields the method
  reads. A proposal that edits any other active field is rejected as
  `frozen_field:<section>.<name>`, the outer model is shown only the narrowed
  surface, and the `manual` anchor may not differ from `initial` in a frozen
  field. Without it the whole active surface stays editable, as before.

Objectives are exact fractions. Repeats are averaged within each task, then
tasks are averaged. Failed, evaluator-error, and model-error runs count as
failures in the objective; evaluator and model errors additionally make a
promotion comparison inconclusive (see step 6).

## Procedure (`benchmark/experiments/optimizer.py`)

1. The frozen initial policy and the manual anchor are screened on the
   development jobs.
2. Each round takes the best screening policy as its parent. Candidates whose
   screening contains an evaluator error or a model error (every model call
   of a run failed) rank after all clean candidates. Ties go to the
   earlier, simpler candidate, so the initial policy wins a tie. The outer
   model receives the parent config, the editable-surface schema, the
   parent's development objective, and summaries of **its development
   traces only**. `development_trace_context` refuses any run that is not a
   screening job in the development split. Selection traces are never read.
   Profile events in that summary carry `status`, `qualified`,
   `triton_eligibility`, and `speedup_vs_oracle`.

   The request names only the editable fields. The system text lists them
   and gives a response format built from them, so a run that freezes every
   controller setting never shows a `controller` object to fill in. The
   parent policy is shown as `parent_policy_editable_fields`, with the values
   of those fields only. `editable_surface` omits an empty `controller`
   section.

   A proposal slot is an *attempt*: it uses one outer call whether or not the
   response is valid, and `proposals_per_round` is the number of attempts. An
   invalid attempt is not replaced. The next attempt in the round sees every
   earlier one under `earlier_proposals_this_round`, with its
   `rejection_reason` and a plain `validation_feedback` sentence that states
   the problem and lists the editable fields. Validation is unchanged.
3. Each proposal records:
   - parent hash
   - raw outer response
   - motivation
   - parsed proposal
   - outer-call usage
   - status

   The following are retained and not evaluated: failed calls, invalid JSON,
   unknown fields, out-of-range values, duplicates (same `policy_sha256` *or*
   same effective hash as an earlier candidate), edits to a field the
   manifest method does not read (`inert_field:<section>.<name>`; the outer
   model is shown only the method-specific surface), and immutable-surface
   edits (for example `budgets`, `limits`, `evaluator`, `splits`, `metric`,
   `tools`, `method`, `controller.max_model_calls`). Once the outer cap is
   reached, remaining slots are recorded as `not_generated`.
4. Every valid proposal runs on the same screening jobs with the same
   per-run limits. Inner runs go through `runner.execute_plan` and
   `ExperimentSession`; there is no second evaluator. Before each
   evaluation, the stage's full reservation is checked against what is left
   of the declared budget. A candidate that does not fit is recorded as not
   evaluated.
5. The incumbent and the predeclared number of finalists, in screening-rank
   order, run on the selection-validation jobs.
6. Promotion requires that both runs finished without evaluator errors or
   model errors (`inconclusive_evaluator_error` / `inconclusive_model_error`
   otherwise; infrastructure failures are not policy evidence), that
   the candidate's public-correctness rate is at least the incumbent's, and
   that the frozen objective **strictly** improves. Ties keep the incumbent.
   All comparisons and rejected candidates are stored.
7. `selected_policy.json` is written and frozen (`final_evaluation: "not_run"`).
   Final or private evaluation runs separately with
   `runner --policy-config selected_policy.json`.

### Cost accounting

Every outer call goes into `outer/call-NNNN.json`, including failed calls
and calls whose proposal was rejected. Each record holds the request hashes,
the prompt file, the raw response, token usage, and wall time. These records
are summarized in `outer_ledger.json`. Unknown provider tokens stay `null`.
The result lists costs separately:

- `costs.outer_search.outer_model`: the outer ledger.
- `costs.outer_search.inner_development_evaluation`: actual screening and
  selection usage, including model calls, batches, case checks, and profile
  calls.
- `costs.deployment_per_run`: per-run usage for the selected policy and the
  incumbent on selection jobs.
- `amortization`: the objective delta and total search model calls, plus a
  break-even task count under the stated equal-call assumption. The count is
  `null` when it is undefined, for example when the incumbent solved
  nothing.

### Resume and identity

`optimizer.json` pins:

- the manifest and its hash
- the plan hash
- the anchor hashes
- source hashes (all `benchmark/experiments/*.py`, the planner, and this CLI)
- the outer backend identity
- the mode, device, timeout, and reservations

`--resume` reuses saved outer calls, after checking their request hashes,
and completed inner runs, and it rewrites identical evidence. A changed
configuration is rejected. An interrupted outer call leaves a `.started`
marker, and the optimizer refuses to repeat that call silently.

## Commands

Offline wiring smoke (CPU, scripted inner and outer models; tested in
`tests/ci/test_policy_optimizer.py`):

```bash
python scripts/plan_harness_experiments.py --model scripted-smoke --methods dynamic \
  --repeats 1 --max-model-calls 2 --max-evaluations 2 \
  --validation-families normalization --output reports/opt-smoke-plan.json
python scripts/optimize_policy.py --manifest examples/policies/offline-smoke-manifest.json \
  --plan reports/opt-smoke-plan.json --output reports/opt-smoke \
  --provider scripted --fixture examples/experiments/offline-candidates.json \
  --outer-provider scripted --outer-fixture examples/policies/offline-outer-proposals.json \
  --device cpu            # add --execute to run; without it, only validates and prints reservations
```

In that smoke, all policies tie because the scripted inner model ignores
prompts, so the incumbent is kept. Outer responses are parsed as strict JSON first, so guidance text that
mentions code fences is accepted; a single fenced JSON block is also
accepted. The outer fixture produces one valid
proposal, one budget-change proposal (rejected), one failed call, and one
invalid JSON response.

A live run uses `--provider deepseek|anthropic --outer-provider ... --outer-model EXACT_VERSION`
and `--device cuda`. API keys are read only from the configured environment
variables.

## Not yet run (needs live models, GPU, or decisions)

- **Live optimization.** No outer or inner model has been called. A live run
  needs:
  - the 27-run pilot to finish
  - a frozen family split with ≥1 selection family that has scheduled jobs
  - predeclared budgets sized from pilot costs
  - an approved outer-model allocation
- **Faster-than-threshold objective.** This objective is gated on profiling
  qualification evidence. The optimizer checks only that the evidence file
  exists and matches its hash; whether that evidence actually establishes
  qualification is a manual gate.
- **Baselines and transfer.** Neither has been implemented or run. Still
  needed: a GEPA-style reflective prompt-optimization baseline, an
  AFlow-style offline workflow selection, and held-out-family or
  KernelBench transfer of the frozen selected policy.
- **Eligibility objective.** Implemented and unit-tested with scripted
  profile reports. It has not been used in a live run. See
  [the optimizer cycle](tritongym2-optimizer-cycle.md) for the pre-run
  checks a matched `typed`/`dynamic` cycle must pass.
- **Fixed-method coverage.** `fixed` and `resampling` configs are validated
  and runnable, but the optimizer's editable surface has been exercised
  mainly on `dynamic`.
