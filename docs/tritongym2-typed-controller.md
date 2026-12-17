# Typed state/action controller

`benchmark/experiments/typed_controller.py` adds an opt-in method, `typed`, on
the shared `ExperimentSession`. It is the handoff's "dynamic controller
refinement": the controller, not the model, classifies each checked candidate
into an evidence state, offers only the actions that fit that state, and picks
the final submission by a fixed rule.

It is a frozen starting controller for comparison with `dynamic`, `fixed`,
`resampling`, and Leader-SS. It uses the same session, tools, caps, and public
feedback as every other method. The results below are a nine-run development
pilot, not evidence that it is a better harness.

## Why a separate method

The December 1 pilot of the four existing methods (same model, caps, and
operators as below) showed three problems in `dynamic`:

1. **Selection.** `dynamic` and `fixed` submitted a Triton-ineligible kernel in
   four runs where an eligible one had already been checked. Their rule ranks
   a qualified profile, so an ineligible and an untimed-eligible candidate tie.
2. **Context.** `dynamic` puts full profile reports into its history. They
   averaged 43,308 characters; the facts a decision needs fit in about 271.
3. **Free-form actions.** `evaluate` covers repair, eligibility fixes, and
   optimization, so a trace does not say what a step was trying to do.

`typed` is added beside `dynamic` instead of replacing it, so the default
27-run plan and its hash are unchanged.

## States

`classify` maps a candidate's latest public evidence to one state. Missing
evidence is its own state, never a zero.

| State | Meaning |
| --- | --- |
| `failed` | Latest public check is not all-correct. |
| `invalidated` | A profile found incorrect repeated-call output. |
| `correct_unprofiled` | Correct; eligibility and speed unknown. |
| `profile_inconclusive` | Profiled; eligibility not established either way. |
| `ineligible` | Correct; a profile observed a Triton-eligibility violation. |
| `eligible_untimed` | Correct and eligible on every case; no qualified timing. |
| `timed` | Correct, eligible, with a qualified speedup versus the oracle. |

Run offline against all 89 profile reports from the December 1 pilot, these
states matched every report: 67 ineligible, 10 timed, 12 eligible with
unstable timing.

## Actions

One model response is one charged model call. It carries the action and, for a
write action, the complete source, so repair and optimization are generation
intents and not extra calls.

| Action | Legal when | Effect |
| --- | --- | --- |
| `new_approach` | An evaluation batch remains. | Check new source written from scratch. |
| `repair` | Base is `failed` or `invalidated`. | Check a fix of the base. |
| `make_eligible` | Base is `ineligible`. | Check a version without the listed violation. |
| `optimize` | Base is correct and not `ineligible`. | Check a faster version. |
| `profile` | Candidate is correct, not yet conclusively profiled, and a profile call remains. | Profile an existing candidate. |
| `stop` | Always. | End the run. |

A base must be one of the candidates whose source is shown (the current best
and the latest). The base's state fixes the single write intent allowed on it.
A write action may set `profile_if_correct` to profile the new candidate in the
same turn. Every decision records `reason` (a hypothesis) and `expect` (the
observation that would confirm it). An invalid or illegal response consumes
its model call and never reaches a tool.

There is no `select` action. The controller submits the best candidate by:
public correctness, then eligibility (eligible, unknown, ineligible), then
timed over untimed, then speed with a 5% margin, then the earliest candidate.

The model sees a compact JSON state: remaining budgets, one summary row per
candidate (state, failed cases or eligibility problems, speedup), the two
sources it may build on, and the legal actions.

## Frozen identity

`FROZEN_CONFIG` holds the prompts, selection rule, state view, and the version
2 switches. `controller_identity()` hashes it. The runner stores the result as
`identity.metadata.typed_controller` for `typed` jobs only, and the first
trace action of every run is `typed_controller_started` with the same hash.
Version 2 is `4e369555b73cf0d52cd9485aaafec629e523cd4dfd5e161db989abffa8f51d25`.
Version 3 is `53f830695a840650606c624facdab47cea02d4d2503544ee9582c88da3718cd5`.

### Version 3: failure details keep both ends

The state shows each failed case with a bounded `detail`. Version 2 kept the
first 300 characters. A Triton compile error has the source location first,
then the quoted source, then the caret and the exception, so a message longer
than 300 characters lost the exception. In optimizer cycle 1 and its
confirmation runs, two `typed` runs on `token_attn_llama2` failed every
attempt with `TypeError` at a `sqrt` of a tensor argument. The messages were
417 to 481 characters, the model never saw the exception, and it changed
unrelated code until the budget ran out.

Version 3 bounds a detail to 400 characters. A detail that fits is unchanged.
A longer one keeps its first 100 characters and its last 260, with
`...[N characters omitted]...` between them. Nothing else changed. The policy
configuration hashes of `typed` are unchanged, because the state view is not
part of a policy configuration.

Results recorded with the version 2 hash (the pilot of 2026-12-04, optimizer
cycle 1, and the confirmation runs of 2026-12-16) were produced before this
change and are not comparable run-for-run with version 3 results. No run has
been made with version 3.

## What the policy optimizer may edit

A policy configuration with `"method": "typed"` may change two prompt
segments and nothing else:

| Field | Effect |
| --- | --- |
| `prompts.system` | Replaces the base system text. Default: `policy_config.TYPED_SYSTEM`. |
| `prompts.dynamic_guidance` | When nonempty, appended after a newline at the end of the system text, after the action and profiling protocols. Default: empty. |

The action protocol, profiling-tool text, states, selection rule, state view,
and the version 2 switches stay in `FROZEN_CONFIG` and cannot be edited. No
controller field is read; an edit to any other field is rejected by the
optimizer as inert. This is the same kind of surface `dynamic` has.

The default configuration is the frozen controller: it sends byte-identical
model requests and is normalized to "no configuration", so run identities do
not change. A non-default configuration is recorded as `policy_config` and
`policy_config_sha256` in the run metadata next to the unchanged
`typed_controller` hash, so a tuned run cannot be mistaken for the frozen one.

No optimizer run on `typed` has been executed with a real model. One CPU test
runs the bounded optimizer on `typed` with scripted inner and outer models.
A fair comparison must give `dynamic` the same optimizer budget.

## Trace records

| Action | Content |
| --- | --- |
| `typed_decision` | Action, `reason`, `expect`, subject and its state, legal actions, best candidate before the step. |
| `typed_observation` | Resulting state of the candidate after the check or profile. |
| `invalid_decision` | Why a response was rejected. |
| `typed_selection` | Submitted candidate, its state, and every candidate's state. |

These are the inputs a later process-scoring experiment would need. No process
score is computed here.

## Version 1 to version 2

Version 1 (`cec0bc6`) was run first. Its nine traces showed two flaws, fixed in
version 2 (`1eedaf8`):

| Flaw seen in version 1 | Version 2 change |
| --- | --- |
| The model resubmitted byte-identical source. The session drops a candidate's profile on re-check, so a known-ineligible kernel became `correct_unprofiled` and was submitted (4 of 9 runs). | `reject_already_checked_source`: identical source is rejected without a check and the model is told which candidate it duplicates. |
| The profile budget was gone by about step 5, so 5 of 9 submissions had no profile. | `reserved_final_profile_calls: 1`: one profile call is held back; if the would-be submission is `correct_unprofiled`, it is profiled and selection runs again. |
| The model optimized candidates whose eligibility was unknown. | `require_profile_before_building_on_unprofiled`: while profile calls remain, an unprofiled candidate must be profiled before it can be a base. |

## Pilot results

Setup, identical for every row: performance pack (`add`, `log_softmax`,
`matmul`), three repeats, `deepseek-flash`, 10 model calls, 10 evaluation
batches, 3 profile calls, example oracles, `matched_replay_v1` timing, one
H100, Python 3.13.9, torch 2.10.0+cu128, Triton 3.6.0, hidden reasoning
disabled, temperature 0.7, 4096 output tokens.

| Method | Correct | Eligible | Model calls | Batches | Input tokens | Output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dynamic` | 9/9 | 3/9 | 87 | 64 | 1.19M | 66k |
| `fixed` | 9/9 | 3/9 | 90 | 77 | 0.95M | 167k |
| `resampling` | 9/9 | 4/9 | 90 | 60 | 0.33M | 150k |
| Leader-SS | 7/9 | 1/9 | 84 | 36 | 0.19M | 122k |
| `typed` v1 | 9/9 | 2/9 | 90 | 83 | 0.51M | 72k |
| `typed` v2 | 9/9 | 5/9 | 87 | 72 | 0.51M | 74k |

"Eligible" means the submitted kernel was observed eligible on every case.

Submitted kernel per `typed` v2 run:

| Operator | Run 1 | Run 2 | Run 3 |
| --- | --- | --- | --- |
| `add` | eligible, timing unstable | unprofiled | ineligible |
| `log_softmax` | unprofiled | unprofiled | timed, 1.14x |
| `matmul` | timed, 3.88x | timed, 4.24x | timed, 5.71x |

In all five v2 runs where an eligible candidate existed, it was submitted. The
`log_softmax` kernel is the only eligible one from any method (the four
baselines: 0 of 12). Version 2 rejected 11 responses as already-checked
source, 6 of them in one `matmul` run. Version 1 had no invalid JSON in 90
calls.

### Limits of this evidence

- Version 2 was changed after seeing version 1 fail on these same three
  operators. The 2-to-5 change is development evidence, not a held-out result.
- With three runs per operator, 5/9 against 3/9 or 4/9 is within chance.
- Three v2 submissions are unverified: the final check found the first choice
  ineligible and no profile call was left for the fallback.
- `matched_replay_v1` is not an approved timing method, and the server was
  shared. Speedups are diagnostic.
- The baseline rows come from the December 1 pilot, run three days earlier.

## Running it

`typed` is scheduled only when requested:

```bash
python scripts/plan_harness_experiments.py \
  --pack benchmark/taskpacks/performance.json --model deepseek-flash \
  --methods typed --repeats 3 --max-model-calls 10 --max-evaluations 10 \
  --output reports/typed-plan.json

python -m benchmark.experiments.runner \
  --plan reports/typed-plan.json --output reports/typed-runs \
  --pack benchmark/taskpacks/performance.json \
  --profile-config <profile config with 3 profile calls> \
  --check-timeout 600 --provider deepseek --device cuda \
  --max-output-tokens 4096 --temperature 0.7 --execute
```

The pilot also passed `--thinking disabled`, which needs
[PR #23](https://github.com/yil384/TritonGym/pull/23). The controller itself
does not depend on it.

The scripted provider supports `typed` for offline smoke runs. Tests are in
`tests/ci/test_typed_controller.py`.
