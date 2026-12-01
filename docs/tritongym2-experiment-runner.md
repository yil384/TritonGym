# Public harness execution and experiment handoff

This runner connects the versioned task pack, three executable starting
policies, model transports, budget accounting, and saved evidence. It supports
public correctness experiments. Triton eligibility, stable GPU timing, private
final evaluation, and outer-loop policy optimization remain separate stages.

```mermaid
flowchart TD
    P["Pinned experiment plan"] --> R["Runner and identity checks"]
    R --> C["Dynamic, fixed, or resampling policy"]
    C --> S["Budgeted public session"]
    S --> M["Single-attempt model transport"]
    S --> E["Isolated public correctness check"]
    M --> C
    E --> C
    S --> T["Durable trace and frozen source"]
    T --> V["Validated result and summary"]
```

## What the policies do

| Method | Behavior | Feedback available to generation |
| --- | --- | --- |
| `fixed` | Repeatedly generate, check, and revise within the same hard caps. | Previous candidate and its public-case feedback. |
| `resampling` | Generate independent candidates from the original task prompt. | No earlier candidate or verifier feedback in subsequent generation prompts. |
| `dynamic` | A model chooses `evaluate`, `restart`, `select`, or `stop` through validated JSON. | Remaining resources, recent public trajectory, and the best checked candidate's hash. |

Dynamic `evaluate` includes complete candidate source in the decision, so one
model response can choose and propose a candidate. `restart` clears visible
trajectory feedback while retaining consumed resources and the best checkpoint.
`select` can choose only code already checked in that run. Invalid decisions
consume their model call and never become tool invocations.

Selection uses all-case public correctness, then number of correct public
cases, then the first candidate in a tie. A later failed recheck of the same
source replaces its earlier evidence. Dynamic selection can explicitly choose
a different checked candidate; that choice and its outcome are recorded.
The fixed and resampling schedules continue to their caps instead of issuing
dummy calls to equalize another method's actual usage.

These are initial policies for a controlled comparison, not evidence of an
optimized or superior harness. The legacy Leader is not silently substituted
with one of them; a Leader plan needs a shared-session adapter before execution.

## Offline smoke: no credentials or model requests

The fixture deliberately provides an incorrect candidate followed by a correct
PyTorch stand-in. It exercises real CPU checking, failure feedback, selection,
artifacts, and recovery; its outputs do not measure model or method quality.

```bash
python scripts/plan_harness_experiments.py \
  --pack benchmark/taskpacks/development.json --model scripted-smoke \
  --repeats 1 --max-model-calls 2 --max-evaluations 2 \
  --output reports/smoke-plan.json

python -m benchmark.experiments.runner \
  --plan reports/smoke-plan.json --output reports/experiment-smoke \
  --provider scripted --fixture examples/experiments/offline-candidates.json \
  --device cpu --execute
```

This schedules three tasks by three policies: nine runs, up to eighteen model
fixture calls and eighteen evaluation batches. Every task has four public
cases. CI runs this path and publishes the evidence with its test artifacts.
All reports are labeled `offline_smoke`, with Triton eligibility and timing
still unchecked/unmeasured.

## First live connection check

Use a CUDA-enabled lab environment and an approved model/API key. Configure the
key through the lab's secret setup or environment; never commit its value.
The built-in transports read `DEEPSEEK_API_KEY` or `ANTHROPIC_API_KEY` at call
time. `--api-key-env` selects a different environment variable, and
`--base-url` supports a lab endpoint using the corresponding API format.
Compatibility with a particular lab gateway must be tested on that gateway.

First make a deliberately small plan using an exact available model ID:

```bash
python scripts/plan_harness_experiments.py \
  --pack benchmark/taskpacks/development.json --model YOUR_EXACT_MODEL_VERSION \
  --operators add --methods fixed --repeats 1 \
  --max-model-calls 2 --max-evaluations 2 \
  --output reports/connection-plan.json

python -m benchmark.experiments.runner \
  --plan reports/connection-plan.json --output reports/connection-run \
  --provider deepseek --device cuda --max-output-tokens 4096
```

Without `--execute`, the command validates configuration and does not call a
provider or create run artifacts. Add `--execute` for the actual small test.
Use `--provider anthropic` for the Messages API. Its default compatibility
version is explicitly `2023-06-01`; `--api-version 2026-10-21` uses that API
version and requires omitting `--temperature`. Requested settings, returned
model names, and available token usage are saved. Unsupported requested seeds
are rejected rather than treated as reproducibility guarantees.

The transports make at most one HTTP attempt per charged model call; they do
not retry behind the budget ledger. `--model-timeout` is a socket I/O timeout,
not a hard whole-run deadline. `--check-timeout` bounds each public checker
worker. A request failure can still have incurred provider usage, so missing
token counts remain unknown. Cache and available reasoning-token breakdowns
are retained without adding reasoning tokens twice. No dollar cost is inferred.

## The first repeated comparison

After device/reference validation and the connection check, generate the
default plan for the same exact model version:

```bash
python scripts/plan_harness_experiments.py \
  --pack benchmark/taskpacks/development.json --model YOUR_EXACT_MODEL_VERSION \
  --output reports/public-plan.json

python -m benchmark.experiments.runner \
  --plan reports/public-plan.json --output reports/public-runs \
  --provider deepseek --device cuda --max-output-tokens 4096 --execute
```

The default is 27 runs: three tasks, three policies, three repeats. Each run
allows at most ten model calls and ten complete public evaluation batches.
Planning, malformed answers, provider failures, and evaluation failures all
consume reservations. Case budgets count the full scheduled batch; reports
separately count case results actually returned after an early failure.

Keep API format, model/version, requested decoding, checker settings, and
execution environment fixed. The runner preflights the entire supported plan
and refuses incompatible configurations before paid work. Results carry
requested and returned model names; provider alias behavior still needs review.
Use separate plans/output roots for different budget levels.

## Saved evidence and recovery

Each output root has `experiment.json`, `summary.json`, and `summary.md`.
Every run has `trace.jsonl`, `result.json`, hash-named candidate sources, and
`submission.py` when a checked candidate was selected. Traces include exact
prompts/replies, actions, check reports, usage, and candidate hashes.

```bash
python -m benchmark.experiments.runner \
  --plan reports/public-plan.json --output reports/public-runs \
  --provider deepseek --device cuda --max-output-tokens 4096 --execute --resume
```

Resume reuses a completed run only when the plan, task, reference, code,
configuration, environment, trace, counters, and frozen source still match.
Completed failures are retained too. An interrupted directory is preserved and
requires inspection and an explicit new trial; it is not automatically replayed
with a fresh budget. Deduplication is scoped to one output root.

`--run-id` can select jobs from the same plan. The complete plan still undergoes
configuration preflight, so scripted fixtures need all planned tasks. The
reporter rejects incompatible runs copied from another configuration and never
mixes offline fixtures with model experiments. Missing jobs, interrupted runs,
model errors, evaluator failures, and candidate failures remain separate.
Worker exits retain the core checker's `runtime_error` classification; machine
failures versus candidate-caused crashes may need review of the raw device logs.

Exit status is zero for completed candidate experiments, including incorrect
candidates; one for selected runs with model/evaluator/interruption failures;
two for configuration or evidence errors. Read the summary to assess outcomes.

Hashes detect changed artifacts but are not signatures. The orchestration is
trusted and sequential. Candidate subprocesses remove common credential
environment variables and the configured provider key variable before loading
candidate code; the parent keeps its model access. This does not restrict
filesystem/network access or constitute a security sandbox. Private evaluation
still requires the external boundary described in the evaluation contract.

## Next research work

1. On H100, run the reference smoke and adapt/validate actual Triton oracles for
   the three starting tasks. Retain device, package versions, commit, and every
   failure row. The [development-pack guide](tritongym2-development-pack.md)
   provides the exact GPU commands.
2. Verify one small live run, then collect the 27-run public correctness/cost
   comparison. Share the summary plus full artifacts, including failures.
3. Add the shared GPU eligibility and stable-timing implementation, with valid
   oracle baselines and fresh state for in-place workloads. Extend the controller
   with a measured profiling action only after this gate works for every method.
4. Use real development traces to identify failure states and annotate the
   first ten process-scoring decisions. Offline fixtures are not training or
   evaluation evidence. Proceed to bounded policy optimization and held-out
   transfer under the [research protocol](tritongym2-research-protocol.md).

The initial adapter and execution plumbing are now implemented. Subsequent
contributions should target observed GPU/integration failures and measurable
policy improvements instead of rebuilding the same infrastructure.
