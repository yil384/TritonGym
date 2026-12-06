# Public harness execution and experiment handoff

This runner connects the versioned task pack, three executable starting
policies, model transports, budget accounting, and saved evidence. It supports
public correctness experiments and opt-in GPU profiling diagnostics. The
profiler adds runtime Triton evidence and repeated correctness/timing checks;
actual GPU admission and measurement calibration remain required. Private
final evaluation and outer-loop policy optimization are separate stages.

```mermaid
flowchart TD
    P["Pinned experiment plan"] --> R["Runner and identity checks"]
    R --> C["Dynamic, fixed, resampling, or Leader-SS policy"]
    C --> S["Budgeted public session"]
    S --> M["Single-attempt model transport"]
    S --> E["Isolated public correctness check"]
    S --> G["Optional public GPU profile"]
    M --> C
    E --> C
    G --> C
    S --> T["Durable trace and frozen source"]
    T --> V["Validated result and summary"]
```

## What the policies do

| Method | Behavior | Feedback available to generation |
| --- | --- | --- |
| `fixed` | Repeatedly generate, check, and revise within the same hard caps; when profiling is enabled, profile correct candidates until its cap. | Previous candidate and public correctness/profile feedback. |
| `resampling` | Generate independent candidates from the original task prompt. | No earlier candidate or verifier feedback in subsequent generation prompts. |
| `dynamic` | A model chooses `evaluate`, `restart`, `select`, or `stop` through validated JSON, plus `profile` when enabled. | Remaining resources, recent public trajectory, and the best checked candidate's hash. |
| `leader` (opt-in) | Leader-SS: the historical Leader workflow (analysis, generation, check, profile when enabled, optimization analysis; at most four iterations), with every call routed through the session. | Leader's own prompts: the public contract, recent errors, analysis recommendations, and a code diff. |
| `typed` (opt-in) | The controller classifies each checked candidate into an evidence state, offers only the actions legal for that state (`new_approach`, `repair`, `make_eligible`, `optimize`, `profile`, `stop`), and picks the submission by a fixed rule. | Remaining resources, a compact state summary per candidate, and the source of the best and latest candidates. |

Dynamic `evaluate` includes complete candidate source in the decision, so one
model response can choose and propose a candidate. `restart` clears visible
trajectory feedback while retaining consumed resources and the best checkpoint.
`select` can choose only code already checked in that run. Invalid decisions
consume their model call and never become tool invocations.

The default selection order is all-case public correctness, then a qualified
profile, then its diagnostic `speedup_vs_oracle`, then the number of correct
public cases, then the first candidate in a tie. Without profiling this reduces
to correctness and case-count selection. Dynamic `select` can explicitly choose
a different checked candidate; that choice and its actual outcome are recorded.
A later failed recheck replaces earlier correctness evidence. A profile that
demonstrates repeated-call incorrectness stays negative evidence for the same
source hash even after a fresh single-call pass. A new check invalidates earlier
positive timing evidence, which must be measured again before it can rank a
candidate.
The fixed and resampling schedules continue to their caps instead of issuing
dummy calls to equalize another method's actual usage.

When enabled, resampling uses the same fixed profile-after-correct schedule as
`fixed`, but its later generation prompts still receive no earlier candidate
feedback. Its measured evidence is used only for selection. Dynamic profile
decisions consume a model call as well as a separately charged profile attempt.

These are initial policies for a controlled comparison, not evidence of an
optimized or superior harness.

`leader` is scheduled only when it is requested explicitly with
`--methods dynamic fixed resampling leader`. The default 27-run plan and its
hash are unchanged. Leader-SS uses the same caps, model settings, cases,
checker, and profiler as the other methods. Its analysis calls count as model
calls. Its historical abstract costs are not used. Its prompts, control
constants, and pinned historical source hash are part of the run identity and
are recorded as the first trace action. Web search is disabled, as it is for
every method. The [compatibility record](tritongym2-leader-adapter.md) lists
each change from `benchmark/agents/leader_agent.py`. Report the method as
"Leader-SS (shared-session adaptation)", not as the historical agent.

`typed` is likewise scheduled only with `--methods ... typed`. Its action
protocol, states, selection rule, and settings are frozen and recorded by hash
in the run identity and trace. A policy configuration may change only its base
system text and one guidance segment. See the
[typed controller record](tritongym2-typed-controller.md) for its states,
actions, selection rule, and pilot results.

The policies' editable prompt text and controller settings are also available
as a versioned configuration (`--policy-config`). Omitting it or passing the
frozen `examples/policies/initial.json` keeps the original prompts and run
identities. See [the bounded policy optimizer](tritongym2-policy-optimizer.md).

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
fixture calls and eighteen evaluation batches. Adding `--methods dynamic fixed
resampling leader` also runs Leader-SS. Its fixture answers analysis prompts
with fixed text and generation prompts with the same candidates. With two
calls per run, Leader-SS spends both on analysis and the first, wrong
candidate. CI's three-method smoke is unchanged. Every task has four public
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

## Opt-in public GPU profiling

`ExperimentSession.profile(candidate_sha256)` accepts source already checked
as publicly correct in the same run. It uses the public cases and a pinned
oracle; it cannot request hidden shapes or final scores. The
[GPU protocol guide](tritongym2-gpu-scoring.md) defines eligibility,
synchronized invocation timing, per-invocation output/mutation checks, and
the real-device admission tests.

The repository includes [an example manifest](../examples/experiments/public-profile.json)
and self-contained example kernels for `add`, `log_softmax`, and `matmul`.
They are **unadmitted, untuned examples**. CPU host/manifest tests do not
establish kernel correctness or performance. Run the real-device gates before
using them as comparison oracles:

```bash
python -m pytest tests/ci/test_triton_eligibility.py::test_real_cuda_triton_runtime_admission -q
python -m pytest tests/ci/test_gpu_scoring.py::test_real_cuda_profile_admission -q
python -m pytest tests/ci/test_example_profile_oracles.py::test_real_cuda_example_oracle_admission -q
```

The last test is parameterized over the three example kernels and checks every
current public case for each task. These gates use tiny development workloads
and permissive smoke timing settings, not the research timing threshold or a
representative performance suite. On a CUDA machine, missing Triton/CUPTI or
failed correctness must fail, rather than become a passing skip.

The checked-in manifest has this schema:

```json
{
  "schema_version": 1,
  "max_profile_calls": 3,
  "timeout": 120,
  "max_input_elements": 8388608,
  "settings": {
    "warmup_iterations": 5,
    "measured_iterations": 20,
    "max_relative_iqr": 0.25
  },
  "oracles": {
    "add": "oracles/add.py",
    "log_softmax": "oracles/log_softmax.py",
    "matmul": "oracles/matmul.py"
  }
}
```

Oracle keys must exactly match the full plan, including when `--run-id`
selects only some jobs. Relative paths resolve against the manifest directory.
Oracle source permits normal imports from `torch`, `triton`, `math`, `typing`,
`functools`, `operator`, `collections`, `itertools`, and `dataclasses`;
local/relative helper imports and named dynamic-loading mechanisms are
rejected. Review and inline needed helpers. This pins the oracle source and
runtime versions, not every transitive package binary or a hostile-code
security boundary.

Preview the default three-task plan with profiling:

```bash
python -m benchmark.experiments.runner \
  --plan reports/public-plan.json --output reports/public-profile-runs \
  --provider deepseek --device cuda --max-output-tokens 4096 \
  --profile-config examples/experiments/public-profile.json
```

The preview validates configuration, prints the additional profile reservation,
and does not read credentials, invoke kernels, or call the model. It does not
establish CUDA availability or oracle correctness. After the server admission
gates pass, add `--execute`; retain `--profile-config` unchanged on `--resume`.
Profiling requires `--device cuda` and never substitutes CPU timing.

### Separate work and selection evidence

The existing model-call, correctness-batch, and individual-case caps are
unchanged. Each attempted profile consumes a separate `max_profile_calls`
reservation before execution. Invalid candidate requests and failed/timed-out
profiles spend attempts too. Reports keep actual work separate from reserved
upper bounds; unrecoverable worker usage remains unknown.

For one four-case profile with five warmups and twenty measurements, the full
reservation contains:

| Work item | Calls/checks per profile attempt |
| --- | ---: |
| Reference calls | 8 |
| Candidate / oracle initial-and-final correctness calls | 8 / 8 |
| Candidate CUDA-profiler probe calls | 4 |
| Candidate / oracle warmup calls | 20 / 20 |
| Candidate / oracle measured calls | 80 / 80 |
| Candidate / oracle output-and-mutation checks | 112 / 108 |

Thus the 27-run plan with a cap of three reserves up to **81 profile attempts**
in addition to its 270 correctness batches. The preview computes the work
totals from the actual plan and settings. These counts are not model token
costs or a GPU-time estimate. Sampled event intervals and elapsed profile wall
time are separately recorded; the sampled intervals are not total GPU-active
time.

Only an all-case correct, eligible, stable profile receives a diagnostic
speedup. Wrong repeated output invalidates the candidate; ineligible or noisy
measurements supply no speedup. Reference/oracle/infrastructure failures stop
the session as evaluator failures. The candidate is guarded on every warmup,
measured invocation, and final check after one observed profiler probe per
case. The trusted oracle has a different instrumentation path, so measure the
resulting bias on realistic workloads before publication performance claims.
Every report remains `scored_submission=false` and `private_evaluation="not_run"`.

## Saved evidence and recovery

Each output root has `experiment.json`, `summary.json`, and `summary.md`.
Every run has `trace.jsonl`, `result.json`, hash-named candidate sources, and
`submission.py` when a checked candidate was selected. Traces include exact
prompts/replies, actions, check reports, usage, and candidate hashes.

Profiling-enabled runs also save `profiles/oracle.py`, the exact pinned oracle
snapshot. Their traces retain each profile attempt, raw timing samples,
per-invocation guard/output evidence, and reserved/actual work. The selected
candidate carries its current profile when one exists. The reporter recomputes
timing summaries, qualification, work counters, and selection evidence before
accepting saved results; it does not trust an aggregate speedup alone.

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

For a profiling-enabled output, use its original `--profile-config` on resume.
Oracle bytes, cap, timing settings, profile source hashes, and environment are
part of identity. Changed source/settings require a new output root. Comparison
validation rejects mixed profiling/correctness-only configurations and
different oracle mappings, even when only a subset of jobs is being resumed.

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

1. On the lab GPU, run the reference smoke and the three admission commands
   above. Start with the provided example oracle sources, inspect failures,
   and repair them as needed; their presence does not establish GPU admission.
   Retain device, package versions, commit, and every failure row. The
   [development-pack guide](tritongym2-development-pack.md) provides additional
   GPU validation commands.
2. Verify one small live run, then collect the 27-run public correctness/cost
   comparison. Share the summary plus full artifacts, including failures.
3. Qualify the implemented shared profiler on representative performance
   shapes, measure guard/barrier overhead and instability, and freeze a matched
   comparison protocol. Its tiny-case diagnostics are not headline kernel
   performance results.
4. Use real development traces to identify failure states and annotate the
   first ten process-scoring decisions. Offline fixtures are not training or
   evaluation evidence. Proceed to bounded policy optimization and held-out
   transfer under the [research protocol](tritongym2-research-protocol.md).

The initial adapter and execution plumbing are now implemented. Subsequent
contributions should target observed GPU/integration failures and measurable
policy improvements instead of rebuilding the same infrastructure. The
[complete continuation handoff](CLAUDE_CODE_HANDOFF.md) gives the ordered
remaining work, explicit acceptance gates, and paper schedule.
