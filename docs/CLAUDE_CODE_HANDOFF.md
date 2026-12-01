# Claude Code handoff: TritonGym 2.0

Prepared November 30, 2026. This is an execution brief for continuing the
research on a lab server. Read it together with the checked-out code and
[research protocol](tritongym2-research-protocol.md). Dates in the work schedule
use Pacific time; conference deadlines explicitly use AoE.

## 1. Your assignment

Continue implementing, testing, and running TritonGym 2.0. Yichen has authorized
work on both the benchmark and harness, including repairing existing
contributions. Complete useful work without stopping after a plan or asking
again about ordinary, reversible implementation choices.

The project has two connected deliverables:

1. A trustworthy, broader kernel benchmark with explicit task semantics,
   independently checked references/oracles, realistic performance cases,
   meaningful correctness tests, and reproducible measurements.
2. A budgeted harness that learns when to repair, profile, optimize, restart,
   revisit, or stop, with bounded policy improvement and transfer beyond the
   tasks used to tune it.

The research question is whether state-dependent decisions improve verified
quality at a fixed total resource budget and transfer to unseen task families.
“Dynamic workflow + RSI” is a starting description, not an established new
contribution. Use the closest work and controls in Section 7 to determine what
we can actually claim. Aim for a strong ICML paper; do not manufacture a
positive result or promise an award.

Preserve Yogya Mehrotra's contributions and Git history. The email summarizing
the next assignment has **not been sent**. Do not send email, Slack messages,
calendar invitations, or other person-directed communication. Produce a short
handoff for Yichen when a concrete milestone is finished; he can decide what to
share with Yogya.

## 2. Establish the starting state

Repository: <https://github.com/yil384/TritonGym>.

The last merged baseline before the shared GPU-scoring work is commit
`098b5a0266c99f14913f299a6a3e5f1943b37b0e` from
[PR #10](https://github.com/yil384/TritonGym/pull/10). It had **417 CPU tests**
passing locally and in GitHub Actions. Later commits may add tests and
features; use the current commit and actual CI output in new reports.

| Component | Verified baseline and remaining evidence |
| --- | --- |
| Verifier repair | [PR #9](https://github.com/yil384/TritonGym/pull/9) incorporates Yogya's original [PR #6](https://github.com/yil384/TritonGym/pull/6) commit as an ancestor, plus complex-value and large-integer regressions. PR #6 is merged. Do not redo or overwrite that work. |
| Public development pack | [PR #8](https://github.com/yil384/TritonGym/pull/8): 20 canonical tasks, 80 public cases, 12 families. These are small correctness cases, not a representative GPU performance suite. |
| Public harness | Runnable `dynamic`, `fixed`, and `resampling` policies use one session, model transport, strict checker, budget ledger, saved traces, and result validation. |
| Model transports | DeepSeek Chat Completions and Anthropic Messages have mocked wire-contract tests. A particular lab gateway and exact model ID still need a live connection check. |
| Offline end-to-end evidence | Nine scripted runs perform 18 real CPU evaluation batches / 72 case checks, reject nine deliberate wrong candidates, then select nine correct PyTorch stand-ins. Resume preserves the evidence without another call. This is infrastructure evidence only. |
| Shared profiling | See the checked-in [GPU scorer guide](tritongym2-gpu-scoring.md) and runner options. This is opt-in public diagnostic profiling; actual CUDA admission and measurement-bias calibration are still required. CPU or mocked tests do not provide GPU performance evidence. |
| Starting oracle sources | Self-contained [example kernels](../examples/experiments/oracles) and [profile configuration](../examples/experiments/public-profile.json) are provided for `add`, `log_softmax`, and `matmul`. They are unadmitted, untuned starting points, not established performance baselines. |
| GPU admission | **Updated Dec 1:** H100 reference/eligibility/scorer/example-oracle admission and the §3.4 probe matrix pass; no task is `timing_qualified`. The diagnostic profiler is biased 1.7–2.2× on memory-bound kernels; opt-in `matched_replay_v1` removes that in self-vs-self tests but needs a quiet-host repeat. See [the milestone note](evidence/2026-12-01-milestone.md). |
| Leader / RSI / transfer | **Updated Dec 1:** Leader-SS adapter (#15), bounded policy optimizer (#21), KernelBench L1 adapter (#17), and a proposed, not frozen, split manifest (#18) are merged and CPU/offline-tested. No live model runs exist yet: harness credentials are not configured. |
| Private evaluation | A frozen-source/external-case correctness entry point exists. It is an API/workflow boundary, not a filesystem or network sandbox. Private performance evaluation and enforced separation require additional work. |

Inspect the working tree before editing. Keep unrelated uncommitted changes.
Use an isolated branch or worktree when needed; never reset or force-push
someone else's branch. If a feature is already implemented upstream, review
and use it instead of implementing it again.

```bash
git status --short --branch
git log -8 --oneline
git remote -v
git diff --stat
```

Read these sources before changing interfaces:

- `benchmark/taskpacks/core.py`, `gpu_validate.py`, `scoring.py`, and
  `eligibility.py`: task semantics, strict checking, device qualification,
  timing, and runtime eligibility.
- `benchmark/experiments/session.py`, `policies.py`, `models.py`, `runner.py`,
  and `report.py`: all charged calls, policy actions, transport configuration,
  resume identity, and evidence validation.
- `scripts/plan_harness_experiments.py`: frozen job manifests and resource caps.
- `benchmark/agents/leader_agent.py`: the historical Leader implementation.
- `.github/workflows/ci.yml` and `tests/ci/`: existing acceptance gates.
- [Evaluation contract](tritongym2-evaluation-contract.md),
  [development pack](tritongym2-development-pack.md),
  [experiment runner](tritongym2-experiment-runner.md), and
  [weekly plan](tritongym2-weekly-plan.md).

## 3. First server session: execute the existing gates

### 3.1 Inspect the configured environment

Use the lab's CUDA-enabled Python environment. Do not install CI's CPU Torch
wheel over it. If dependencies are missing, create or repair an isolated
environment with a CUDA/PyTorch/Triton combination supported on that server;
record the resulting versions. Do not upgrade the shared environment just to
make a failing experiment disappear.

```bash
python - <<'PY'
import importlib.metadata
import json
import platform
import torch

info = {
    "python": platform.python_version(),
    "torch": str(torch.__version__),
    "cuda_runtime": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
}
try:
    info["triton"] = importlib.metadata.version("triton")
except importlib.metadata.PackageNotFoundError:
    info["triton"] = None
if info["cuda_available"]:
    info["gpu"] = torch.cuda.get_device_name(0)
print(json.dumps(info, indent=2))
PY
nvidia-smi
```

Use existing lab model access. Credentials belong in the lab secret setup or
configured environment, not source, prompts, results, or this document. The
default variable names are `DEEPSEEK_API_KEY` and `ANTHROPIC_API_KEY`;
`--api-key-env` can select another variable and `--base-url` a compatible lab
gateway. Never print credential values or ask for them in a public issue.
Confirm only whether the configured variable exists.

Pin the exact requested model ID, API format/version, decoding settings,
maximum output tokens, and gateway endpoint. Record returned model IDs too.
A mutable provider alias is not a guarantee of a frozen model. Use a small
available DeepSeek or Claude model for development; select reporting models
only after the pilot, with the same versions across compared methods.

### 3.2 Reproduce the CPU and offline evidence

Use a new output directory for this checkout. Existing outputs are evidence;
do not delete or silently overwrite them to make a command succeed. The names
below assume these paths do not exist yet.

```bash
python -m pytest tests/ci -q
python scripts/build_development_pack.py --check
python -m benchmark.taskpacks.cli validate \
  --pack benchmark/taskpacks/development.json --device cpu \
  --output reports/handoff/development-cpu.json

python scripts/plan_harness_experiments.py \
  --pack benchmark/taskpacks/development.json --model scripted-smoke \
  --repeats 1 --max-model-calls 2 --max-evaluations 2 \
  --output reports/handoff/smoke-plan.json

python -m benchmark.experiments.runner \
  --plan reports/handoff/smoke-plan.json \
  --output reports/handoff/experiment-smoke \
  --provider scripted --fixture examples/experiments/offline-candidates.json \
  --device cpu --execute

python -m benchmark.experiments.runner \
  --plan reports/handoff/smoke-plan.json \
  --output reports/handoff/experiment-smoke \
  --provider scripted --fixture examples/experiments/offline-candidates.json \
  --device cpu --execute --resume
```

Accept the smoke only if its summary has nine completed/public-correct runs,
18 model fixture calls, 18 evaluation batches, 72 reserved and returned case
checks, and nine failed candidate evaluations. Check resume preserves all
evidence files and performs no additional calls, as CI does. A correct PyTorch
stand-in is deliberately not an eligible Triton kernel.

### 3.3 Establish GPU correctness before performance

First exercise the reference/checker on the actual GPU:

```bash
python -m benchmark.taskpacks.gpu_validate \
  --pack benchmark/taskpacks/development.json --reference-only \
  --output reports/handoff/gpu-reference-smoke.json
```

This uses the reference as its own stand-in. It tests device execution and the
checking path, not independent oracle correctness. Retain every failure row.

Start with the self-contained Triton sources already provided in
`examples/experiments/oracles/{add,log_softmax,matmul}.py`. They implement the
declared entry points and have CPU host/manifest coverage, but their kernel
values have not been validated by those CPU tests. Review and run the real GPU
gates below before admitting them; repair observed failures rather than
rewriting this boilerplate. They are untuned examples and do not establish a
strong performance baseline.

For further tasks, use one self-contained file named `<task_id>.py`. Do not
assume a legacy oracle implements a repaired task's new signature. The existing
GPU runner can validate the current sources and retain missing-task rows:

```bash
python -m benchmark.taskpacks.gpu_validate \
  --pack benchmark/taskpacks/development.json \
  --oracle-dir examples/experiments/oracles --timeout 120 \
  --output reports/handoff/gpu-oracles.json --resume
```

The command reports missing files for unimplemented tasks; it must not turn
those rows into passes. To gate only the three starting tasks, create and
record a derived public pack containing precisely those task definitions, with
the parent pack hash and selection in its manifest. Do not mutate the full
pack to conceal missing oracles. Imported local helpers are not currently
dependency-hashed by this runner; use self-contained oracles or extend the
dependency identity before reusing results after helper changes.

That derived pack is checked in as
`benchmark/taskpacks/derived/starting-oracles.json`, generated and verified by
`scripts/derive_task_pack.py` (`--check`). See the
[GPU qualification guide](tritongym2-gpu-qualification.md); it has not yet been
run on a GPU.

### 3.4 Qualify the shared profiler

Read the scorer guide and inspect the installed options before executing:

```bash
python -m benchmark.experiments.runner --help
```

The implemented integration is opt-in
`ExperimentSession.profile(candidate_sha256)` with a finite profile-call cap,
an immutable oracle source, pinned settings, and the same tool for every
method. It accepts only a candidate already checked as publicly correct in
that run. Dynamic chooses when to profile; fixed/resampling profile correct
candidates on their declared schedule until the same cap is exhausted.

A profile that observes incorrect repeated execution remains negative evidence
for the unchanged candidate hash. A fresh single-call correctness pass cannot
erase it or make that same source selectable as publicly correct. Fix the
candidate and validate the revised source. Conversely, a new correctness check
invalidates earlier positive timing evidence, which must be measured again
before selection can use it.

First run the scorer/eligibility admission regressions and the three-task
example-oracle gate:

```bash
python -m pytest \
  tests/ci/test_triton_eligibility.py::test_real_cuda_triton_runtime_admission -q
python -m pytest \
  tests/ci/test_gpu_scoring.py::test_real_cuda_profile_admission -q
python -m pytest \
  tests/ci/test_example_profile_oracles.py::test_real_cuda_example_oracle_admission \
  -q --junitxml=reports/handoff/example-oracles-gpu.xml
```

These tests skip only when CUDA is unavailable. Missing Triton or profiler
support on a GPU is a qualification failure to resolve, not a passing skip.
The last command is parameterized over all three example sources, with all
four current development cases per task. These tests use tiny workloads to
establish the execution path; their permissive smoke noise settings are not
the research timing threshold or representative performance evidence.

The ready-to-use `examples/experiments/public-profile.json` has this structure.
Use it only after qualifying the supplied sources on the intended GPU; create
a separate manifest with explicit paths when using different reviewed oracles:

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

Oracle keys must exactly match the tasks in the plan. Relative source paths
resolve against the configuration file's directory. For a one-task smoke,
provide only that task and set `max_profile_calls` to two; for the matched
three-task pilot, the example reserves three profile attempts per run. The
runner's preview prints these additional work reservations before execution.
Keep the same configuration across compared policies. Settings and oracle
bytes are part of run identity, so changing them requires a new output root.

The session's profile configuration requires reviewed, self-contained oracle
source. Normal imports are restricted to `torch`, `triton`, `math`, `typing`,
`functools`, `operator`, `collections`, `itertools`, and `dataclasses`. Relative
imports, local helper modules, and dynamic source loading through
`__import__`, `exec`, `eval`, or `compile` are rejected. Inline an ordinary
helper in the reviewed oracle file instead of working around this check.
Source snapshots and runtime versions are pinned; this does not hash every
transitive package binary or provide a security boundary for hostile Python.

On the server, produce qualification evidence for all of these cases:

| Probe | Required result |
| --- | --- |
| Correct, ordinary Triton add | Correct and eligible under the documented runtime policy; finite paired samples. |
| Pure PyTorch add | Public correctness may pass; runtime eligibility must fail. |
| Dummy Triton launch followed by PyTorch arithmetic | Eligibility must fail; a decorator or launch alone cannot establish useful Triton computation. |
| Wrong shape, NaN output, missing required mutation | Correctness must fail before a performance score is emitted. |
| Invalid oracle | Evaluator/oracle failure; never a favorable candidate speedup. |
| Stateful/in-place operation | Fresh equal inputs for each side and repetition; declared mutations remain correct after warmup and timing. |
| Candidate correct only on its first call | Repeated-call failure is retained for that source hash; rechecking unchanged source cannot erase it. |
| Unsupported profiler/JIT hook, no CUDA, missing kernel evidence | Explicit unqualified/blocked result; no CPU substitute or optimistic eligibility. |
| Nonfinite, zero, or excessive-dispersion timings | No qualified aggregate speedup. Keep raw evidence and diagnose before rerunning. |
| Worker crash or timeout | Bounded recovery; the following valid evaluation can run. |

Test two independent process invocations on the same otherwise idle device.
Record raw samples, median/spread, source hashes, hardware/software versions,
warmup, compilation, wall time, and the actual eligibility evidence. Check
whether measurement noise changes rankings. Repeated samples from one process
are not independent task-level observations.

For each public case, one observed CUDA-profiler probe establishes kernel
activity evidence. Every following candidate warmup, measured invocation, and
final correctness invocation uses a lightweight dispatch/Triton-launch guard;
the full profiler does not run inside each measurement. The trusted supplied
oracle is not subject to this candidate-only guard. That difference can affect
host enqueue gaps visible inside CUDA-event
timings, especially for small kernels. A stable diagnostic ratio does not
establish an unbiased publication measurement. Quantify this overhead on
reviewed kernels and representative shapes, then freeze a matched measurement
protocol before reporting performance. Retain the original diagnostic data;
do not simply remove candidate checks to obtain a better number. The separate
CUPTI admission probe and per-invocation lightweight launch guard provide
different evidence, and both must work on the target runtime.

Tooling for this section (CPU-tested, not yet run on a GPU):
`scripts/qualify_gpu.py` runs the probe table above through the shared scorer
and writes passed/failed/blocked states with raw reports, and
`scripts/measure_timing_bias.py run-twice` measures barrier and guard effects,
production self-vs-self ratios, and a `do_bench` reference in two independent
invocations. Its outputs are labeled `diagnostic_bias_measurement`. Commands
are in the [GPU qualification guide](tritongym2-gpu-qualification.md).

Qualification is scoped to the supported runtime policy. PyTorch dispatch and
Triton launch observation do not prove arbitrary submitted Python is safe or
that no adversarial bypass exists. Fail closed on unsupported operations and
document legitimate operations that need a reviewed policy extension.

### 3.5 Make a two-call live connection test

Replace `YOUR_EXACT_MODEL_VERSION` with an available pinned model ID. Keep the
first experiment deliberately small and use existing lab-approved access.

```bash
python scripts/plan_harness_experiments.py \
  --pack benchmark/taskpacks/development.json \
  --model YOUR_EXACT_MODEL_VERSION --operators add --methods fixed \
  --repeats 1 --max-model-calls 2 --max-evaluations 2 \
  --output reports/handoff/connection-plan.json

python -m benchmark.experiments.runner \
  --plan reports/handoff/connection-plan.json \
  --output reports/handoff/connection-run \
  --provider deepseek --device cuda --max-output-tokens 4096
```

The last command previews configuration. Add `--execute` to run it after
verifying the endpoint, model, and caps. Use `--provider anthropic` when that
is the lab's selected API format. The runner guide describes API-version and
temperature compatibility. Do not interpret missing token usage as zero or
retry provider failures outside the ledger.

Then generate the existing 27-run public plan: three tasks, three methods,
three repeats, at most ten model calls and ten correctness batches per run.
That reserves **270 model calls, 270 correctness batches, and 1,080 public case
checks**. Opt-in profiling has additional explicit caps and work costs; these
are not included in those correctness-only totals.

```bash
python scripts/plan_harness_experiments.py \
  --pack benchmark/taskpacks/development.json \
  --model YOUR_EXACT_MODEL_VERSION \
  --output reports/handoff/public-plan.json

python -m benchmark.experiments.runner \
  --plan reports/handoff/public-plan.json \
  --output reports/handoff/public-profile-runs \
  --profile-config examples/experiments/public-profile.json \
  --provider deepseek --device cuda --max-output-tokens 4096
```

Review this preview, then add `--execute` for the qualified profiling pilot.
For a correctness-only diagnostic before scorer qualification, omit
`--profile-config` and use a separate output root. Do not silently combine
those results with profiling-enabled runs or rerun the whole matrix just to
change its label.

Run within the configured lab spending/GPU allocation. A call cap is not a
dollar cap. Record the configured allowance before expanding to outer search
or more models; do not create paid accounts, rent GPUs, or launch an unbounded
sweep. A missing allocation blocks that expensive stage, not useful code,
tests, small approved runs, or analysis of completed evidence.

Use `--resume` only with the same plan, sources, configuration, and output
root. Completed failures stay completed. An interrupted run requires
inspection and an explicitly recorded new trial; do not silently replay it
and erase its cost. Never combine model runs with scripted fixtures.

## 4. Ordered implementation backlog

Work through the gates in order. Parallelize independent benchmark repair,
adapter development, and documentation in isolated files/worktrees. Do not
delay the three-task pilot until every historical operator is repaired.

| Priority | Work package | Concrete acceptance gate |
| --- | --- | --- |
| P0 | GPU and gateway qualification | The probes in Section 3 have saved reports, exact environment/source identities, and explicit passing/failing/blocked states; measure instrumentation bias before paper timing claims. |
| P0 | Realistic performance pack | A separately versioned public pack covers realistic sizes, irregular edges, layouts, and supported precisions; each admitted task has a correct independent oracle and stable shared timing. CI correctness cases remain available. |
| P0 | First controlled comparison | The 27-run pilot finishes or records every failure. Per-run trace/cost/source evidence validates; timing claims include only qualified tasks. |
| P1 | Leader shared-session adapter | Preserve and document Leader's decision rules while routing every model/tool call through the shared ledger and scorer. No raw client/evaluator bypass, hidden retries, or private-case access. Nine initial runs use the same model, cases, caps, and settings. |
| P1 | Dynamic controller refinement | Use actual traces to implement a small typed state and action vocabulary. Compare a frozen state-aware controller with the starting dynamic policy and a matched fixed schedule. |
| P1 | Bounded policy optimizer | Versioned prompt/config proposals, immutable evaluation contract, frozen development/selection split, capped outer budget, reproducible acceptance rule, and rejection history. |
| P1 | Benchmark reliability study | The same frozen candidate corpus is scored by old and repaired evaluators. Disagreements are adjudicated against semantics; publish failure categories and ranking sensitivity. |
| P1 | Held-out family and KernelBench adapters | Frozen method transfers under pinned task/source/metric definitions. Report overlap/exclusions and all failed tasks; avoid tuning on final results. |
| P2 | Process-score feasibility | Ten annotated real decisions, then five reproducible checkpoints × two actions × two continuations, with scoring overhead and uncertainty. No reliable-PRM claim from this pilot. |
| P2 | Mechanism, statistics, artifact | Targeted ablations, cluster-aware uncertainty, failure analysis, executable reproduction bundle, and an evidence-backed draft by January 4. |

### Performance pack and benchmark admission

Keep the small public CI pack useful. Create a distinct performance suite with
a recorded relationship to its source contracts. Start with the same three
operators so policy development and measurement can proceed immediately.
Include representative large workloads and deliberately awkward sizes;
support only dtype/layout combinations whose reference and oracle are
independently checked. Pin accumulation/precision behavior, device settings,
and tolerance rationale. Do not loosen tolerances to rescue a failing kernel.

Record a task's status separately as `specified`, `cpu_checked`,
`gpu_reference_checked`, `gpu_oracle_checked`, `timing_qualified`, and
`final_evaluation_ready`, or equivalent explicit fields. Counts in a paper
must name the relevant status. A new shape or renamed wrapper does not count
as a new mathematical task.

Then expand admission across the existing 20 tasks, using legacy audit reports
to prioritize deterministic inputs, reference defects, numerical boundaries,
and observable state changes. Add further canonical tasks/families only when
they add meaningful coverage and meet the same gate. Keep excluded and
unresolved tasks in a public health inventory; do not silently remove hard
tasks after seeing a method's results.

### Leader adaptation

Inspect the historical tools and planner in `benchmark/agents/leader_agent.py`.
It has its own abstract costs and direct clients/evaluation calls. Those
numbers cannot substitute for actual model tokens, calls, or GPU work.
Introduce a shared-session adapter rather than renaming a new policy “Leader.”
Record each deliberate compatibility change; if an original tool is disabled,
make the same tool availability explicit for other methods and label the
baseline appropriately. Keep its initial prompt/control logic frozen during
comparison. Test budget exhaustion, malformed actions, failed calls, and
selection of an already-checked candidate.

### State and action design

Use a typed state with public failure category, per-case correctness,
eligibility/timing availability and uncertainty, best verified candidate,
recent action history, and remaining resource caps. Missing evidence is a
separate state, never zero latency or implicit correctness. Do not expose
private final feedback.

Begin with the implemented actions and add capabilities only when their tools
are real. `repair` and `optimize` can be generation intents rather than separate
unbudgeted model calls. A profile action consumes the same configured work cap
for every method. `restart` preserves spent resources and checked checkpoints.
`select` identifies exact previously checked bytes; `stop` freezes the chosen
submission. Invalid actions still consume the model call that produced them.

Each decision should record its intended purpose and the observation that
would justify the next action. Compare this state-aware policy with a fixed
schedule using identical tools. Selection must prefer valid all-case
correctness before speed; compare speed only when eligibility and timing are
qualified under the same protocol.

## 5. Bounded outer optimization, with concrete limits

Start with prompt/controller-configuration optimization. Keep the scorer,
tasks, references, split membership, metric, tool implementation, and resource
limits immutable. Editing those is benchmark work requiring a new evaluation
version and rerun, not an optimizer improvement.

A useful first implementation supports a finite manifest with two rounds and
at most three proposed policies per round. Include the frozen starting policy
and one manually tuned policy as anchors. Screening and validation budgets
must be explicit in the manifest before execution. This is a proposed maximum,
not an instruction to spend an unconfigured amount.

1. Hash a JSON policy configuration and its prompts. Validate allowed fields
   and ranges before any model/evaluator call.
2. Generate each proposal from development traces only. Save the parent policy,
   proposal, motivation, model response, and outer-call usage.
3. Evaluate all candidates on the same predeclared development jobs and inner
   budgets. Retain failed and invalid proposals and their costs.
4. Send a predeclared number of finalists to selection-validation jobs. Do not
   adapt the selection criterion after inspecting their scores.
5. Promote only if the candidate meets the correctness constraint and improves
   the frozen validation objective. A tie retains the simpler/incumbent policy.
   Store the exact comparison evidence and the unsuccessful candidates.
6. Freeze the selected policy before final-family/hidden-case evaluation.

Use a declared objective such as correct-and-faster-than-threshold task rate,
with cost and uncertainty reported separately. Avoid combining milliseconds,
tokens, and calls using arbitrary weights after seeing outcomes. Validate any
cost conversion against recorded provider/device assumptions.

Count all proposal, reflection, judging, validation, and failed calls. Report
outer-search cost separately from deployment cost. Show whether and at what
number of solved tasks the improvement can repay that search cost. “RSI” here
means bounded trace-driven policy optimization; do not describe it as
unrestricted recursive self-improvement.

Code-level controller mutation is a later extension. Before attempting it,
restrict editable files, reject evaluator/split/budget modifications, require
regression tests, and add a relevant code-search baseline. Do not expand the
editable surface merely because prompt optimization gives a weak result.

## 6. Intermediate process scoring: an experiment, not a new score yet

Yogya suggested evaluating intermediate choices as well as terminal success.
Develop that idea with labels that answer distinct questions:

| Label | Observable meaning |
| --- | --- |
| Tool validity | Was the action legal, well-formed, available, and within budget? |
| Information value | Did it distinguish plausible failure causes or reduce a concrete uncertainty? |
| Verified progress | Did it improve a checked candidate or a qualified performance measurement? |
| Future utility | Under the same remaining budget, did this action improve eventual verified utility relative to a feasible alternative? |

Annotate ten decisions from **real development traces**, initially hiding later
outcomes from annotators. Save visible state, selected action, plausible
alternative, rationale, immediate feedback, and terminal outcome separately.
A diagnostic call can be useful even if it produces no immediate speedup.

Implement replayable checkpoints before counterfactual branching. A checkpoint
must restore candidate bytes, visible history, evaluator identities, model
settings, and remaining budgets. Validate restoration before claiming a paired
comparison. Select five checkpoints, two feasible next actions per checkpoint,
and two bounded continuations per action: **20 continuation runs**. Freeze
the per-continuation limits and total extra allocation first. Save every run,
including failures. Match provider seeds only when actually supported.

Estimate differences in terminal verified utility and resource use rather
than inventing a universal “good tool” label. With two continuations per action,
this is a feasibility/noise study. More states and repeats, a held-out decision
set, calibration, and downstream policy comparisons are required before
training or claiming a useful process reward model.

The first downstream control is score-guided selection/stopping versus
outcome-only feedback at equal total cost, including score computation. A
learned or LLM score never replaces numerical correctness. Keep this work out
of the official benchmark aggregate until its meaning and utility are tested.

## 7. Research controls and nearest work

The [research protocol](tritongym2-research-protocol.md) links the primary
papers. Read the papers and inspect released code when implementing a baseline;
do not describe a loose approximation as a faithful reproduction.

| Comparison | What it isolates |
| --- | --- |
| Fixed generation/check/revision | Whether state-dependent control adds value beyond a useful hand-written schedule. |
| Independent resampling | Whether the gain is simply more attempts from the original prompt. |
| Leader under shared infrastructure | Improvement over the repository's existing agent workflow. |
| Initial versus manual versus optimized policy | Whether the outer optimizer improves beyond manual adjustment. |
| AFlow-style offline workflow search | Online decisions versus selecting an offline workflow. |
| GEPA-style reflective prompt optimization | Whether a prompt/config optimizer beats a close established approach. |
| Meta-Harness-style code search | Required before claiming superiority in code-level harness evolution. |
| No state conditioning / no reflective updates / no process score | Which proposed mechanism explains an observed gain. |

The lab's FlashEvolve, ChipMATE, and TritonDFT papers provide useful ideas and
context. Cite and distinguish them rather than treating orchestration,
backtracking, or expert workflows alone as new. AgentPRM is relevant to
intermediate scoring. KernelBench is a natural kernel-domain transfer target.

Start with the 27-run pilot and investigate failures. Then predeclare two
available model versions and two affordable budget levels, selecting the
comparisons that test the hypotheses instead of launching a full Cartesian
product. Three repeats are an integration pilot, not broad superiority
evidence. Use pilot variability to justify the final replication allocation
before viewing final results.

### Split and contamination controls

Freeze development, selection-validation, and final families before policy
optimization. Keep canonical aliases and close variants together. Review the
taxonomy for semantic overlap; a renamed task or the same kernel from another
source is not independent transfer. Store split membership and hashes in a
versioned manifest. The current planner's `--validation-families` creates only
public development/selection partitions, not a private final suite.

Hidden shapes in known families and unseen-family performance answer different
questions. Report them separately. Repeated validation is part of development.
Final families/cases must not select prompts, policies, model versions, oracle
repairs, thresholds, or hyperparameters.

A family held out from policy tuning is not necessarily absent from a model's
pretraining data. Describe that scope accurately and audit known source/task
overlap without claiming to prove the absence of pretraining contamination.

Create actual private cases in a researcher-only location outside the agent
workspace and restrict candidate filesystem/network access before claiming
enforced secrecy. Pin the suite hash, freeze submission bytes, run an outer
evaluator, and retain final reports outside the policy loop. Infrastructure
reruns retain the same submission and a recorded cause. The existing final
CLI checks correctness; a private timing service must be implemented and
qualified separately before reporting hidden-case speedups.

For KernelBench, pin repository commit, task subset, reference mode, metric,
oracle choice, timeouts, and allowed tools. Document overlaps and use a frozen
policy. This supports kernel-domain transfer. Add a genuinely different task
domain with its own trusted adapter only if making a broader agent-workload
claim; otherwise keep the claim within GPU kernel optimization.

### Metrics and inference

Report all-case correctness and a predeclared correct-and-faster threshold
metric over **all** scheduled tasks, with incorrect/failed submissions counted
as failures. Separately show latency/speedup distributions among eligible,
correct submissions. `speedup_vs_oracle` and `speedup_vs_torch` have different
denominators and must remain named separately. Do not label either historical
`Perf@1` without matching its full protocol.

Aggregate cases within tasks before comparing methods. Report family-level
summaries so variants do not inflate the sample count. Use paired task/family
resampling or an appropriate hierarchical analysis; keep repeated seeds and
timing samples within their task clusters. Publish effect sizes, intervals,
paired wins/losses, and sensitivity to plausible timing/aggregation choices.
With few independent families, acknowledge wide uncertainty instead of treating
hundreds of timing samples as hundreds of benchmark tasks.

Account for model calls, all available token categories without double
counting, profile calls, correctness batches and cases, warmup/compilation,
measured GPU work, total wall time, failed attempts, and outer-search cost.
Unknown provider usage remains unknown. Measured CUDA-event samples are not
the same as total device occupancy. Produce quality-versus-actual-cost curves
as well as comparisons at fixed caps.

## 8. Paper evidence and artifact

Maintain a claim/evidence table as results arrive. The following are
requirements, not current findings:

| Intended claim | Minimum supporting artifact |
| --- | --- |
| Repaired evaluation changes conclusions | Frozen candidate corpus, old/new reports, independent semantic adjudication, failure taxonomy, ranking sensitivity. |
| Broader trustworthy benchmark | Canonical task inventory, contracts, input domains, independent references/oracles, GPU qualification, exclusions, version history. |
| Better online decisions | Matched model/tools/budgets, strong fixed/resampling/Leader controls, repeated task-level effects, complete costs and failures. |
| Useful outer optimization | Initial/manual/close optimizer baselines, frozen selection rules, unsuccessful proposals, total search cost, untouched final evaluation. |
| Transfer | Disjoint-family results and pinned second-benchmark evaluation with overlap review and no final feedback. |
| Useful process feedback | Label agreement/calibration, replay checks, bounded counterfactual evidence, held-out downstream benefit including scoring cost. |

Build a reproduction bundle containing the exact code commit, environment
lock/configuration, public pack/split/protocol hashes, oracle sources,
experiment manifests, policy snapshots, model settings, usage records, raw
traces and timing samples, validated per-run results, analysis scripts, and
commands that regenerate every table/figure. Exclude secrets and private
evaluation inputs from the public bundle. Preserve researcher-only private
suite versions and evaluation records separately. Check trace contents before
publishing them.

Useful paper figures are: the controlled evaluation loop; old/new verifier
acceptance disagreements; verified quality versus actual cost; paired
per-family transfer results; and the ablation/failure analysis supporting the
mechanism. Do not fill missing experiments with illustrative numbers.

Draft around the strongest supported contribution. If dynamic control does not
beat the fixed policy after cost accounting, report that result, improve the
mechanism using development evidence, or center the paper on the benchmark and
evaluation finding. Do not expand the claim to hide an unsuccessful test.

## 9. Timeline through submission

The official [ICML 2027 call for papers](https://icml.cc/Conferences/2027/CallForPapers)
and [November 24 announcement](https://blog.icml.cc/2026/11/24/new-peer-review-policies-for-icml-2027/),
checked November 30, 2026, specify **January 14, 2027, 23:59 AoE** for abstracts
and **January 22, 2027, 23:59 AoE** for papers. These convert to **January 15,
03:59 PST** and **January 23, 03:59 PST**, respectively. The earlier January 15
reference is consistent with Pacific local time; always include the timezone
when communicating the deadline. Recheck the official page before submission.

| Window | Required output and decision |
| --- | --- |
| Dec 1–6 | GPU/gateway qualification, first realistic three-task performance cases, 27-run pilot, scorer evidence, initial Leader adapter. Diagnose integration first; a positive policy result is not required. |
| Dec 7–13 | Freeze family partitions and cost/metric choices. Expand admitted tasks, complete matched Leader controls, run bounded prompt/config optimization and its closest feasible baseline. |
| Dec 14–20 | Unseen-family and pinned KernelBench transfer; freeze method/baseline choices. Decide whether evidence supports a mechanism paper, evaluation paper, or a narrower contribution. |
| Dec 21–27 | Targeted ablations, process-scoring feasibility if justified, noise/uncertainty analysis, semantic adjudication, and failure cases. Do not start a new broad research direction. |
| Dec 28–Jan 3 | Freeze code, contracts, splits, metrics, and selection rules; run untouched final evaluation; package reproducibility artifacts. Draft figure captions and claim/evidence table. |
| Jan 4–7 | Write the first complete paper draft from actual evidence. Resolve gaps in explanation and reproducibility; rerun only necessary, declared checks. |
| Jan 8–13 | Internal review, authorship/title/abstract alignment, and reproducibility check. **Internal abstract submission target: January 13 PST**, with buffer before the official deadline. |
| Jan 14, 23:59 AoE | Official abstract deadline, equivalent to Jan 15, 03:59 PST. |
| Jan 15–21 | Revise argument, figures, limitations, appendix, and artifact instructions; make sure all reported numbers regenerate. |
| Jan 22, 23:59 AoE | Official full-paper deadline, equivalent to Jan 23, 03:59 PST. Verify current formatting and submission requirements before final upload. |

Keep weekly Monday 4 p.m. Pacific check-ins in the team workflow; this handoff
does not create a calendar event. Prepare a brief milestone update with the
new result, evidence links, failures, and the next concrete task. Maintain an
accurate record of AI-assisted code/research work for the submission's required
disclosure; consult the current author instructions for the final statement.

If the ICML submission is not accepted, the planned next target is NeurIPS
2027. Use the reviews and remaining evidence gaps to define the revision;
verify that venue's official dates and requirements when planning it. Do not
invent a NeurIPS deadline now.

## 10. Working rules and stopping conditions

Make small coherent commits with meaningful regression tests for evaluator,
accounting, recovery, eligibility, and policy behavior. Run the relevant tests
while developing and the repository CI gate before publishing. Create/review
PRs against the current base and merge only the tested exact head when all
required checks pass. Preserve contributor attribution and historical reports.

For every milestone, report:

1. What code changed and the exact commit/PR.
2. What actually ran: CPU test, mocked transport, scripted end-to-end run,
   real model call, or real GPU measurement.
3. Which evidence passed, failed, or remains unrun, with artifact paths.
4. Actual consumed/reserved budget and any unknown usage.
5. The next executable step and the specific remaining blocker, if any.

When the environment blocks a stage, keep moving on independent useful work:

| Blocker | Record and continue with |
| --- | --- |
| No GPU / incompatible CUDA | Save the blocked state and environment facts; repair CPU-testable implementation, adapters, manifests, replay, and analysis. Do not emit performance numbers. |
| No configured gateway/model/key | Record only the missing configuration name; use offline fixtures and transport tests. Never log or invent credentials. |
| Oracle/reference failure | Quarantine that task, add a regression, repair semantics/oracle, and requalify under a new version; run admitted tasks separately. |
| Unstable/unsupported profiler | Preserve raw evidence; diagnose measurement/runtime support. Do not treat missing timing as a speedup. |
| Exhausted approved allocation | Stop further paid/GPU jobs at the cap; analyze completed runs and prepare a bounded next manifest with exact required resources. |
| Failed/null research hypothesis | Preserve and explain it; revise the mechanism using development data or narrow the paper claim. |

Do not stop merely because the first PR passes or because the plan is written.
Continue to the next unmet acceptance gate that the available environment and
allocation permit. Never report unrun experiments, private generalization,
SOTA, or an award as accomplished work.
