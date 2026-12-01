# TritonGym 2.0 pilot evaluation contract

This contract connects Yichen's benchmark work with Yogya's harness. The pilot
task pack is a new, versioned development protocol. It does not replace the
legacy benchmark, change its published scores, or establish GPU performance.

## Ownership and integration

| Component | Owner | Interface |
| --- | --- | --- |
| Task definitions, valid inputs, reference semantics, observable mutations | Yichen | `benchmark/taskpacks/pilot.json`, `references.py` |
| Input construction and correctness checks | Yichen | `benchmark/taskpacks/core.py` |
| Adapter, controller, fixed/resampling baselines, run traces | Yogya | Wrap the task-pack API; keep benchmark rules out of policy code |
| Triton eligibility and timing improvements | Yogya, reviewed together | Separate PRs; one shared implementation for every agent |
| Private final cases and benchmark admission | Yichen | Outer evaluation runner, outside the agent's tool interface |

The core entry points are `load_pack`, `load_task`, `materialize_case`, and
`check_candidate`. Their implementation is the source of truth for arguments
and returned fields. The command-line entry points below provide an initial
integration check without calling a model.

A minimal adapter integration can reuse the existing core rather than copy its
comparison rules:

```python
from benchmark.taskpacks.core import load_pack, load_task, public_task, check_candidate

pack = load_pack()
spec = load_task(pack, "add")
task_description = public_task(spec, pack["protocol_version"])
check = check_candidate(
    spec, candidate_source, protocol_version=pack["protocol_version"],
    device="cuda", timeout=30,
)
```

`check_candidate` runs correctness in a fresh process. It does not measure
latency or check Triton eligibility; those fields explicitly say
`not_measured` and `not_checked`. The opt-in
[shared GPU profiler](tritongym2-gpu-scoring.md) provides additional runtime
eligibility, repeated correctness, and synchronized invocation timing through
the [budgeted experiment session](tritongym2-experiment-runner.md). Its output
is public diagnostic feedback, not an official scored submission; actual GPU
admission and timing-bias checks remain required. CPU stand-ins are useful only
for integration tests. `task_definition_sha256`,
`reference_sha256`, `candidate_sha256`, and `protocol_version` identify the
checked artifacts; CLI reports additionally include the input pack-file hash.

## Public tasks and checks

`task()` should expose the reference specification, entry point, allowed input
shapes and domains, dtypes, layouts, scalar arguments, and public development
cases. It must also explain required side effects. For example, the pilot
`adam_update` task checks both the returned parameter tensor and the updated
momentum tensor.

`check(code)` may use public cases only. Return structured per-case results and
preserve the cause of failure: compile/import error, runtime error, timeout, or
wrong output. A failed or timed-out evaluation still consumes the evaluation
budget. An evaluator or machine failure must be recorded separately from a
candidate correctness failure.

Inputs come from each case's declared distribution, rather than a global
floating-point normal distribution. Masks, indices, quantized inputs, and
probabilities need their own valid domains. Each reference and candidate gets
fresh inputs with identical values. Compare both the returned outputs and
task-declared observable input mutations.

The pilot checks output structure, tensor shape and dtype before values.
Floating-point outputs use the task's declared absolute and relative
tolerances; integer and boolean outputs require exact equality. Complex
components must never be silently discarded. Non-finite reference results are
benchmark-health failures under this pilot's finite-output contracts.

For a task with multiple cases, all required cases must pass. Preserve case IDs
in results. Any timing comparison must pair candidate and baseline measurements
on the same case, device, and timing protocol.

```bash
python -m benchmark.taskpacks.cli validate \
  --pack benchmark/taskpacks/pilot.json \
  --device cpu --output reports/pilot-cpu.json

python -m benchmark.taskpacks.cli check \
  --task add --code /path/to/candidate.py \
  --device cpu --output reports/add-check.json
```

CPU validation checks reference semantics and evaluator behavior. It does not
validate a Triton kernel's GPU execution or measure its performance. The public
pilot shapes are deliberately inexpensive enough for CI; GPU performance cases
need a separate, recorded validation pass.

## Final cases stay outside the agent loop

1. The harness selects a submission using public feedback and stops editing it.
2. Freeze the exact source bytes and record their SHA-256 hash.
3. The outer runner loads the private case file and evaluates that same frozen
   submission. The private suite must contain genuinely distinct input cases,
   rather than public cases with renamed IDs.
4. Save the final report for the researcher. Do not send hidden-case outputs,
   failures, timings, or scores back to the controller for another attempt.

An internal `final=True` flag is acceptable only if it is not exposed as an
agent-callable option. A rerun for an infrastructure failure must retain the
same frozen submission; hidden scores cannot select a different candidate.

```bash
sha256sum /path/to/frozen-candidate.py

python -m benchmark.taskpacks.cli final \
  --task add --code /path/to/frozen-candidate.py \
  --cases-file /private/final_cases.json \
  --expected-sha256 YOUR_RECORDED_HASH \
  --device cuda --output /private/final-report.json
```

Do not commit actual private cases or expose their files, concrete shapes,
seeds, or answers in the agent workspace. Synthetic test fixtures used to test
this interface are not paper evaluation data.

**This is a workflow and API boundary, not a security sandbox.** A subprocess
can recover from a damaged CUDA context, but does not prevent arbitrary Python
from reading the host filesystem. A production hidden-evaluation service must
also restrict filesystem access and separate researcher reports from the agent
workspace. Do not describe a boolean flag or source hash as enforcing that
isolation by itself.

## Shared scorer and comparison rules

- Apply the same correctness implementation, process isolation, timing
  protocol, and resource accounting to every method, including Leader.
  Infrastructure fixes may be shared while each baseline's policy stays fixed.
- Count planning calls against the model-call budget. Record actual input and
  output tokens, model calls, evaluations, and wall time. Do not add dummy calls
  to a simpler baseline to make usage look equal.
- Use one agreed model version and decoding configuration within a comparison.
  Record the scorer/protocol version, task-pack hash, code commit, hardware,
  seeds, failures, and timing settings in the run report.
- Separate compilation and warmup from steady-state timing. Time candidate
  and baseline with identical settings, and report repeated measurements and
  their spread. Repeated timing of an in-place operator must not silently
  change the workload being compared.
- The current diagnostic profiler includes candidate runtime-guard and host
  completion overhead, with a different trusted-oracle instrumentation path.
  Measure that bias and freeze a matched protocol before publication-level
  latency claims; stable samples alone do not establish unbiased timing.
- A Triton eligibility check must distinguish useful computation from an unused
  decorator or a dummy launch followed by PyTorch arithmetic. Legitimate tensor
  allocation and metadata operations remain allowed. Document the check's
  actual coverage rather than claiming complete protection against gaming.
- After a scorer change, rerun comparisons using the same version. Preserve
  older reports and label their versions; do not mix the two score sets.

The legacy `Perf@1` numerator is the **oracle Triton latency**, and its
denominator is generated-kernel latency. A ratio against PyTorch must be named
explicitly, such as `speedup_vs_torch`; it must not silently become `Perf@1`.
The new pilot has no GPU-validated oracle set yet, so its CPU reports do not
contain official `Perf@1` results. Validate the oracle's correctness before
using its timing as a performance reference.

## Acceptance checks before the harness draft

- Correct candidates pass every required public case; wrong shape, non-finite,
  wrong dtype, zero-output shortcuts, and missing required mutations fail.
- A crash or timeout in one evaluation does not corrupt the next evaluation.
- Exhausted budgets and malformed model decisions cannot bypass accounting.
- The policy cannot request private checks or consume final-case feedback.
- Fixed, resampling, and dynamic policies share tools and evaluation settings.
- A saved run identifies the exact task pack, submission, model configuration,
  and scorer version so its results can be reproduced.

The repository's CPU checks run with:

```bash
python -m pytest tests/ci -q
```

See [the weekly plan](tritongym2-weekly-plan.md) for priorities and the GPU
evidence still needed.
