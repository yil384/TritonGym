# TritonGym 2.0: benchmark and harness work plan

Updated November 30, 2026. Dates use Pacific time. This plan covers the next two
weeks, with a concrete harness draft due December 6.

Implementation update: the verifier changes from PR #6, including numeric
review fixes, are integrated through PR #9. The
[public experiment runner](tritongym2-experiment-runner.md) now supplies the
adapter, starting dynamic/fixed/resampling policies, charged-call accounting,
saved traces, resume checks, and descriptive summaries. The next work is GPU
validation, gateway verification, the first real comparison, and shared
eligibility/timing; these are not established by offline smoke results.

## What is ready on the benchmark side

This branch supplies a versioned public task pack, deterministic input
construction, strict per-case output and mutation checks, a final-evaluation
entry point for external cases, and CPU regression tests. It also supplies an
audit of the legacy datasets with explicit tested, failed, and skipped states.

These are development foundations. CPU checks do not certify GPU oracles or
establish performance. The legacy audit is not a claim that all 139 Standard
operators are repaired, and it does not independently reproduce Yogya's H100
results. Use the actual reports to state coverage.

Start here:

```bash
python -m pytest tests/ci -q
python -m benchmark.taskpacks.cli validate \
  --pack benchmark/taskpacks/pilot.json \
  --device cpu --output reports/pilot-cpu.json

python scripts/audit_benchmark_health.py \
  --dataset all --device cpu --timeout 10 \
  --max-input-elements 2097152 --workers 4 \
  --output reports/benchmark_health/legacy_cpu.json
```

The audit inventories Standard, OOD, and DSL operators. Its bounded CPU probes
use the legacy first-shape inputs. Timeout, excessive input size, missing
dependency, and runtime failure must remain visible; a skipped probe is not a
passing operator. Static warnings about random numbers or input domains are
triage hints, not proof of an incorrect reference.

## November 30–December 6: a reliable harness comparison

Yogya's approximate 20-hour development budget should prioritize the first
three milestones. The additional action vocabulary and process-scoring model
are optional explorations after the core deliverable works.

| Milestone | Owner | Concrete output and acceptance |
| --- | --- | --- |
| Close the PR #6 review issue | Completed through #9 | Original verifier fixes and numeric regressions are integrated; record the merged version before rerunning GPU counts. |
| Connect the adapter to the public task pack | Initial implementation ready | Reuse `ExperimentSession.task()` and `check()`; exercise the existing three-policy runner on `add`, `log_softmax`, and `matmul`. Private evaluation is unavailable to this interface. |
| Stabilize common execution and scoring | Yogya, reviewed with Yichen | All methods receive the same process isolation and evaluator. Open separate Triton-eligibility and timing PRs, each with tests and its effect on reported results. Record any unfinished GPU validation explicitly. |
| Produce the first repeated comparison | Yogya | Dynamic, fixed-workflow, and resampling policies on the three starting operators, three independent runs per cell: **27 runs**. Record correctness, per-case timings where measured, calls, input/output tokens, evaluations, wall time, and failures. |
| Extend baseline coverage | Yogya, if time permits | Run Leader under the same repaired infrastructure, ideally another nine runs. Expand to the remaining pilot tasks only after the initial comparison is reliable. |
| Deliver the draft harness PR by December 6 | Yogya | Working code, CPU tests, run commands, readable traces, and the comparison table. List limitations; a positive dynamic-policy result is not required for this milestone. |
| Repair and admit benchmark cases | Yichen | Use health reports to prioritize valid inputs, deterministic references, observable side effects, and tolerance weaknesses. Run GPU oracle checks before declaring an operator ready for scored comparisons. |

For the repeated comparison, keep the model version, decoding configuration,
case set, and hard resource limits fixed across methods. Three runs are a pilot
measurement of variability, not sufficient evidence of broad superiority.
Report actual resource use: fewer output tokens alone do not establish lower
total cost. Preserve a negative result if a fixed policy performs better.

### Send Yichen the existing evidence

Please share the per-operator H100 JSON and the exact probe script, together
with the repository commit, device/software versions, shape index, seed, and
evaluator settings. Include the compiler-crash and reference/oracle-failure
rows. This lets the benchmark repair work align with the observed failures
without asking Yogya to own every broken operator.

Yogya may fix a clear, isolated benchmark defect directly in a separate PR with
a regression test. For changes to task semantics, tolerances, or score
aggregation, align the contract with Yichen before using the new numbers in
comparisons.

### Optional process-scoring exploration

Annotate ten decisions from saved traces. Record the state visible before the
decision, chosen action, plausible alternative, immediate outcome, and final
outcome. Distinguish whether a tool call was valid, whether it produced useful
information, and whether it improved a verified candidate. These are candidate
labels to discuss, not a new reward function or benchmark score yet. Do not
use private final results to label decisions used for policy development.

## December 7–13: a controlled RSI pilot

Begin after the baseline comparison and evaluation contract are stable.

1. Freeze development and validation task/case splits and a fixed evaluation
   budget. Keep the paper's private test suite outside both splits.
2. Allow changes to versioned policy prompts and controller settings only.
   Keep task definitions, reference code, tests, verifier, resource limits, and
   reported metrics fixed.
3. Generate policy candidates using development feedback. Evaluate each on the
   same validation cases and budget. Promote a candidate only if it preserves
   the required correctness and improves the agreed validation objective.
   Record unsuccessful candidates as well as promotions.
4. Compare the starting policy, manually tuned policy, and RSI-selected policy
   under the same resource limits. Preserve the starting policy as an anchor.
5. Prepare one short report with the policy change, validation evidence, cost,
   and failures. Choose the next benchmark adapter based on what this pilot
   actually demonstrates.

Validation feedback is part of development; it is not an untouched test set.
Do not report the best validation run as final generalization performance.

## Communication and milestones

- Keep the weekly Monday 4 p.m. Pacific online check-in.
- Short email updates and concrete failing examples are welcome between
  meetings; do not wait a week on an interface or infrastructure blocker.
- January 4 remains the planned start of paper drafting. The work before then
  should produce reproducible builds, experiments, and a stable evaluation
  protocol. Conference dates must be checked against the official call before
  making the final submission schedule.

The [evaluation contract](tritongym2-evaluation-contract.md) explains the
public/final boundary and the distinction between pilot measurements and
legacy benchmark scores.
