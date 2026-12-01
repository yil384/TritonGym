# TritonGym 2.0: benchmark and harness work plan

Updated November 30, 2026. Work dates use Pacific time; submission deadlines
explicitly use AoE. This plan covers the immediate implementation work and the
remaining path to a January 4 paper draft.

Implementation update: the verifier changes from PR #6, including numeric
review fixes, are integrated through PR #9. The
[public experiment runner](tritongym2-experiment-runner.md) now supplies the
adapter, starting dynamic/fixed/resampling policies, charged-call accounting,
saved traces, resume checks, and descriptive summaries. The shared GPU
scorer/profile path adds an opt-in development tool that still needs actual
device qualification. Next are GPU validation, gateway verification, realistic
performance cases, and the first real comparison; offline smoke results do not
establish these. The [Claude Code handoff](CLAUDE_CODE_HANDOFF.md) contains the
executable server sequence and full acceptance gates.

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

Advance both tracks using the available contributors and coding environment.
The implementation owners below may be Yichen or an assigned coding agent;
preserve Yogya's existing work and hand off a tested next task rather than
duplicating infrastructure. Process scoring remains an optional exploration
after the core comparison works.

| Milestone | Owner | Concrete output and acceptance |
| --- | --- | --- |
| Close the PR #6 review issue | Completed through #9 | Original verifier fixes and numeric regressions are integrated; record the merged version before rerunning GPU counts. |
| Connect the adapter to the public task pack | Initial implementation ready | Reuse `ExperimentSession.task()` and `check()`; exercise the existing three-policy runner on `add`, `log_softmax`, and `matmul`. Private evaluation is unavailable to this interface. |
| Qualify common execution and scoring | Harness implementer, reviewed with Yichen | Run actual CUDA correctness, eligibility, and timing probes with the shared implementation. Reject pure PyTorch and dummy-launch fallback; retain instability, oracle failures, and unsupported runtime states. |
| Add representative performance cases | Benchmark implementer | Separate versioned public cases for `add`, `log_softmax`, and `matmul`, with meaningful sizes/layouts/precisions, independent correct oracles, and qualified timing. The small CI pack stays available. |
| Produce the first repeated comparison | Harness implementer | Dynamic, fixed-workflow, and resampling policies on the three starting operators, three independent runs per cell: **27 runs**. Record correctness, qualified timings, calls, all available tokens, evaluations, profiling work, wall time, and failures. |
| Extend baseline coverage | Harness implementer | Adapt Leader to the shared session while preserving its policy, then run another nine pilot runs. No direct model/evaluator calls may bypass accounting. |
| Complete the December 6 milestone | Available implementers | Working tested code, device qualification reports, run commands, real traces, and a validated comparison table or an exact environment blocker. A positive dynamic-policy result is not required. |
| Repair and admit benchmark cases | Benchmark implementer, led by Yichen | Use health reports to prioritize valid inputs, deterministic references, observable side effects, and tolerance weaknesses. Admit only GPU-checked oracles and stable eligible measurements; keep exclusions visible. |

For the repeated comparison, keep the model version, decoding configuration,
case set, and hard resource limits fixed across methods. Three runs are a pilot
measurement of variability, not sufficient evidence of broad superiority.
Report actual resource use: fewer output tokens alone do not establish lower
total cost. Preserve a negative result if a fixed policy performs better.

### Preserve and align existing evidence

Collect the existing per-operator H100 JSON and the exact probe script, together
with the repository commit, device/software versions, shape index, seed, and
evaluator settings. Include the compiler-crash and reference/oracle-failure
rows. This lets the benchmark repair work align with the observed failures
without requiring the harness contributor to own every broken operator.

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
  protocol.

## Remaining schedule

| Window | Deliverable |
| --- | --- |
| Dec 14–20 | Freeze policies/baselines; evaluate unseen families and pinned KernelBench transfer. Review overlap and avoid final-feedback tuning. |
| Dec 21–27 | Complete mechanism ablations, noise/uncertainty analysis, failure study, and a bounded process-scoring pilot if useful. |
| Dec 28–Jan 3 | Freeze evaluation and selection rules, run untouched final evaluation, and assemble reproducibility artifacts. |
| Jan 4–7 | Write the complete first draft from supported claims and actual results. |
| Jan 8–13 | Internal review and reproduction check; **Jan 13 PST** is the internal abstract submission target. |
| Jan 14, 23:59 AoE | Official abstract deadline, equivalent to Jan 15, 03:59 PST. |
| Jan 15–21 | Revise the paper, appendix, limitations, and artifact instructions. |
| Jan 22, 23:59 AoE | Official full-paper deadline. |

The [ICML 2027 call for papers](https://icml.cc/Conferences/2027/CallForPapers)
and [official November 24 announcement](https://blog.icml.cc/2026/11/24/new-peer-review-policies-for-icml-2027/),
checked November 30, 2026, specify January **14** as the abstract's AoE date,
which is January **15 at 03:59 PST**. The full-paper deadline converts to
January **23 at 03:59 PST**. Include the timezone when communicating these
dates, and recheck the official page before submission.

The [evaluation contract](tritongym2-evaluation-contract.md) explains the
public/final boundary and the distinction between pilot measurements and
legacy benchmark scores.
