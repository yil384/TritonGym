# TritonGym 2.0 research protocol

November 30, 2026. Proposed experiments, not completed results.

For executable server commands, implementation gates, and the complete
continuation brief, use the [Claude Code handoff](CLAUDE_CODE_HANDOFF.md).
The merged public runner supplies the initial policies and accounting. The
shared scorer/profile path must still be qualified on the actual GPU before
it supports performance claims; no such results are established by CPU CI.

## Research question and contribution

**Can a controller learn when to repair, optimize, restart, revisit, or stop,
and transfer those decisions to unseen operator families while improving
verified kernel quality per total budget?**

The contribution must connect trustworthy evaluation with a tested control
mechanism. More tasks, a stronger model, or additional attempts alone cannot
establish that mechanism. An ICML submission is the goal; superiority and
awards depend on evidence and external review.

Yichen leads benchmark admission, explicit inputs, reference semantics, private
cases, and evaluation integrity. Yogya's harness contributions cover adapters,
policies, shared execution, Triton eligibility, timing, and traces. Yichen or an
assigned coding agent may advance either implementation track, with an explicit
handoff and preserved contributor attribution. See the
[evaluation contract](tritongym2-evaluation-contract.md) and
[weekly deliverables](tritongym2-weekly-plan.md). The public pilot and expansion
are development data; CPU checks do not certify GPU correctness or performance.

## Closest work and required differentiation

| Primary source | Established idea; implication here |
| --- | --- |
| [FlashEvolve](https://arxiv.org/abs/2605.08520) | Asynchronous orchestration, artifact tracking, and adaptive control accelerate agent evolution. Reuse infrastructure if useful; distinguish wall-clock acceleration from better decisions. |
| [ChipMATE](https://arxiv.org/abs/2605.12857) | Joint Verilog/Python agent training, mutual verification, and backtracking. Verification and backtracking alone are not new; our references are independently specified. |
| [TritonDFT](https://arxiv.org/abs/2603.03372) | Expert workflows and Pareto-aware configuration for DFT. Test learned, state-dependent control beyond an expert script. |
| [AFlow](https://arxiv.org/abs/2410.10762) | Searches code-represented workflows using execution feedback. Separate offline workflow search from online decisions. |
| [GEPA](https://arxiv.org/abs/2507.19457) | Reflective prompt evolution uses execution traces. Include a prompt-only optimization baseline. |
| [Meta-Harness](https://arxiv.org/abs/2603.28052) | Optimizes harness code using prior code, scores, and traces. This is a close baseline if we claim code-level harness evolution. |
| [KernelBench](https://proceedings.mlr.press/v267/ouyang25a.html) | Evaluates correct and efficient GPU kernels and feedback-driven refinement. Use its documented metrics and a pinned version for transfer. |
| [AgentPRM](https://arxiv.org/abs/2511.08325) | Scores agent steps through future promise and progress. Intermediate scoring itself is not new; test its validity and usefulness here. |

## Falsifiable hypotheses

1. **Evaluation reliability:** strict structure, finite-value, mutation, and
   multiple-case checks change acceptance relative to the legacy evaluator.
   Cross-score the same frozen candidate corpus to measure false acceptance
   and ranking sensitivity. Adjudicate disagreements against reference
   semantics; repaired-evaluator agreement alone is not ground truth.
2. **Online control:** a dynamic policy improves verified quality at a fixed
   resource cap over fixed workflows, independent resampling, and Leader.
   Its planning calls count. A null or negative result remains reportable.
3. **Transferable optimization:** trace-driven policy updates outperform the
   initial and manually tuned policies on unseen families after accounting
   for outer-search cost. Compare GEPA-style prompt optimization; add
   Meta-Harness-style code search before claiming code-evolution superiority.
4. **Optional process feedback:** intermediate scores improve selection or
   stopping beyond final-outcome feedback after charging scoring overhead.

For online control, expose a typed state containing failure category,
per-case public checks, available profiling evidence, best verified candidate,
history, and remaining resources. Log the selected action, its intended test,
and the evidence that would justify continuing. The fixed policy receives the
same tools and observations but follows a declared action schedule.

Initially, “RSI” means bounded optimization of versioned prompts and controller
settings. Keep the evaluator, task definitions, splits, and resource limits
immutable. Do not imply that a fixed optimizer updating prompts demonstrates
unrestricted recursive self-improvement. Expand to controller code only after
regression gates and relevant code-search baselines exist.

## Experiment sequence and accounting

**Start small:** three operators (`add`, `log_softmax`, `matmul`) × dynamic,
fixed, and resampling policies × three independent runs = **27 runs**. Leader
adds nine runs if ready. Use at most ten model calls and ten evaluation batches
per run, following the agreed pilot. Resampling generates each candidate from
the original prompt without earlier candidate feedback. This pilot diagnoses
integration and variability; it does not establish broad superiority.

Create a manifest without executing anything (replace the model placeholder):

```bash
python scripts/plan_harness_experiments.py \
  --pack benchmark/taskpacks/development.json \
  --model YOUR_EXACT_MODEL_VERSION --output reports/plan.json
```

The default reserves at most 270 model calls, 270 evaluation batches, and
1,080 individual case checks for 27 runs. All remain `not_run`. Planning counts
toward the call cap. Add `--validation-families FAMILY_NAME` to partition the
whole public pack by family for development/selection validation; this never
creates a private final suite. Only `--operators` determines scheduled jobs.

| Stage | Controlled comparison | Advance only when |
| --- | --- | --- |
| Online decisions | Dynamic / fixed / resampling / Leader; same frozen model, tools, cases, scorer, isolation, decoding, and hard caps | Traces and resource accounting are complete; admitted cases pass GPU checks |
| Outer optimization | Initial / manual / trace-optimized policy; then prompt-only and code-search baselines as applicable | Search budgets and candidate-selection rules are frozen before results |
| Generalization | Frozen winners on unseen families and a second benchmark | No final feedback selected methods or candidates |
| Mechanism | Remove state conditioning, reflective updates, or process scores individually | Each ablation answers a stated hypothesis |

After the pilot, predeclare two model versions and two feasible budget levels;
avoid a large Cartesian product. Freeze operator-family development,
validation, and final splits before optimization. Keep aliases and close
variants together. Hidden shapes within known families and unseen-family
generalization are separate tests. Repeated validation informs development;
it is not untouched evidence. Publish the split construction and exclusions.

Keep actual final cases outside the agent filesystem. Freeze candidate bytes
before private evaluation and return no private feedback to the policy.
The current API/hash boundary is not a security sandbox. Establish restricted
execution before describing hidden evaluation as enforced isolation.

Report all-case correctness, verified speedups, and a predeclared threshold
metric such as KernelBench's `fast_p`. Distinguish speedup against PyTorch from
legacy oracle-based `Perf@1`. Count incorrect/failed tasks as zero in threshold
metrics; separately show timing distributions among correct submissions.
Aggregate cases within operators, then report family-level summaries so
duplicated variants cannot inflate coverage. Specify aggregation before runs.

Record model calls, input/output and available reasoning tokens, evaluation
batches **and cases**, GPU time, wall time, compilation/warmup, failures, and
hardware/software versions. Include planning, judging, and failed calls.
Profiling is an additional bounded tool, with its own attempts, correctness
sweeps, warmup, and measured calls recorded. A correctness-only manifest's
batch reservation does not include this extra work. CUDA-event sample time is
not total GPU occupancy; retain wall time and distinguish measured from
unobserved costs. Do not infer zero usage from a missing provider field.
Report outer-search cost separately and the deployment volume required to
amortize it. Compare quality–cost curves, not only nominal call caps. Pair
methods by task; uncertainty estimates must respect operator/family clusters
rather than treat every case or repeated timing as independent evidence.

KernelBench transfer supports kernel-domain generality. A claim about general
agent workloads additionally needs a non-kernel benchmark with its own trusted
adapter; otherwise narrow the claim.

## Benchmark reliability and admission

Use the same frozen corpus to compare legacy and repaired verification. Include
ordinary correct/incorrect candidates and deliberately constructed failures:
non-finite outputs, broadcastable wrong shapes, missing in-place mutations,
complex-component errors, and integer errors above floating-point exactness.
Add runtime eligibility probes for pure PyTorch and dummy Triton launches
followed by PyTorch computation. Distinguish these diagnostic probes from
naturally generated model failures when reporting prevalence.

Adjudicate disagreements against the task semantics and an independent
calculation or reviewed implementation. Keep candidate source hashes, evaluator
versions, outcomes, and reasons. Report both acceptance changes and whether
method rankings change; do not infer a real-world failure rate from an
adversarial probe corpus alone.

Keep correctness cases and representative performance cases separately
versioned. Add a task only after validating domains, deterministic reference
behavior, strict output/mutation checks, independent oracle correctness on GPU,
eligibility, and stable timing. Publish the admission status and exclusions.
Legacy wrappers with the same mathematical contract remain one canonical task.
Do not count a new shape as a new task or silently exclude a hard task after
observing method results.

The initial runtime eligibility policy and subprocess boundary are scoped
engineering checks, not complete anti-cheating or security guarantees. State
what is observed, which operations are allowed, and what fails closed. Final
evaluation must add restricted execution before claiming enforced secrecy.
The public profiler initially instruments candidate execution differently from
the trusted oracle path. Measure that overhead and freeze a matched timing
protocol before making paper-level speed claims; low sample dispersion alone
does not rule out systematic measurement bias.

## Process scoring: a bounded exploration

First annotate ten development decisions from saved traces: legal tool use,
information gained, verified immediate progress, and terminal outcome are
separate fields. Judge decision quality from information available at the time,
with annotators initially blinded to later success. A useful diagnostic step
may make no immediate performance gain.

Next select five reproducible checkpoints. Branch into two feasible actions
and run two bounded continuations each: twenty continuation runs at a
predeclared additional budget. Restore identical candidate history, inputs,
and resources; match seeds where supported and retain all failures. Estimate
the difference in verified terminal utility and cost. This is a noisy local
counterfactual estimate, not a universal causal label; stochastic continuations
and imperfect state restoration limit inference.

Compare a simple rubric with these estimates on separately held-out decisions.
Only then test score-guided selection against outcome-only selection. Do not
train or advertise a reliable PRM from ten labels, replace correctness checks
with an LLM judge, or multiply uncalibrated step scores across different-length
trajectories. Keep this exploration outside the official benchmark score until
calibration and downstream usefulness are demonstrated.

## Calendar and decisions

| Dates | Deliverable and decision |
| --- | --- |
| Dec 1–6 | Reliable 27-run pilot, shared scorer, reproducible traces, GPU admission evidence; harness draft by Dec 6. |
| Dec 7–13 | Bounded policy optimization and held-out validation. If benefits disappear after cost accounting, repair the mechanism or retain the simpler policy. |
| Dec 14–20 | Unseen-family and cross-benchmark transfer; freeze method and baseline choices. |
| Dec 21–27 | Targeted ablations, uncertainty, failure analysis; optional process-scoring pilot. |
| Dec 28–Jan 3 | Freeze code, splits, scorer, and candidate-selection rules; final evaluation and reproducibility bundle. |
| Jan 4–7 | Write the complete first paper draft using supported claims and actual figures. |
| Jan 8–13 | Internal review and reproducibility check; internal abstract submission target is **Jan 13 PST**. |
| Jan 14, 23:59 AoE | Official ICML 2027 abstract deadline, equivalent to Jan 15, 03:59 PST. |
| Jan 15–21 | Revise the paper, appendix, limitations, and artifact instructions; regenerate every reported number. |
| Jan 22, 23:59 AoE | Official ICML 2027 full-paper deadline. |

The [official call for papers](https://icml.cc/Conferences/2027/CallForPapers)
and [November 24 announcement](https://blog.icml.cc/2026/11/24/new-peer-review-policies-for-icml-2027/)
were checked November 30, 2026. The deadlines convert to January **15, 03:59
PST** for abstracts and January **23, 03:59 PST** for papers. Thus a January 15
reference can be correct in Pacific local time; include the timezone in every
deadline communication. Recheck official dates and author requirements before
submission. The January 4 drafting milestone remains unchanged.

**Go/no-go:** no scored admission without GPU reference/oracle checks and
adversarial verifier regressions; no generalization claim from development
cases; no controller-superiority claim without matched-budget improvement;
no broad-harness claim without cross-domain evidence. If those claims fail,
retain the reliable benchmark, evaluation findings, and negative results,
then revise the paper's contribution rather than enlarge unsupported claims.
