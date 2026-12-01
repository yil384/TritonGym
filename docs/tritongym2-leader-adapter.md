# Leader-SS: shared-session Leader adaptation

`benchmark/experiments/leader_adapter.py` runs the historical
`LeaderAgent.execute_workflow` decision rules inside the shared
`ExperimentSession`. Report it as **Leader-SS (shared-session adaptation)**,
never as a faithful reproduction of the historical Leader agent.

`benchmark/agents/leader_agent.py` (one commit, `3002718` "Initial public
release") is left unchanged as the historical baseline. The adapter pins its
bytes (`HISTORICAL_SOURCE_SHA256`, `leader_adapter.py:28`) and refuses to run
if they change. The adapter subclasses `LeaderAgent` without its constructor
(`leader_adapter.py:97-114`). It calls the original prompt and history helpers
unchanged:

- `_build_diff_based_generation_prompt` (`leader_agent.py:217`)
- `_build_analysis_prompt` (`leader_agent.py:664`); `_make_context_serializable`
  (`:696`) is called unchanged and only its key order is fixed (change 10)
- `_extract_recommendations`, `_store_code_history`, `_store_code_diff`
- `_get_previous_diff_for_prompt` and `decode` (`leader_agent.py:999`)

The system prompts at `leader_agent.py:194` and `:369` and the default
instruction at `:950` are copied literally. A test checks that they still
appear in the pinned source.

## Frozen identity

`FROZEN_CONFIG` (`leader_adapter.py:44-71`) contains:

- the label and pinned source hash
- `max_iterations=4` from the constructor default at `leader_agent.py:66`
- the historical control counter
- the system prompts and initial instruction
- the tool mapping and error-text limit
- the analysis-context key order and the pre-call check-budget guard
  (`adapter_version` 2; version 1 had neither, and no version-1 run exists)

`adapter_identity()` hashes that configuration. The runner stores the result
as `identity.metadata.leader_adapter` only for `leader` jobs, so the frozen
configuration is part of resume identity. The first trace action of every
Leader-SS run is `leader_adapter_started` with the same hash.

The reporter rejects these cases:

- a Leader run without that binding
- a configuration hash that does not match its content
- a non-Leader run that carries Leader metadata
- a summary that mixes Leader-SS configurations

A changed configuration requires a new output root.

## Tool mapping

| Historical tool (`leader_agent.py`) | Leader-SS | Reason |
| --- | --- | --- |
| `llm_code_generator` (`:114-120`, `:184-214`) | **Mapped** to `session.model(purpose="leader_generate")`. Same system and user prompts. The legacy file write to `generated_code/` (`:202-207`) is removed; the session saves candidate files and the trace. | Charged and traced. No raw client. |
| `llm_analyzer` (`:122-128`, `:362-381`) | **Mapped** to `session.model(purpose="leader_analysis")` for Step 1 and `purpose="leader_optimization_analysis"` for Step 7. | Planning/analysis calls count against the same model-call cap. |
| `llm_planner` (`:130-136`, `:383-392`) | **Not invoked.** It is registered but `execute_workflow` never calls it. | Same reachable behavior as the original. |
| `code_verifier` (`:138-144`, `:394-417`) | **Mapped.** The source precheck at `:405-406` is kept. The legacy compiler/verifier at `:408` is replaced by `session.check` on all public cases. | Shared, budgeted public checker. No legacy evaluator. |
| `performance_profiler` (`:146-152`, `:419-433`) | **Mapped** to `session.profile` when profiling is enabled, and only for publicly correct candidates. Otherwise latency is `unknown`. | Shared, separately capped profiler. No unmeasured timing. |
| `execution_evaluator` (`:162-168`, `:583-595`) | **Mapped.** The order is verify, then profile. `overall_success` follows the original rule. | — |
| `knowledge_retriever` (`:154-160`, `:571-581`) | **Not invoked.** It is unreachable from `execute_workflow`, and the knowledge base is never filled. | Same reachable behavior. |
| `web_searcher` (`:170-177`, `:597-606`, used at `:801-811`) | **Disabled.** It is treated as a search that returned `[]`, which the original `searcher` already returns on failure. The `leader_step` action records `web_search_disabled`. | No method has network tools. In the original, `search_results` never reached a prompt: the diff-based generation prompt ignores it, and the analysis serializer drops it. |

Every method has the same tools: model calls, public checks, and optional
public profiling under identical caps. No method has web search, retrieval,
or private feedback.

## Deliberate behavior changes

1. **Costs.** The abstract tool costs (`:120-177`) and the 40-unit budget
   (`:66`, `:779`, `:801`, `:811`, `:861`, `:896`) are not costs. The counter
   is kept only to preserve the original gates, and it is recorded in
   `leader_step` actions. At the defaults it never binds within four
   iterations. Real calls, tokens, check batches, and profile work come from
   the session ledger. `get_token_usage` (`:977`, `:993`) is not used.
2. **Per-call max tokens.** The historical limits were 8192 for generation
   (`:196`), 200 for analysis (`:371`), and 100 for the planner (`:390`).
   Every Leader-SS call uses the run's matched `--max-output-tokens`, the same
   setting as the other methods. The historical values are recorded in the
   configuration and not applied.
3. **Task input.** `torch_code` is the public task contract as sorted-key JSON
   (`leader_adapter.py:175`), which includes `reference_source`. It replaces
   the single-operator PyTorch source that `benchmark/cli.py` passed. Every
   generation prompt therefore contains the full public contract, as the
   fixed policy's prompt does. The initial instruction is the historical
   default, which is also the CLI default. The historical prompt text still
   says "AMD GPU optimizations" and asks for SEARCH/REPLACE diffs; it is not
   edited.
4. **Error text.** A public check failure becomes
   `status=...; case <id>: <status> <message or first 3 mismatches>`, cut to
   4000 characters (`leader_adapter.py:123-134`). This replaces the
   legacy compiler or verifier message. When a profile finds repeated-call
   incorrect output, the error is
   `public profile found repeated-call incorrect output`.
5. **Latency.** The historical single `latency_ms` from the legacy
   evaluator (`:427`) is replaced. Leader-SS uses the geometric mean of
   per-case candidate median times from a *qualified* shared profile
   (`leader_adapter.py:137-147`); otherwise it is `unknown` (infinity for
   comparison). The best-candidate rule stays strictly lower latency
   (`:851`), so without timing the first passing candidate wins.
6. **Failed provider calls.** The original has no exception handling, and
   some historical clients retry internally (for example
   `clients/google_client.py:32-51`). Leader-SS makes exactly one charged
   attempt per call. A failure is recorded as `leader_model_call_failed` and
   then treated as an empty reply: analysis becomes `""`, and generation
   follows the original empty-code path (`:828-830`). There is no retry; the
   next workflow step is the next charged call. If every call fails, the run
   status is `model_error`.
7. **Malformed output.** The historical `decode` raises on an empty fenced
   block. Leader-SS treats that, an empty reply, and a precheck failure as
   `leader_invalid_generation`. The model call is still consumed, and no
   check runs except as the original rules require.
8. **Final selection** (`leader_adapter.py:268-280`). If the stored best is
   no longer publicly correct after a later recheck or profile, the adapter
   selects a still-correct checked candidate instead, choosing the first one
   with the lowest latency. With no success, the original returns the last
   *generated* code, which may be unchecked (`:908`). Leader-SS returns the
   last *checked* candidate, selected by exact hash, or nothing. It never
   submits unchecked code.
9. **Stopping.** The model-call, check, and profile caps can end the
   workflow at any step (`model_budget_exhausted`,
   `evaluation_budget_exhausted`). Before each iteration's analysis and
   generation, and before an optimization analysis, Leader-SS applies the
   baseline policies' guard: if fewer than one check batch or fewer case
   checks than public cases remain, it stops with
   `evaluation_budget_exhausted` without another model call, so it never
   pays for a generation that cannot be checked. Evaluator or profiler infrastructure
   failures stop the run with status `evaluator_error`. Leader-SS does not
   add calls to match other methods' usage.

10. **Analysis context order.** The historical `_make_context_serializable`
    iterates a set literal (`:698-701`) and `_build_analysis_prompt` dumps
    the result without `sort_keys` (`:670`), so the `Context:` block's key
    order, and thus the prompt bytes, depended on `PYTHONHASHSEED`. Leader-SS
    keeps the historical keys, values, and truncation but emits keys in the
    order written in that source (`CONTEXT_KEY_ORDER`, recorded in the frozen
    configuration). Prompts are therefore identical across processes,
    resumes, and replications; a test checks this under several hash seeds.

## Not yet established

Only CPU tests and the offline scripted fixture exercise this adapter. That
covers prompt routing, budget accounting, resume, and reporter validation.
No model run, GPU profile, or Leader-SS result exists. Running the nine
initial Leader-SS runs on the lab model and GPU is the next step. They must
use the same model, cases, caps, and settings as the 27-run pilot.
