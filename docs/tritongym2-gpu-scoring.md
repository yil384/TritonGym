# Public GPU profiling protocol

The opt-in scorer in `benchmark/taskpacks/scoring.py` gives a harness public
performance feedback under the same correctness contract as the taskpack. It
does **not** change the legacy scorer or its reported numbers. Its metric is
**synchronized invocation latency relative to an explicitly supplied oracle**.
It is a diagnostic tool; every report keeps `scored_submission=false`,
`leaderboard_ready=false`, and `private_evaluation="not_run"`.

The implementation and CPU/mock tests are present. Real CUDA execution, CUPTI
compatibility, and useful performance shapes must still pass the server gates
below before any research comparison is reported. Passing CPU tests is not GPU
admission and provides no evidence of a speedup.

This page first describes the default diagnostic protocol (`diagnostic_v1`,
`tritongym.public-profile.v1`). A separately versioned publication-candidate
protocol, [`matched_replay_v1`](#matched-replay-protocol-matched_replay_v1),
is described at the end. **It is not yet GPU-qualified.** The two protocols'
numbers must never be mixed.

## What one attempt does

`profile_candidate(task, code, oracle_code, protocol_version=..., ...)` creates
a fresh spawned worker with a finite wall deadline. The worker removes the
common credential environment variables and any additional names supplied via
`redact_env`, while retaining CUDA/compiler configuration. This boundary
recovers from ordinary candidate crashes; it is not a security sandbox.

For each public case, the worker:

1. Creates the declared inputs and checks that the reference is finite,
   repeatable, and respects the declared mutation contract.
2. Loads the candidate and supplied oracle once for the attempt, then checks
   both on fresh copies of the case inputs. Compilation triggered by these
   initial calls is outside the measured intervals.
3. Observes a candidate invocation with the runtime eligibility policy. The
   policy requires real CUDA profiler events matching completed Triton JIT
   launches and permits Torch only for uninitialized allocation and tensor
   views. Pure Torch computation and a dummy Triton launch followed by Torch
   computation do not qualify.
4. Runs the configured warmup and measured repetitions. **Every invocation
   receives fresh input copies**, including in-place tasks. Every candidate
   invocation after the profiler probe is also guarded by the allocation/view
   policy and must complete a non-warmup Triton JIT launch. This catches routine
   post-probe Torch fallback and returns that only reuse a cached answer without
   launching Triton. The full CUDA profiler runs only for the earlier probe.
5. Checks every warmup and timed output, all declared mutated state, and all
   read-only inputs. These comparisons occur after the measured end event.
   Passing only an initial or final check is insufficient.
6. Makes another checked candidate/oracle invocation after the repetitions,
   using the same loaded function instances. Persistent state changes therefore
   remain visible instead of being erased by re-importing the candidate.

The candidate and oracle use the task's entry-point name. The oracle's exact
source hash is recorded, and it must satisfy the same correctness checks. The
scorer does not infer that an arbitrary supplied oracle is a handwritten Triton
kernel. The caller must identify and admit the oracle used for a comparison.

## Timing semantics

Each timed invocation follows this order:

1. Clone/reset inputs and synchronize completion of that preparation.
2. Record a CUDA start event and wait for that event to complete before invoking
   the source. This orders even a source's later side-stream launch after the
   measured start marker.
3. Run the candidate or oracle. Candidate runtime guards are active.
4. **Synchronize device completion before recording the end event.**
5. Record the end event, wait for completion, and obtain the event interval.
6. Validate outputs and input mutations outside the interval.

The completion barrier before the end event prevents a candidate from getting
an artificially small interval by launching work on another CUDA stream.
Recording an end event on the current stream and only synchronizing afterward
would not provide that guarantee.

The resulting interval includes host launch gaps, the host wait after the start
marker, and the host synchronization gap before the end event. Candidate dispatch/launch instrumentation also adds
overhead. The supplied oracle is not required to be Triton, so it is not subject
to that candidate-only runtime guard; this asymmetry is recorded explicitly.
The result is **not pure kernel time**, and `work.sampled_gpu_ms` is the sum of
these sampled event intervals, **not GPU-active utilization or total GPU cost**.

Input cloning/reset, correctness comparisons, and the initial compilation and
warmup calls are outside timed intervals but remain in total wall time and
invocation accounting. If a candidate triggers additional compilation during a
timed invocation, that delay remains in the interval; the scorer does not claim
that all possible recompilation was removed. No CUDA graph, minimum-latency
selection, or hidden retry is applied.

Candidate and oracle runs are paired. Their order alternates between
candidate/oracle and oracle/candidate, reducing the bias of timing the two
implementations in separate thermal periods. This does not remove GPU
contention, clock changes, or all order effects. Use an appropriately controlled
server and keep the raw samples.

### Summaries and qualification

Each case retains every positive finite sample, the median, linearly
interpolated 25th/75th percentiles, and relative interquartile range
`(q3 - q1) / median`. Both candidate and oracle must meet the same configured
variability limit. No slow outlier is silently discarded.

For a qualified case:

```text
speedup_vs_oracle = oracle_median_ms / candidate_median_ms
```

The whole-task diagnostic is the geometric mean of the per-case ratios, only
when **all public cases** are correct, eligible, measured, and stable. A later
case failure suppresses the aggregate score even if earlier cases were timed.
Zero, negative, or nonfinite durations, missing runtime evidence, and unstable
timing never produce an aggregate speedup.

The default settings are:

| Setting | Default | Accepted range |
| --- | ---: | --- |
| `warmup_iterations` | 5 | Integer 1–100 |
| `measured_iterations` | 20 | Integer 5–200 |
| `max_relative_iqr` | 0.25 | Finite number 0–1 |
| `timeout` | 120 seconds | Finite number greater than 0 and at most 3,600 |
| `max_input_elements` | 8,388,608 | Positive integer |

Thresholds and sample counts are part of the identity and must be fixed before
comparison. Do not loosen them after seeing a method's result. The permissive
threshold in the standalone runtime admission test exercises infrastructure;
it is not the research reporting configuration.

## Resource and failure accounting

`work_reservation(case_count, settings)` returns the maximum calls/checks to
reserve before the attempt. With `N` cases, `W` warmups, and `M` measurements:

| Work item | Reserved maximum |
| --- | ---: |
| Reference invocations | `2N` |
| Initial/final correctness calls per candidate or oracle | `2N` each |
| Candidate CUDA eligibility probe | `N` |
| Warmup calls per candidate or oracle | `NW` each |
| Measured calls per candidate or oracle | `NM` each |
| Candidate output/state comparisons | `N(3 + W + M)` |
| Oracle output/state comparisons | `N(2 + W + M)` |

Every started source invocation is charged, including failures. Earlier exits
retain actual known counters. If the worker dies or the deadline expires,
actual counters are `null`; the full reservation remains spent. The deadline
includes startup and evaluation, with a bounded terminate/kill cleanup period.
It cannot supply a device utilization measurement.

`candidate_correctness` is `true` only after all cases and all required
invocations have passed, `false` for an observed incorrect candidate or candidate
exception, and `null` when infrastructure, oracle failure, or incomplete work
prevents a full determination. In particular, a broken profiler must not be
counted as an incorrect candidate.

| Result status | Interpretation |
| --- | --- |
| `profiled` | All public cases qualify under this diagnostic protocol |
| `candidate_incorrect` / `candidate_error` | Candidate output/state failure or execution exception |
| `ineligible` | Explicit runtime policy violation or missing required Triton invocation |
| `timing_unstable` | Correct/eligible runs, but at least one timing distribution exceeds the limit |
| `reference_error` / `oracle_error` | Evaluation dependency failed |
| `eligibility_error` | CUDA profiler/runtime observation is unavailable or inconclusive |
| `timing_error` | Timing machinery or elapsed intervals are invalid |
| `blocked_no_cuda` | No GPU is available; no source is executed and no CPU timing is substituted |
| `timeout` / `worker_error` | Work is incomplete and actual usage may be unknown |
| `sources_changed` | An evaluation source changed during the attempt; discard qualification |

Reports include candidate/oracle/task/reference/checker/scorer/eligibility source
hashes, settings, task protocol, runtime versions, device details, public case
IDs in the case rows, reserved/actual work, and elapsed wall time. The worker
sets the FP32 matmul policy to `highest` and disables CUDA matmul/cuDNN TF32;
effective flags are recorded. Candidate code remains trusted with respect to
the Python process. The worker pins CUDA device ordinal 0 (as selected by its
inherited device visibility), the default tensor dtype to `torch.float32`, and
the default tensor device to CPU. The latter defaults keep input materialization
independent of candidate imports and are recorded under `execution_defaults`.
Precision, defaults, and current-device drift are checked immediately after
source imports and invocations and before reference execution, preventing a source's ordinary
global-state changes from silently contaminating the next implementation's
semantics. A candidate change is a policy violation; an oracle/reference change
is an evaluator failure. These hashes are reproducibility evidence, not signatures.

## API example

Run from a Python file with a `__main__` guard, since the worker uses `spawn`:

```python
import json
from pathlib import Path

from benchmark.taskpacks import core, scoring

if __name__ == "__main__":
    pack = core.load_pack("benchmark/taskpacks/development.json")
    task = core.load_task(pack, "add")
    report = scoring.profile_candidate(
        task,
        Path("candidate.py").read_text(),
        Path("admitted_add_oracle.py").read_text(),
        protocol_version=pack["protocol_version"],
        timeout=120,
        settings={"warmup_iterations": 5, "measured_iterations": 20,
                  "max_relative_iqr": 0.25},
        redact_env=("LAB_MODEL_CREDENTIAL",),
    )
    Path("profile.json").write_text(json.dumps(report, indent=2, allow_nan=False))
```

The extra credential entry is an environment variable **name**, never its
value. The parent session must charge attempts and reserve profiling work before
calling this API. The experiment runner's opt-in profiling interface provides
that integration; a standalone direct call alone does not enforce a campaign
budget.

## Required server gates

Use the server's appropriate CUDA environment; do not replace it with a CPU-only
Torch wheel simply to reproduce CPU CI.

```bash
python -m pytest tests/ci/test_triton_eligibility.py::test_real_cuda_triton_runtime_admission -q
python -m pytest tests/ci/test_gpu_scoring.py::test_real_cuda_profile_admission -q
```

The tests skip only when CUDA is absent. Once CUDA is available, missing Triton,
missing CUPTI activity, mismatched kernel names/counts, or failed correctness
must fail admission. Resolve such failures by inspecting real runtime evidence;
do not relax the runtime policy merely to make a score appear.

Admission and timing stability are separate gates. The admission tests above
accept `profiled` or `timing_unstable`, but always require correctness,
eligibility with kernel evidence, and finite samples, and an unstable result
must withhold every speedup. Stability is required by
`test_real_cuda_profile_timing_qualification` and
`test_real_cuda_example_oracle_timing_qualification`, which fail rather than
skip on a host whose timing is unstable. On the first lab run the host CPUs
were saturated by other users, and those two gates failed intermittently. See
[the December 1 evidence](evidence/2026-12-01-gpu-admission.md), which also
records a measured ~2.2× candidate-guard bias on tiny workloads.

Next admit each supplied oracle with the exact case pack and profile settings,
including noncontiguous inputs, dtypes, and in-place state. Then admit a separate
performance case pack with sufficiently large workloads; the three-task
[performance pack](tritongym2-performance-pack.md) and its self-profiling
command are the starting point. Many current CI cases
are deliberately small correctness probes; host barrier and guard overhead can
dominate their latency. A clean tiny-case smoke test is not evidence of useful
GPU optimization, and it must not enter a paper's headline performance table.

The Section 3.4 probe matrix (`scripts/qualify_gpu.py`), the derived
three-task pack (`scripts/derive_task_pack.py`), and the diagnostic-only
synchronization/instrumentation bias measurement
(`scripts/measure_timing_bias.py`) are described in the
[GPU qualification guide](tritongym2-gpu-qualification.md). They are
implemented and CPU-tested; no GPU run of them is recorded yet.

The runtime policy is an observable restriction, not proof of semantic
dependence on Triton. A hostile implementation may tamper with instrumentation,
use native APIs, or combine a dummy launch with previously cached values. True
adversarial isolation and dependency tests remain separate research work. Do
not describe the current checks as a secure evaluator or a complete prevention
of benchmark gaming.

## Matched replay protocol (`matched_replay_v1`)

**Status: implemented and CPU/mock-tested only. NOT GPU-qualified.** Every
report carries `gpu_qualification_status: "not_gpu_qualified"`. Do not use its
numbers for any claim until the real-CUDA self-vs-self test and the
`matched-self` diagnostic below pass in two independent invocations on an idle
host, and the result is recorded under `docs/evidence/`.

The [December 1 bias measurement](evidence/2026-12-01-qualification.md) showed
two problems with the diagnostic ratio. First, the candidate-only runtime
guard adds about 0.1–0.17 ms per timed invocation, so identical source measured
1.7–2.2× slower as the candidate. Second, a fixed host synchronization cost of
about 0.1 ms dominates single-invocation intervals of memory-bound kernels.
`matched_replay_v1`, in `benchmark/taskpacks/matched_timing.py`, addresses
both. It sits beside the diagnostic scorer: `scoring.py`, its reports, and
`diagnostic_v1` behavior are unchanged.

| Identity field | Value |
| --- | --- |
| `timing_protocol` | `matched_replay_v1` |
| `scoring_protocol_version` (report) / `protocol_version` (profile identity) | `tritongym.matched-replay.v1` |
| `metric_name` | `speedup_vs_oracle_matched` |
| `qualification_protocol` | `tritongym.public-profile.v1` (the reused guarded checks) |
| `matched_scorer_sha256` | hash of `matched_timing.py`, in addition to the scorer, eligibility, and checker hashes |

### One attempt

One fresh spawned worker, with a finite deadline, loads the candidate and oracle
once. The same function instances, from the same source bytes, are used in
every phase:

1. **Guarded qualification of all cases before any timing.** For each public
   case, the diagnostic scorer's checks run unchanged and untimed: reference
   health, fresh-input correctness of candidate and oracle, the full CUDA
   profiler eligibility probe with its output check, and `warmup_iterations`
   guarded candidate invocations plus oracle warmups, every output checked. Any
   failure (`candidate_incorrect`, `candidate_error`, `ineligible`,
   `eligibility_error`, `oracle_error`, `reference_error`) ends the attempt with
   `qualification_status: "failed"`. No case is calibrated or timed, and no
   CUDA timing event is created.
2. **Calibration (per case, once, oracle only, before any candidate replay).**
   The oracle is timed `calibration_iterations` times as a one-invocation
   batch. The initial guess is
   `K0 = ceil(target_interval_ms / median single-call interval)`, capped at
   `max_batch_invocations` and by the memory budget (below). The single-call
   interval includes the ~0.1 ms fixed host and synchronize cost, so `K0`
   undershoots badly for memory-bound kernels (on the December 1 H100 numbers,
   a 4M-element add gives `K0 = 8` and a 0.29 ms interval, 37% overhead).
   Up to `calibration_refine_rounds` (default 4) **measured oracle batches**
   then correct it: an oracle `K`-batch is timed with the same `_timed_batch`
   path, and while its interval is below the target and `K` can still grow,
   `K ← min(cap, memory limit, ceil(K · target / interval))`. On the same
   numbers this gives 8 → 28 → 38 → 39, a ~1.0 ms interval with ~11%
   overhead. `K = 1` is always allowed. The case row records the raw
   single-call samples, `k_target`, `k_initial`, `k_memory_limit`, every
   refinement step (`refinement: [{batch_invocations, interval_ms}]`), the
   final `batch_invocations`, `k_reduced_for_memory` (the budget stopped `K`
   below what the target asked for), and after timing
   `achieved_oracle_median_interval_ms` and `target_interval_reached`. A case
   whose achieved interval stays below the target (cap or memory bound) is
   flagged, not failed; its residual fixed cost still pulls the ratio toward
   1. **The same `K` is used for candidate and oracle.** The experiment
   validator replays the recorded refinement through the same rule and
   rejects any report whose `K` does not follow from it.
3. **Replay warmups.** `replay_warmup_batches` untimed `K`-batches per side
   prime the allocator and caches. Outputs are checked.
4. **Matched timed samples.** `measured_iterations` paired samples alternate
   candidate/oracle and oracle/candidate order. Each sample on either side runs
   the same `_timed_batch` code path:
   1. Prepare inputs and synchronize before the interval. **Each of the `K`
      invocations gets its own fresh input copy, for every task**, read-only
      or mutating. Mutating tasks need this so repeated timing never changes
      the workload. Read-only tasks need it too: an earlier draft shared one
      copy across the batch, and a candidate memoizing on input identity
      (`id`/`data_ptr` plus `_version`) then computed once per batch and
      returned the cached tensor `K - 1` times. Every output was correct,
      sentinels passed, and the matched ratio was inflated up to `K`-fold.
   2. Record the start event and wait for it to complete.
   3. Run `K` back-to-back invocations. **No runtime guard, profiler, or
      comparison runs inside the interval on either side.** The only per-call
      instrumentation is a shared invocation counter, identical for both roles.
   4. Synchronize the whole device before recording the end event, as in
      `diagnostic_v1`, so side-stream work is still covered.
   5. Record the end event, synchronize, and compute
      `latency = interval / K`.
   6. After the end event, check **every** invocation's output, all declared
      mutated state of every invocation, and all read-only inputs. Retaining all
      `K` outputs costs memory, which the budget accounts for. Checking only the
      last output would let a candidate return garbage from earlier, cheaper
      invocations.
   7. Then check output storage (`timed_output_aliasing_check`). An output may
      alias its own invocation's inputs (an in-place update), but a batch is
      rejected as `candidate_incorrect` (`output_aliases_other_invocation`)
      when any output shares storage with another invocation's output or
      input. It is also rejected (`output_reuses_earlier_batch_output`) when an
      output is, or shares storage with, a tensor the same role returned
      earlier in the attempt, from a timed batch or an untimed guarded call,
      that is still alive. The worker keeps only weak references, so outputs
      the scorer has freed never count, and a caching allocator cannot hand out
      storage that is still alive. This catches a candidate that returns a
      tensor it cached, however it keys the cache.
5. **Guarded sentinels.** Before every sample whose index is a multiple of
   `sentinel_interval` (positions fixed before timing, recorded as
   `sentinel_positions`), the candidate makes one **untimed, guarded**
   invocation with the same runtime policy and correctness checks as the
   diagnostic path. A sentinel failure invalidates the attempt
   (`ineligible`, `candidate_incorrect`, or `candidate_error`, with
   `sentinel_status: "failed"` and `failed_phase: "sentinel"`). After the
   samples, a final guarded candidate and oracle correctness invocation follows,
   as in the diagnostic protocol.

Memory budget: one batch may hold `replay_memory_factor × max_input_elements`
elements (`max_batch_elements` in the report). It counts `K` input copies (one
per invocation, for every task) plus `K` retained outputs, using the reference
output size. When `K` copies do not fit, `K` is reduced and
`k_reduced_for_memory` is recorded.

### What sentinels do and do not prevent

Timed replays are unguarded, so the runtime policy is enforced only on the
probe, warmups, sentinels, and final calls. Sentinels catch a candidate that
*routinely* (on every call, regardless of context) switches to Torch fallback,
returns a cached answer without launching, or returns a wrong output, because
sentinel invocations are interleaved among the timed samples and run the same
code. Sentinels do **not** catch behavior that depends on what differs between
a sentinel and a timed invocation. Per-invocation output checks catch wrong
results from any timed invocation, but a cached result is correct, so they do
not catch caching.

Caching in timed replays is addressed separately: fresh input copies per
invocation defeat memoization keyed on input identity, and the aliasing check
rejects any timed output that is a still-live tensor returned earlier.

**Limitations.**

- A candidate that detects the guard (for example by inspecting
  `TorchDispatchMode` or the patched Triton `JITFunction.run`) can behave
  differently in unguarded replays, for example by using PyTorch computation
  only when unguarded. Neither sentinels nor output checks detect a correct
  but policy-violating replay.
- A candidate that recognizes repeated input *values* (every invocation
  receives identical values), or allocator addresses reused across batches,
  and writes a copy of a cached answer into fresh storage is not detected. It
  still pays for reading or keying the inputs and writing the output, so it
  mainly threatens compute-bound tasks. Per-invocation input perturbation with
  per-copy reference outputs would close this, at the cost of one reference
  call per copy. It is not implemented.

The protocol is not a sandbox. As with the diagnostic protocol, hostile
candidates require separate isolation.

### Summaries, qualification, and metric

Each timing row keeps `interval_samples_ms` (raw batch intervals),
`samples_ms` (per-invocation latency), `batch_invocations`, the median,
interpolated quartiles, relative IQR, and `stable`. These use the diagnostic
summary rule unchanged and the same `max_relative_iqr` limit; relative IQR is
scale-invariant, so it does not depend on `K`. A case is `profiled` only when
both sides are stable:

```text
speedup_vs_oracle_matched = oracle_median_latency / candidate_median_latency
```

The task value is the geometric mean over cases. It is reported only when
**every** public case is correct, eligible, sentinel-clean, measured, and
stable. Matched reports and case rows never contain `speedup_vs_oracle`. The
experiment validator rejects a matched report that carries it, and the metric
must never be labeled `Perf@1`.

| Setting | Default | Accepted range |
| --- | ---: | --- |
| `warmup_iterations` (guarded qualification) | 5 | Integer 1–100 |
| `measured_iterations` (paired samples) | 20 | Integer 5–200 |
| `max_relative_iqr` | 0.25 | Finite number 0–1 |
| `target_interval_ms` | 1.0 | Finite number 0.01–100 |
| `max_batch_invocations` | 256 | Integer 1–1024 |
| `calibration_iterations` | 5 | Integer 3–50 |
| `replay_warmup_batches` | 2 | Integer 1–20 |
| `sentinel_interval` | 5 | Integer 1–200 |
| `replay_memory_factor` | 8 | Integer 1–64 |
| `calibration_refine_rounds` (measured oracle batches that correct `K`) | 4 | Integer 0–10 |

### Work accounting

`matched_timing.work_reservation(N, settings)` returns `(reservation, None)`.
With `W` warmups, `M` samples, `C` calibration calls, `R` calibration refine
rounds, `B` replay-warmup batches, cap `Kmax`, and
`S = ceil(M / sentinel_interval)` sentinels:

| Work item | Reserved maximum |
| --- | ---: |
| Reference invocations (qualification and timing phases) | `4N` |
| Correctness calls per candidate or oracle | `2N` each |
| Candidate eligibility probe | `N` |
| Guarded warmups per candidate or oracle | `NW` each |
| Oracle calibration calls (single calls plus refinement batches) | `N(C + R·Kmax)` |
| Replay warmup calls per side | `NB·Kmax` each |
| Replay (timed) calls per side | `NM·Kmax` each |
| Guarded sentinel calls | `NS` |
| Candidate output/state checks | `N(3 + W + S) + N(B + M)·Kmax` |
| Oracle output/state checks | `N(2 + W + C + R·Kmax) + N(B + M)·Kmax` |

Every started invocation is charged, including failures. A completed case
charges exactly `expected_case_work(settings, K, refinement_calls)`, where
`refinement_calls` is the sum of `K` over the recorded refinement batches. The
experiment validator recomputes it from the recorded calibration.
`sampled_gpu_ms` sums timed sample intervals; `calibration_gpu_ms` sums
single-call and refinement intervals. Neither is
device-active time. A timeout or worker death leaves actual counts `null`.

### Selecting it in an experiment

A profile manifest or configuration opts in with `"timing_protocol":
"matched_replay_v1"`. The default, `"diagnostic_v1"`, or an absent key keeps
the diagnostic profile identity exactly as before. `settings` are then
validated against the matched settings above:

```json
{
  "schema_version": 1,
  "timing_protocol": "matched_replay_v1",
  "max_profile_calls": 3,
  "timeout": 600,
  "settings": {"target_interval_ms": 1.0, "measured_iterations": 20},
  "oracles": {"add": "oracles/add.py"}
}
```

The protocol, its version, its settings, and the `matched_scorer` source hash
are part of the profile identity and comparison signature. The reporter
refuses to aggregate runs whose timing protocols differ. Summaries of matched
runs add `timing_protocol`, `metric_name`, and `timing_status:
"public_matched_replay_not_gpu_qualified"`. Diagnostic summaries are
unchanged. The larger reservation (up to `Kmax` replay calls per sample)
needs a longer `timeout` than the diagnostic default.

### Qualification still required

```bash
python -m pytest tests/ci/test_matched_timing.py -q   # CPU/mock + real-CUDA gates
python scripts/measure_timing_bias.py matched-self --output EVIDENCE/matched-self-1.json \
  --pack benchmark/taskpacks/performance.json --oracle-dir examples/experiments/oracles
```

`test_real_cuda_matched_self_vs_self_interval_includes_one` is the key validity
test. With the example `add` oracle as both candidate and oracle on the
performance pack, every case's paired-bootstrap 95% interval of the
candidate/oracle latency ratio must intersect `[0.95, 1.05]`.
`test_real_cuda_ineligible_candidates_never_receive_matched_timing` requires
that pure-PyTorch and dummy-launch candidates fail qualification with no
calibration or timed call. Both skip only without CUDA. The `matched-self`
command is described in the
[qualification guide](tritongym2-gpu-qualification.md#matched-replay-self-vs-self-check).

## Primary API references

- [PyTorch CUDA events](https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html)
- [PyTorch CUDA asynchronous execution and streams](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- [PyTorch profiler](https://docs.pytorch.org/docs/stable/profiler.html)
- [Triton benchmarking API](https://triton-lang.org/main/python-api/generated/triton.testing.do_bench.html)

This scorer deliberately states its own synchronized invocation protocol. Its
numbers must not be silently mixed with `do_bench`, CUDA graph latency, legacy
TritonGym scores, or a different device/precision/guard configuration.
