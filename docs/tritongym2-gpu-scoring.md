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

## Primary API references

- [PyTorch CUDA events](https://docs.pytorch.org/docs/stable/generated/torch.cuda.Event.html)
- [PyTorch CUDA asynchronous execution and streams](https://docs.pytorch.org/docs/stable/notes/cuda.html)
- [PyTorch profiler](https://docs.pytorch.org/docs/stable/profiler.html)
- [Triton benchmarking API](https://triton-lang.org/main/python-api/generated/triton.testing.do_bench.html)

This scorer deliberately states its own synchronized invocation protocol. Its
numbers must not be silently mixed with `do_bench`, CUDA graph latency, legacy
TritonGym scores, or a different device/precision/guard configuration.
