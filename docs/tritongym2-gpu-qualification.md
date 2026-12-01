# GPU qualification and timing-bias diagnostics

This page covers the researcher-run tooling for handoff Sections 3.3 and 3.4.
It adds no new scoring semantics: every probe goes through the existing
checker (`core.check_candidate`), shared scorer (`scoring.profile_candidate`),
runtime eligibility policy, and, for one probe, a real `ExperimentSession`.

**Status (this commit): implemented and CPU-tested only.** No probe and no
timing-bias measurement has been run on a GPU. CPU tests feed synthetic scorer
reports to the expectation logic and use fake CUDA events; they are not GPU
evidence. The real-CUDA tests listed below skip only without CUDA and must
pass on the lab GPU before any qualification claim.

Select the device with `CUDA_VISIBLE_DEVICES` only; the tools use visible
ordinal 0 and contain no multi-GPU logic. Check `nvidia-smi` first and stay
within the shared-server limits. Write outputs to a new directory; existing
evidence is never overwritten.

## Derived three-task pack

`benchmark/taskpacks/derived/starting-oracles.json` holds exact copies of the
`add`, `log_softmax`, and `matmul` definitions from `development.json`. Its
`derived_from` block records the parent path, parent SHA-256, ordered
selection, per-task definition hashes, and purpose. It keeps the parent's
protocol version, so task fingerprints and checker semantics are identical.
The parent is never modified; unknown or duplicate task ids are errors.

```bash
python scripts/derive_task_pack.py --check            # drift from parent/selection
python scripts/derive_task_pack.py --tasks add adam_update \
  --purpose "..." --output /path/to/new-derived.json  # another selection

python -m benchmark.taskpacks.gpu_validate \
  --pack benchmark/taskpacks/derived/starting-oracles.json \
  --oracle-dir examples/experiments/oracles --timeout 120 \
  --output EVIDENCE/gpu-oracles-starting.json
```

A change to `development.json` makes `--check` fail; regenerate and record a
new derived pack rather than editing tasks by hand.

## Profiler qualification probes

```bash
CUDA_VISIBLE_DEVICES=<idx> python scripts/qualify_gpu.py \
  --output-dir EVIDENCE/qualification-1 --run-unit-tests
```

Defaults: `--pack benchmark/taskpacks/development.json` (must contain `add`
and the stateful `adam_update`), `--profile-config
examples/experiments/public-profile.json` (settings 5/20/0.25, timeout, input
limit, and the `add` oracle), `--probe-timeout 30` for the deliberate timeout.
`--probes` selects a subset. Exit status: 0 passed, 1 failed, 2 configuration
error, 3 blocked, 4 `partial_passed`. A subset run records `selected_probes`
and `complete: false`; when every selected probe passes its status is
`partial_passed`, never `passed`.

The probe sources are in [`examples/qualification/`](../examples/qualification).
`qualification.json` lists every probe with `state` (`passed`, `failed`,
`blocked`), the expected-versus-observed checks, source hashes, and paths to
raw step reports under `raw/<probe_id>/` (all samples and evidence rows). It
also records the git commit, device name, driver, Python/Torch/Triton/CUDA
versions, `CUDA_VISIBLE_DEVICES`, pack and profile-manifest hashes, settings,
scorer/eligibility/checker hashes, and wall times.

| Probe | Pass condition |
| --- | --- |
| `correct_triton_add` | Public check passes; profile is `profiled` or `timing_unstable` with candidate correctness, CUPTI-matched eligibility on every case and guarded call, and finite paired samples. Stability is recorded separately. |
| `pytorch_add` | Profile `ineligible`; no speedup. Public correctness is recorded (it may pass). |
| `dummy_launch_then_torch` | Profile `ineligible` with `forbidden_torch_operation`. |
| `wrong_shape`, `nan_output` | `candidate_incorrect` in the first correctness phase with the `shape` / `nonfinite_output` reason; zero measured calls; no speedup. |
| `missing_mutation` | `adam_update` without the `exp_avg` write fails on `output.state.*` before timing. |
| `invalid_oracle` | `oracle_error`; candidate correctness `null`; no speedup. |
| `stateful_inplace` | In-place Triton `adam_update` profiled self-vs-self; every reserved invocation runs and is checked on fresh inputs. |
| `first_call_only` | Single-call check passes; profile fails after the first call; in a real `ExperimentSession`, a same-hash recheck passes but a second profile is refused and the selected source is not publicly correct. |
| `crash_timeout_recovery` | `os._exit` gives `worker_error` with unknown work; sleep gives a bounded `timeout`; the checker and a following valid profile still succeed. |

The stateful probe sources are probe-only implementations used as their own
oracle; they are not admitted oracles. Without CUDA every probe is
`blocked_no_cuda`, nothing executes, and no CPU timing is substituted.

Nonfinite, zero, and excessively dispersed timings, unsupported profiler/JIT
hooks, and missing kernel evidence cannot be produced honestly by a real
kernel. They appear under `unit_test_coverage` with test ids and
`state: covered_by_unit_tests`, `gpu_evidence: false`. `--run-unit-tests`
reruns those CPU tests with CUDA hidden and records the outcome. A failing or
timed-out (900 s) run sets the row to `unit_tests_failed`,
`unit_test_coverage_status: failed`, and the overall status to `failed`, even
when probes passed or were blocked. These rows are never GPU-passed.

Run the command twice in separate invocations on the same idle device to
check reproducibility of the probe outcomes.

## Timing-bias diagnostic

```bash
CUDA_VISIBLE_DEVICES=<idx> python scripts/measure_timing_bias.py run-twice \
  --output-dir EVIDENCE/timing-bias-1 \
  --pack benchmark/taskpacks/derived/starting-oracles.json \
  --oracle-dir examples/experiments/oracles

# Single invocation, or a later comparison of two saved invocations:
python scripts/measure_timing_bias.py measure --output EVIDENCE/bias-a.json ...
python scripts/measure_timing_bias.py compare EVIDENCE/bias-a.json EVIDENCE/bias-b.json \
  --output EVIDENCE/bias-compare.json --max-ratio-change 0.05
```

`--pack` (alias `--case-pack`) accepts any pack, including a future realistic
performance pack; `--profile-config` uses a manifest's oracle map instead of
`--oracle-dir`. `--settings-json` overrides the defaults
(`warmup_iterations` 5, `measured_iterations` 50, `bootstrap_resamples` 2000,
`do_bench` on). A task without an oracle stays as an explicit
`missing_oracle` row.

For each task and case, using only reviewed oracle code:

1. **Production self-vs-self.** `profile_candidate(task, oracle, oracle)`
   times identical code on the guarded candidate path and unguarded oracle
   path. `production_self_vs_self_candidate_over_oracle` estimates
   candidate-instrumentation bias; 1.0 would mean none.
2. **Factorial replica, one fresh worker per task.** Plain CUDA events with
   and without the pre-end device synchronize, crossed with and without
   `eligibility.guarded_call`, plus the production `scoring._checked_call`
   paths reused read-only. Each round's variant order follows a Williams
   Latin square (every variant in every position, and after every other
   variant, equally often over a full cycle), so position and first-order
   carry-over effects are balanced; `round_orders` records the actual order.
   Every output is checked outside the interval. Ratios:
   `barrier_effect_*`, `guard_effect_*`,
   `production_candidate_over_oracle_path`, and `replica_check_*` (should be
   near 1.0; otherwise the replica does not match production ordering).
   Guarded variants are skipped, with a reason, when the oracle is not
   eligible under the candidate policy.
3. **`triton.testing.do_bench`.** An external reference with a different
   protocol (inputs reused, no per-call checks), skipped for tasks with
   declared mutations.

Each ratio is a ratio of medians with a 95% percentile bootstrap interval over
paired rounds. Those rounds are **within-process samples, not independent
task-level observations**. `run-twice` runs two separate process invocations
and compares them. Verdicts:

- `incomplete` (exit 4): either report is not fully measured: report, task,
  or case status other than `measured` (for example `missing_oracle` or
  `measurement_error`), an analysis error, or a missing expected ratio
  (including the production self-vs-self ratio). Listed under `incomplete`.
- `inconsistent` (exit 1): a ratio moves by more than `--max-ratio-change`, or
  two items whose intervals separate in both reports swap order (ratios:
  bootstrap ci95; variants: q1-q3). Overlapping items are reported as ties
  and Kendall tau is informational. Replica-check ratios and the
  replica-vs-production variant pairs are equal by design and excluded.
- `consistent` (exit 0): otherwise.

Reports from different commits, packs, oracles, settings, or devices are
refused as incomparable. Device identity covers the model, compute
capability, driver, runtime versions, `CUDA_VISIBLE_DEVICES`, and the
physical device UUID and PCI bus id from `torch.cuda.get_device_properties`;
a report without a UUID is never treated as the same device. `run-twice`
resolves relative paths against the caller's working directory.

Every report has `report_kind: diagnostic_bias_measurement` and
`scored_result: false`. The tool is not imported by `benchmark/experiments`
(CI checks this), so policies and the session cannot reach it. It does not
change the scorer; a matched publication protocol still has to be chosen and
frozen from these measurements on representative shapes.

## Matched replay self-vs-self check

This command verifies the fix for the bias measured above. It uses the
separately versioned `matched_replay_v1` protocol
([scoring guide](tritongym2-gpu-scoring.md#matched-replay-protocol-matched_replay_v1)),
which is **not yet GPU-qualified**:

```bash
CUDA_VISIBLE_DEVICES=<idx> python scripts/measure_timing_bias.py matched-self \
  --output EVIDENCE/matched-self-1.json \
  --pack benchmark/taskpacks/performance.json \
  --oracle-dir examples/experiments/oracles \
  [--settings-json '{"target_interval_ms": 1.0, "measured_iterations": 30}'] [--tolerance 0.05]
```

For each task, it runs `matched_timing.profile_candidate_matched(task, oracle,
oracle)`. For each case, it reports the candidate/oracle per-invocation median
ratio with a paired-bootstrap 95% interval (`timing_bias.bootstrap_ratio`), the
calibrated `K`, and whether the interval intersects `[1 - tol, 1 + tol]`.
Verdicts and exit codes:

- `passed` (0): every task's profile is `profiled` (qualified, every case
  stable) and every case's interval is within tolerance.
- `failed` (1): a measured case's interval excludes the band.
- `blocked_no_cuda` (3): nothing ran.
- `incomplete` (4): a missing oracle, any profile status other than
  `profiled` (including `timing_unstable`), an unstable case, or missing
  samples. Unstable cases are still analyzed, and their `stable` flag and
  interval are recorded, but they never yield `passed`.

The report kind is `diagnostic_matched_self_vs_self`, with `scored_result:
false`. Run the command twice, in separate invocations, on the same idle device
with unsaturated host CPUs. Record both reports before setting
`timing_qualified`. Existing evidence is never overwritten.

## Real-CUDA tests

```bash
python -m pytest tests/ci/test_gpu_qualification.py::test_real_cuda_qualification_probes -q
python -m pytest tests/ci/test_timing_bias.py::test_real_cuda_timing_bias_measurement -q
python -m pytest tests/ci/test_matched_timing.py -k real_cuda -q   # matched_replay_v1 validity gates
```

Both skip only when CUDA is unavailable. With CUDA, missing Triton/CUPTI or any
unexpected probe outcome fails. The timing test asserts only that the
diagnostic runs end to end; it sets no bias threshold.

## Known limitations

- The Triton CPU interpreter truncates float32→bfloat16 stores, so it reports
  a `bfloat16` mismatch for `add` probes and the example oracle. Real CUDA
  stores round to nearest. Only the GPU run decides correctness.
- Timing a no-barrier variant can undercount work that a source puts on
  another stream. Use it only to measure the barrier's cost, not as a
  replacement protocol.
- The parent process initializes a CUDA context to record device facts and
  run the session probe, in addition to the scorer's worker processes.
