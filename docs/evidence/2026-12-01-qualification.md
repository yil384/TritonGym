# GPU qualification and timing-bias evidence: December 1, 2026

Follow-up to [the first admission run](2026-12-01-gpu-admission.md). Code: main
`8086d31` (PRs #12–#15). Device: one NVIDIA H100 80GB HBM3, driver 580.159.03,
Torch 2.10.0+cu128, Triton 3.6.0, selected with `CUDA_VISIBLE_DEVICES`. Every
GPU was confirmed idle before each job started (server rule). The host CPU
stayed saturated by other users throughout, with load average 180–240 on 256
threads ([load record](2026-12-01-qualification/bias-host-gpu-load.txt)).
Compact reports are committed under
[`2026-12-01-qualification/`](2026-12-01-qualification). Full raw reports are on
the lab server under `/nvme2n1/yichen/tritongym-evidence/reports/handoff/`
(`qualification-8086d31-run{1,2}/`, `bias-8086d31/`).

## Section 3.4 probe matrix: passed in two independent processes

`python scripts/qualify_gpu.py --output-dir … [--run-unit-tests]`, run twice
on GPU 0 (UUID `833bd1d4…`), took 210 s and 193 s. During run 2, another
user's process held 35 GB on that GPU at 5% utilization. That is allowed for
correctness probes, but it is a reason not to use that run's timings.

| Probe | Run 1 | Run 2 |
| --- | --- | --- |
| correct Triton add (correct, eligible, finite paired samples) | passed | passed |
| pure PyTorch add (eligibility fails) | passed | passed |
| dummy Triton launch then PyTorch (ineligible) | passed | passed |
| wrong shape / NaN output / missing `adam_update` mutation (incorrect before any speedup) | passed | passed |
| invalid oracle (`oracle_error`, no speedup) | passed | passed |
| stateful in-place `adam_update` | passed | passed |
| correct only on first call (retained for the hash; an unchanged-source recheck cannot erase it) | passed | passed |
| worker crash and timeout, each followed by a valid evaluation | passed | passed |

Nonfinite, zero, and excessively dispersed timings, plus missing-profiler
paths, are covered by the cited unit tests, which passed in run 1
(`unit_test_coverage_status: passed`). They were not exercised on the GPU.

## Correctness on the performance pack

`gpu_validate` on `benchmark/taskpacks/performance.json` (27 cases):

- reference-only: all three tasks passed;
- with `examples/experiments/oracles`: `add`, `log_softmax`, and `matmul` are
  `gpu_correct` on every case.

The development pack's GPU reference smoke (20 tasks) and its three example
oracles are from the earlier run at `40eb15f`; the pack hash is unchanged. The
admission inventory now records `gpu_reference_checked` and
`gpu_oracle_checked` with committed reports under `benchmark/taskpacks/evidence/`.
**`timing_qualified` stays false for every task.**

## Timing-bias measurement: the diagnostic protocol is not fit for speed claims

Command: `python scripts/measure_timing_bias.py run-twice --pack <pack>
--oracle-dir examples/experiments/oracles`. Settings: 5 warmups and 50 measured
rounds, Williams-balanced order, bootstrap intervals over within-process
rounds. Each pack was run twice as independent processes on GPU 7.

Ratio medians pooled across cases and both invocations:

| Ratio (candidate/oracle-style: >1 = measured slower) | dev `add` | dev `log_softmax` | dev `matmul` | perf `add` | perf `log_softmax` | perf `matmul` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| production self-vs-self (identical source) | 2.16 | 2.15 | 2.18 | 1.91 | 1.70 | 1.07 |
| guard effect, both with the pre-end barrier | 1.81 | 1.74 | 1.79 | 1.72 | 1.67 | 1.08 |
| barrier effect, unguarded | 1.09 | 1.09 | 1.09 | 1.11 | 1.09 | 1.02 |
| replica check, oracle path (should be ≈1) | 1.01 | 1.01 | 1.01 | 1.01 | 1.01 | 1.00 |

[Per-case latencies](2026-12-01-qualification/bias-performance-latency-table.txt) on the performance pack, invocation 1:

| Example case | `do_bench` | oracle path | guarded candidate path |
| --- | ---: | ---: | ---: |
| `add/flat_4m_fp32` | 0.023 ms | 0.131 ms | 0.226 ms |
| `log_softmax/vocab_slice_512x16384_bf16` | 0.031 ms | 0.151 ms | 0.261 ms |
| `matmul/decode_m16_k4096_n2032_fp16` | 0.061 ms | 0.238 ms | 0.425 ms |
| `matmul/k_tail_3000x1100x4000_bf16` | 2.467 ms | 2.673 ms | 2.833 ms |

Findings:

1. **The candidate runtime guard is the source of the asymmetry.** It adds
   roughly 0.09–0.17 ms per invocation. The unguarded replica of the candidate
   path matches the oracle path (replica ratios ≈1.0), and the pre-end device
   barrier costs only 2–11%.
2. **A fixed host cost of about 0.1 ms dominates synchronized invocation
   latency, even unguarded.** The memory-bound performance cases take 15–210 µs
   under `do_bench` but 0.12–0.37 ms under the synchronized protocol. On an
   H100, most elementwise and log-softmax cases in the pack, which is limited
   to 8.4M input elements, are host-dominated. Only the 1.3–3 ms matmuls come
   within 1.05–1.10 of parity.
3. **Two-process stability:** the tool's verdict is `inconsistent` for both
   packs. 10/96 (dev) and 42/216 (perf) ratios moved by more than 5% between
   processes, and 4 interval-separated ranking pairs flipped on the performance
   pack. Large outliers, such as a 0.14× ratio, appear only in single cases
   with high IQR and are consistent with the saturated host. The large
   systematic effects in the tables above reproduce in both processes.

### Consequence for the protocol (decision needed before any timing claim)

Do not report `speedup_vs_oracle` from the current diagnostic profiler. A
matched publication protocol should, at minimum:

- keep the guarded pass for eligibility and repeated-call correctness, then
  time **unguarded replays of the same frozen candidate bytes** with the same
  instrumentation path as the oracle;
- **amortize host overhead**, for example by timing many back-to-back
  invocations per interval or a CUDA graph where the contract allows it. The
  barrier must still cover side-stream work, and the protocol must be named
  explicitly and never mixed with the current numbers;
- either reconsider the 8.4M-element input limit for memory-bound performance
  cases, or report those tasks as host-bound under the chosen protocol;
- re-run this measurement on a host whose CPUs are not saturated, or with
  pinned isolated cores, before `timing_qualified` can become true.

Implementing that protocol changes scorer timing semantics. It needs its own
version, tests, and re-qualification, and must not be retrofitted into
existing reports.
