# matched_replay_v1 first GPU check: December 1, 2026

Branch `benchmark/v2-matched-timing` at `d886be3` (main `90254c8` merged in).
Device: one H100 80GB HBM3 (UUID `5014660a…`), confirmed idle before use.
The host CPU was **heavily saturated by other users**, with load average 365–490
on 256 threads. Torch 2.10.0+cu128, Triton 3.6.0.

## Real-CUDA tests

`pytest tests/ci/test_matched_timing.py -k real_cuda` passed 3/3
([junit](2026-12-01-matched-timing/real-cuda-run1.xml)):

- self-vs-self with the example `add` oracle on the performance pack: the
  interval includes 1.0 within ±0.05;
- the pure-PyTorch and dummy-launch-then-PyTorch candidates never receive
  matched timing.

## Self-vs-self on the full performance pack, two independent processes

`python scripts/measure_timing_bias.py matched-self --pack
benchmark/taskpacks/performance.json --oracle-dir examples/experiments/oracles`
was run twice, with the default settings recorded in the reports: target
interval 1 ms, refinement rounds 4, replay memory factor 8, sentinel every
5 samples, 20 measured samples, max relative IQR 0.25. Reports:
[run 1](2026-12-01-matched-timing/perf-matched-self-run1.json.gz),
[run 2](2026-12-01-matched-timing/perf-matched-self-run2.json.gz), and the
[per-case table](2026-12-01-matched-timing/perf-matched-self-table.txt).

| Task | Candidate/oracle on identical source, all cases × 2 runs | Cases within ±5%, run 1 / run 2 |
| --- | --- | --- |
| `add` (8 cases) | median **0.998**, range 0.968–1.177 | 8/8, 8/8 |
| `log_softmax` (10 cases) | median **1.000**, range 0.985–1.024 | 10/10, 10/10 |
| `matmul` (9 cases) | median **1.000**, range 0.994–1.002 | 9/9, 9/9 |

On the same pack, [the diagnostic protocol](2026-12-01-qualification.md) gave
self-vs-self ratios of 1.91 (`add`), 1.70 (`log_softmax`), and 1.07 (`matmul`).
**Matched replay removes the measured candidate-instrumentation bias on these
cases.**

The remaining issues stop this from being timing qualification:

- **Stability under this host load:** in each run, one task had at least one
  case above the IQR limit, so the tool reported that task `incomplete`. That
  was `log_softmax` in run 1 and `add` in run 2. Both verdicts were
  `incomplete`, not `passed`, which is the intended conservative behavior.
- **Residual symmetric host overhead:** memory-bound cases reached only
  K = 4–5, because each invocation gets fresh inputs within the
  replay-memory budget. The 4M-element `add` measured 0.035 ms per call versus
  0.023 ms under `do_bench`. The overhead now affects both sides equally, so it
  compresses true speedups toward 1 rather than biasing them. Raising the
  memory factor or using larger cases would increase K.
- Before `timing_qualified` can be set, repeat this on a host whose CPUs are
  not saturated. The decisions still open for Yichen are listed in
  `docs/tritongym2-gpu-scoring.md`: the memory factor, fresh-per-call inputs
  for read-only tasks, and the timeout.

## KernelBench level-1 reduced pack: CUDA reference health

`python -m benchmark.taskpacks.cli validate --pack
benchmark/transfer/kernelbench/level1_reduced.json --device cuda` reports
all 21 tasks and 105 cases healthy, and a zero return never passes
([report](2026-12-01-kernelbench-l1-reduced-cuda.json); pack `93bc52c1…`).
This is reference health only: no oracle, candidate, or timing.
