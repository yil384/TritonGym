# GPU admission evidence: December 1, 2026

First lab-server execution of the handoff Section 3.2–3.4 gates. Raw reports
are kept outside Git on the lab server under
`/nvme2n1/yichen/tritongym-evidence/reports/handoff/` (paths below are
relative to that root). These are admission and diagnostic results, not
performance results.

## Environment

| Item | Value |
| --- | --- |
| Code | `40eb15f` (main with PR #11); test changes on `fix/v2-cuda-admission-timing` |
| Python / Torch / CUDA / Triton | 3.13.9 / 2.10.0+cu128 / 12.8 / 3.6.0 (existing conda base env; not replaced) |
| Device | 1 of 8 × NVIDIA H100 80GB HBM3, driver 580.159.03, selected with `CUDA_VISIBLE_DEVICES=0` |
| GPU policy | Started only after GPU 0 stayed below 30% utilization and 40% memory for three consecutive 60 s samples (`env/gpu-availability.log`); the other seven GPUs were 35–100% busy with other users' jobs |
| Host CPU | **Saturated by other users**: load average 180–223 on 256 hardware threads, no core above 95% idle during the runs |
| Model credentials | None configured for the harness (`env/environment.json` records presence of variable names only) |

## Results

| Gate | Result | Evidence |
| --- | --- | --- |
| CPU suite (GPUs hidden) | 557 passed, 5 CUDA-only skipped | console |
| Development pack check and CPU validation | 20 tasks / 80 cases / 12 families; pack `4f57e932…` | `development-cpu.json` |
| Scripted offline smoke + resume | 9/9 completed and public-correct; 18 fixture calls; 18 batches; 72 cases reserved and returned; 9 wrong + 9 correct candidate checks; resume left every evidence file byte-identical | `experiment-smoke/` |
| GPU reference smoke | **passed**, all 20 tasks GPU-correct (reference as its own stand-in; not oracle evidence) | `gpu-reference-smoke.json` |
| Runtime eligibility admission | **passed** | `eligibility-gpu.xml` |
| Example oracles on full development pack | `add`, `log_softmax`, `matmul`: `gpu_correct`; 17 tasks `missing_oracle`; overall `failed` (missing rows retained, not converted to passes) | `gpu-oracles.json` |
| Scorer admission (original test) | **flaky: failed 4/6** with `timing_unstable` | `diagnose/scorer-adm-*.log` |
| Example-oracle admission (original test) | **flaky**: `add` failed 2/5, `matmul` intermittently, all with `timing_unstable`; correctness and eligibility always passed | `diagnose/add-run*.log`, `diagnose/matmul-adm-*.log` |

### Diagnosis of the flaky admission tests

Every failure was `timing_unstable`, with candidate correctness `True` and every
case eligible with CUDA kernel events. Raw samples (`diagnose/add-self-profile-x8-m5.json`,
`…-m20.json`: eight self-profiles each of the example `add` oracle, 5 and 20 measured
iterations) show bimodal synchronized-invocation intervals of roughly 0.1–0.25 ms and
~4.8 ms for 16×16 to 257-element additions. The kernels themselves take microseconds;
the interval is dominated by host launch and synchronization gaps, and a descheduled
host thread on the saturated CPU adds about one scheduler quantum. More samples did
not help (7/8 unstable at 20 iterations as load rose), consistent with host contention
rather than small-sample IQR noise.

Resolution (branch `fix/v2-cuda-admission-timing`): the two real-CUDA admission tests
now require correctness, eligibility with kernel evidence, and finite positive samples on
every run, and require that an unstable result withholds every case and aggregate
speedup. Stability itself moved to separate real-CUDA tests,
`test_real_cuda_profile_timing_qualification` and
`test_real_cuda_example_oracle_timing_qualification`, which still require `profiled`
and therefore **fail, not skip**, on this host (observed 2/5 failures). No threshold,
eligibility rule, or correctness rule was loosened.

After the change: example-oracle admission 12/12 and scorer admission 5/5 passed on
GPU 0 under load average ~220.

### Candidate-instrumentation bias (first measurement)

Self-profiling passes identical source as candidate and oracle, so any ratio other
than 1.0 is measurement asymmetry. Over 16 per-case rows in which both sides had
relative IQR < 0.25:

| Quantity | Value |
| --- | --- |
| candidate median / oracle median, identical `add` source | **median 2.17** (range 1.97–2.37) |
| Typical medians | candidate ≈ 0.19–0.25 ms, oracle ≈ 0.08–0.11 ms |

The guarded candidate path adds a roughly constant ~0.12 ms per invocation (dispatch
guard and Triton launch hook) that the trusted-oracle path does not pay. On tiny
workloads the diagnostic `speedup_vs_oracle` would rate a byte-identical kernel at
≈0.46×. These samples are within-process, from one device, under host contention;
they are not independent task-level observations, and the bias on realistic workloads
is still unmeasured.

**Consequence:** the current diagnostic ratio must not support any speed claim.
Before publication timing, measure this bias on the realistic performance pack and
freeze a matched protocol, for example by timing an unguarded replay of the same
candidate bytes after a guarded qualification pass, or by applying the same
instrumentation to both sides. Use a host with controlled CPU load or pinned
cores.

## Not yet run

- Handoff 3.4 full probe matrix and two-process reproducibility (tooling in progress).
- Live gateway connection and the 27-run pilot: **blocked**. `DEEPSEEK_API_KEY`,
  `ANTHROPIC_API_KEY`, and `ANTHROPIC_BASE_URL` are not configured. The lab's local
  Claude gateway serves interactive Claude Code from subscription seats; it is not
  configured as a harness endpoint and was not used.
