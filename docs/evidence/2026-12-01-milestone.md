# Milestone handoff for Yichen: December 1, 2026

The first server session, following the ordered gates in
[`CLAUDE_CODE_HANDOFF.md`](../CLAUDE_CODE_HANDOFF.md). Nothing here was sent to
anyone; Yichen decides what to share with Yogya. Yogya's PR #6/#9 history is
preserved: the reliability study pins PR #6 commit `3ead5b8` unchanged as one
of the compared revisions.

## 1. What changed (all merged at the exact CI-tested head)

| PR | Merge | Content |
| --- | --- | --- |
| [#12](https://github.com/yil384/TritonGym/pull/12) | `2786d7c` | Split CUDA admission from timing stability; first H100 admission evidence |
| [#13](https://github.com/yil384/TritonGym/pull/13) | `db6f8c4` | §3.4 probe-matrix runner, timing-bias diagnostic, derived starting pack |
| [#14](https://github.com/yil384/TritonGym/pull/14) | `93b4312` | Versioned 27-case performance pack; per-task admission inventory |
| [#15](https://github.com/yil384/TritonGym/pull/15) | `8086d31` | Leader-SS shared-session adapter (historical `leader_agent.py` unchanged and hash-pinned) |
| [#16](https://github.com/yil384/TritonGym/pull/16) | `871199a` | H100 qualification, admission promotions, timing-bias evidence |
| [#17](https://github.com/yil384/TritonGym/pull/17) | `7cb70f8` | Pinned KernelBench L1 transfer adapter (21 problems) with overlap review |
| [#18](https://github.com/yil384/TritonGym/pull/18) | `90254c8` | Proposed family split manifest (**not frozen**) |
| [#19](https://github.com/yil384/TritonGym/pull/19) | `87ba0c1` | `matched_replay_v1` opt-in timing protocol plus first GPU validity check |
| [#20](https://github.com/yil384/TritonGym/pull/20) | `fc6cd27` | Old-versus-repaired evaluator reliability study plus CPU evidence |
| [#21](https://github.com/yil384/TritonGym/pull/21) | `0a0bc09` | Versioned policy configs and bounded policy optimizer (offline only) |

Each implementation track got two or three independent adversarial reviews
before merge. The most important finding was a memoization blocker in
`matched_replay_v1`, fixed before merge. CPU suite on main: 1,004+ passed,
17 CUDA-only skips.

## 2. What actually ran

| Kind | Run | Result | Evidence |
| --- | --- | --- | --- |
| CPU tests / offline smoke | Full suite; scripted 9-run smoke and resume | Pass; all §3.2 acceptance counts met; resume byte-identical | [admission note](2026-12-01-gpu-admission.md) |
| Real GPU (H100) | Reference smoke (20 tasks), eligibility, scorer, and example-oracle admission | Pass after the timing-stability split | same |
| Real GPU | §3.4 probe matrix, 2 independent processes | 10/10 probes passed in both | [qualification](2026-12-01-qualification.md) |
| Real GPU | Performance pack reference and oracles (27 cases); KernelBench reduced pack reference (21 tasks, 105 cases) | All correct / healthy | same; [matched note](2026-12-01-matched-timing.md) |
| Real GPU timing (diagnostic) | Bias measurement, 2 processes × 2 packs | Candidate guard +0.09–0.17 ms per call; self-vs-self 1.7–2.2× on memory-bound cases | qualification note |
| Real GPU timing (matched) | `matched_replay_v1` self-vs-self, 2 processes | Median 0.998–1.000; all 27 cases within ±5% in both runs | matched note |
| CPU (Triton interpreter) | Reliability study: 28 probes plus 1,950 historical kernels × 3 evaluator revisions | 54 legacy-only and 4 repaired-only acceptances; ranking tau-b 0.950 | [reliability CPU](2026-12-01-reliability-cpu/README.md) |
| Real GPU | Reliability CUDA re-score of the same frozen corpus (`66a80d5a…`) | Running at the time of writing | `/nvme2n1/yichen/tritongym-evidence/reports/reliability/natural-n10k-cuda/` |
| Live model calls | None | Blocked (section 4) | — |

## 3. Costs

- **Model calls and tokens:** 0 (no credentials configured). Dollar spend: $0.
- **GPU:** one H100 at a time, each job started only after the device was
  confirmed idle (server rule). Roughly 20 minutes of short jobs in total,
  plus the reliability CUDA re-score (`--jobs 1`, bounded by a 10-hour
  timeout).
- **CPU:** about 9.3 hours of low-priority worker time for the
  reliability-study CPU-interpreter scoring, plus routine test runs.

## 4. Blockers (recorded, not worked around)

1. **Model gateway / 27-run pilot / Leader-SS runs / live optimizer /
   process scoring.** `DEEPSEEK_API_KEY`, `ANTHROPIC_API_KEY`, and
   `ANTHROPIC_BASE_URL` are not configured. The lab's local Claude gateway
   serves interactive Claude Code from subscription seats and was not
   repurposed as a harness endpoint. **Needed from Yichen:** an approved key or
   endpoint, the exact model ID, and the spending allowance. Then run handoff
   §3.5 as written.
2. **Timing qualification.** The host CPUs were saturated by other users
   throughout (load average 180–490 on 256 threads). That produces bimodal host
   gaps and some unstable cases even under the matched protocol. No task is
   `timing_qualified`. **Needed:** a quieter window or isolated or pinned
   cores, then repeat `matched-self` twice.

## 5. Decisions for Yichen

- **Timing protocol:** adopt `matched_replay_v1` as the publication protocol?
  Also confirm the replay memory factor (currently 8), and decide whether to
  raise the 8.4M-element input limit for memory-bound performance cases.
  `docs/tritongym2-gpu-scoring.md` lists the protocol's open questions.
- **Splits:** decisions D1–D10 in `docs/tritongym2-splits.md` before the Dec 7–13
  freeze. Notably: attention placement, and the fact that the final split has
  no compute-bound family.
- **Reliability adjudication:** 69 disagreement rows need two independent
  semantic reviewers. Contract questions: may an `argmax` index be float?
  How should reference-randomized tasks be scored?
- **KernelBench:** whether to raise the input limit for its actual-size
  pack. 17 of the 21 selected problems overlap existing tasks, so only the
  4 unmatched problems (sigmoid and three max-pooling problems) add
  coverage of new kernel types.

## 6. Claim/evidence status (requirements, not findings)

| Intended claim | Status |
| --- | --- |
| Repaired evaluation changes conclusions | Tooling and CPU-interpreter evidence exist. A GPU re-score is running. Adjudication is pending. **No claim yet.** |
| Broader trustworthy benchmark | 20 tasks GPU-reference-checked; 3 tasks GPU-oracle-checked in both packs; 0 timing-qualified. |
| Better online decisions | **No evidence.** No live model runs. |
| Useful outer optimization | Offline-tested infrastructure only. |
| Transfer | Adapter and pinned subset only; heavy overlap documented. |
| Measurement methodology | Strongest current evidence: the diagnostic profiler is biased 1.7–2.2× on memory-bound kernels, and matched replay removes the bias in self-vs-self tests. Still needs a quiet-host repeat. |

## 7. Next concrete steps

1. When the CUDA reliability re-score finishes, commit its compact report and
   compare it with the CPU-interpreter disagreements.
2. As soon as credentials exist, run the §3.5 two-call smoke, then the
   27-run pilot with `--profile-config` using `matched_replay_v1`, after
   Yichen approves the protocol. Run the nine Leader-SS runs under the same
   settings.
3. Use real pilot traces to build the typed state/action controller and to
   annotate the first ten process-scoring decisions.
