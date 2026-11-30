# Benchmark health findings and repair queue

Audit date: November 30, 2026. Dataset source: main commit
`3befd9aebbd14d7c1656ca10f6c4473ec1affcdd`. The actual run used PyTorch
`2.5.1+cpu`, the first published shape per operator, seed 42, a 2,097,152-element
input limit, and a ten-second process timeout. Four CPU workers were used.

These are reference/input health observations. They do not establish that a
Triton oracle is correct or reproduce the H100 results in PR #6.

## Observed coverage

| Dataset | Probe passed | Different results on identical inputs | All-zero answer within old tolerance | CPU execution error | Size skip |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard (139) | 120 | 11 | 3 | 2 | 3 |
| OOD (13) | 9 | 1 | 0 | 0 | 3 |
| DSL (12) | 4 | 0 | 0 | 0 | 8 |
| **Total (164)** | **133** | **12** | **3** | **2** | **14** |

All 164 operators were inventoried; 150 executed. A passing probe covers one
reference/input configuration, not all shapes, precision modes, or oracles.
The two CPU errors are `bgmv_expand_slice` and `bgmv_shrink_kernel`, which force
CUDA. They need GPU validation before being classified as semantic defects.

## Repair priorities

| Priority | Evidence | Implemented here / next validation |
| --- | --- | --- |
| Valid domains and useful tolerances | `dropout`, `dequantize_rowwise`, and `per_block_int8` admit all-zero outputs under the old generic input/tolerance combination | The pilot supplies Boolean dropout masks, int8 dequantization inputs with meaningful scales, and a four-output quantization contract with exact integer checks. Regression tests reject zero-return shortcuts. These changes apply to the versioned pilot, not the old dataset. |
| Observable state | The old `adam_update` reference mutates arguments 0 and 2; `fill_kv_cache` mutates arguments 2 and 3 | Pilot Adam checks both required mutations and the unchanged gradient. The expanded development pack adds explicit K/V destinations and checks both cache mutations, including untouched slots. GPU validation remains pending. |
| Deterministic targets | Eleven Standard references and one OOD reference change on identical tensor inputs | All twelve now have declared successors in the expanded development pack: explicit labels/indices/draws and consolidated duplicate variants. These are new versioned contracts, not silent edits to the legacy dataset or scores. GPU oracle adaptation remains pending. |
| GPU eligibility and timing | CPU reference checks cannot validate a Triton launch or an oracle timing | Yogya's separate scorer PRs supply shared eligibility/timing; Yichen admits cases only after GPU reference/oracle validation. |
| Coverage | Fourteen first-shape probes exceed the CPU allocation limit | Preserve the skipped rows and rerun with reviewed limits on the appropriate machine. Do not count them as passes. |

The nondeterministic Standard references were `cache_transform`,
`copy_kv_to_blocked_cache`, `cross_entropy_loss`, `embedding`, `fast_ce_loss`,
`flash_decode2_llama`, `flash_decode2_phi`, `iv_dependent_matmul`,
`multinomial_sampling`, `quantize_kv_transform`, and `token_attn_llama2`.
The OOD reference was `blocksparse_matmul`. Randomized operations such as
sampling may need an explicit stochastic contract rather than a blanket
deterministic-output requirement.

The [development-pack guide](tritongym2-development-pack.md) records the exact
legacy-to-canonical mapping and changed semantics. Its ten new tasks add forty
public cases. `iv_dependent_matmul` maps to the existing `matmul` task, and the
two decode wrappers share one task; wrapper count is not task diversity.

## Reproduce and retain the evidence

```bash
python scripts/audit_benchmark_health.py \
  --dataset all --device cpu --timeout 10 \
  --max-input-elements 2097152 --workers 4 \
  --output reports/benchmark_health/legacy_cpu.json
```

The generated JSON records every operator, failure/skip reason, mutated input,
source warning, dataset hash, script hash, device, and package version. Source
warnings are heuristics. The Markdown sibling is a readable summary. Reports
are local artifacts; the **Benchmark reference health** Actions workflow
publishes the full reports as downloadable artifacts on relevant PRs and manual
runs. Its worker timeout is 15 seconds to allow for hosted-runner startup.

The legacy audit is diagnostic by default because known failures are part of
the repair backlog. `--strict` makes any flagged or unvalidated operator fail
the command. The new public pack has a separate required CPU acceptance gate.

## What is still needed before paper comparisons

1. Obtain Yogya's per-operator H100 JSON and exact probe script; align source
   commits, inputs, failures, and oracle/reference semantics with this report.
2. Validate pilot reference behavior on CUDA, then correct Triton submissions
   and timing baselines on every admitted shape/dtype. A CPU pass alone is
   insufficient. No new GPU oracle is certified by this PR.
3. Repair or explicitly exclude unresolved legacy tasks using a recorded rule
   before freezing the scored task set. Retain exclusion reasons.
4. Freeze private evaluation cases outside the agent workspace and run final
   evaluation only on already-selected code. The external-case CLI is an
   integration point; a deployed service must enforce filesystem separation.

The current milestone is a usable development contract, regression gates, and
an evidence-backed repair queue. The complete TritonGym 2.0 leaderboard suite
is not yet frozen.
