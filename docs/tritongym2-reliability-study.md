# Benchmark reliability study: old versus repaired evaluator

December 1, 2026. Implements the infrastructure for handoff Section 4,
"P1 Benchmark reliability study", and research-protocol hypothesis 1. The CPU
results below are probe results and a CPU-interpreter diagnostic. They are
not GPU results, prevalence estimates or adjudicated findings.

## What is compared

The legacy scoring path is `benchmark/eval` (`tools._make_evaluator`,
`GenericEvaluator.evaluate_code`, `tools.verifier`). Its history:

| Label | Commit | Evaluator change |
| --- | --- | --- |
| `legacy` | `3befd9aebbd14d7c1656ca10f6c4473ec1affcdd` | State before PR #6. Comparison is `(out - ref).abs()` with broadcasting, NaN differences are mapped to zero error, reference and candidate share one input set, and correctness is read from the last timed call. |
| `pr6` | `3ead5b8e48924bdfd0aa4b38a217311a69f17d59` | Yogya Mehrotra's PR #6 commit: shape check, finite-pattern check, fresh inputs, separate correctness call. Compares through `float64`. |
| `repaired` | `40ccb2f693e10f138450a0df44618650fdd7d5da` | PR #9 integration: PR #6 plus complex, boolean and exact-integer comparison. The `benchmark/eval` files are byte-identical at current main (`2786d7c`). |

Each revision is extracted with `git archive` (`benchmark/__init__.py`,
`benchmark/agents`, `benchmark/eval`) into the study directory. The study
records every file's SHA-256 and re-extracts the files if they change. Each
candidate is scored in a fresh subprocess whose import path is that tree.
The worker records the resolved module path and fails if it is outside the
pinned tree. The decision is the revision's own
`verifier()` message applied to its own `evaluate_code()` result (one call; no
re-implementation of either rule). Task specs are read from pinned commits. The
legacy `data_v2`/`data_ood_v2` spec files are identical at the `legacy` and
`repaired` commits, so this study does not change any task definition.

## Method

1. **Freeze.** `manifest.json` lists every candidate with the SHA-256 of its
   exact bytes (copied to `sources/<sha256>.py`) and its provenance:
   `natural_model_output` or `constructed_probe`. These are always reported
   separately. It also records the task, the semantic reference (spec path,
   commit, file hash, reference-source hash), labels (`corpus`, `model`,
   `method`) and exclusions with reasons. A second freeze into the same
   directory must reproduce the same corpus hash; otherwise the command fails.
2. **Score.** Every (candidate, revision) pair runs in its own process with
   a timeout, one torch thread, and Triton/inductor caches and `TMPDIR` inside
   the study directory. Records go to `results/<label>.<device>.jsonl`. Pairs
   already recorded for the same commit, source hash and worker-mode protocol
   (`score-v1`, `independent-v2` in `study.py`; bump it when a mode's behaviour
   changes) are not rerun. Externally killed workers are rerun. Each record also
   keeps the exact worker file hash.
3. **Independent recomputation** (`worker.py independent`). This step imports
   no evaluator revision. It rebuilds the legacy inputs (seed 42, standard
   normal, first shape case), evaluates the reference in `float64` on the CPU,
   and runs it twice from the same RNG state to test repeatability (NaN-aware).
   A third run from a different global RNG state flags references that draw
   random numbers internally, which no evaluator revision reseeds. It then runs the
   candidate once on fresh inputs. The record covers structure, shape, dtype
   category, non-finite pattern, maximum error against `float64`, arguments the
   reference mutates, and whether the candidate reproduces that state.
4. **Report.** `report.json` contains per-revision outcome categories by
   provenance, pairwise agreement tables and disagreement causes, probe
   outcomes, and ranking sensitivity. `adjudication.json`/`.csv` has one row per
   disagreement. `summary.md` and `usage.json` record the summary and worker
   wall time.

### Disagreement causes

A cause explains why two revisions decided differently. It is not a
correctness verdict. Each cause is derived from the rejecting revision's own
message and, where needed, the independent recomputation:
`wrong_shape_broadcast`, `nonfinite`, `missing_mutation` (newer rejects; the
reference mutates inputs the candidate leaves unchanged), `shared_input_aliasing`
(the reference mutates inputs; any other disagreement), `dtype_complex_cast`,
`integer_precision_above_2_53`, `integer_exactness`, `tolerance_only`,
`nondeterministic_reference`, `crash_timeout`, `evaluator_error`.

### Adjudication

Every sheet row starts with `semantic_verdict: "unadjudicated"`. Allowed values
are `semantically_correct`, `semantically_incorrect`, and `contract_ambiguous`.
`auto_suggestion` comes only from the `float64` recomputation. Neither
revision's verdict is treated as ground truth. Regenerating the report keeps
any filled `semantic_verdict`, `adjudicator` and `adjudication_notes` for an
unchanged source hash. Probe rows also carry the probe's construction label.
That label states what the probe was built to be; it is not an adjudication.

### Ranking sensitivity

Systems are `model|method`, `method`, and `model` within one natural corpus.
Each system's acceptance rate uses the tasks scored under both revisions as
its denominator. A missing candidate counts as a failure, as in
`summarize_results.py`. The report gives average ranks with ties, per-system
rank changes, Kendall's tau-b (checked against `scipy.stats.kendalltau`),
discordant system pairs, and a deterministic task-level bootstrap of tau-b.
The bootstrap resamples tasks, not candidates.

## Commands

```bash
# Constructed probes only (CPU; what CI exercises in miniature)
CUDA_VISIBLE_DEVICES="" python scripts/reliability_study.py run \
  --out /nvme2n1/yichen/tritongym-evidence/reports/reliability/probes-cpu \
  --device cpu --jobs 6 --timeout 60 --bootstrap 0

# Natural historical candidates, predeclared subset, CPU via Triton's interpreter
R=/nvme2n1/yichen/tritongym-evidence/reports/reliability/natural-n10k-cpu-interp
CUDA_VISIBLE_DEVICES="" python scripts/reliability_study.py freeze --out $R --no-probes \
  --natural-root tritonareana=/home/yichen/workspace/TritonAreana/generated_code \
  --natural-root arena-test=/home/yichen/workspace/test/TritonArena/generated_code \
  --max-input-numel 10000
CUDA_VISIBLE_DEVICES="" python scripts/reliability_study.py score --out $R --device cpu \
  --jobs 12 --timeout 120 --triton-interpret            # all three revisions
CUDA_VISIBLE_DEVICES="" python scripts/reliability_study.py independent --out $R --device cpu \
  --jobs 12 --timeout 120 --triton-interpret            # disagreements only
CUDA_VISIBLE_DEVICES="" python scripts/reliability_study.py report --out $R --device cpu --bootstrap 1000

# Later, on the lab GPU (not run): same frozen corpus, new study directory.
# Check that the printed corpus_sha256 equals the CPU study's (66a80d5a...).
python scripts/reliability_study.py freeze --out $GPU_DIR ...same freeze flags...
python scripts/reliability_study.py score --out $GPU_DIR --device cuda --jobs 1 --timeout 120
python scripts/reliability_study.py independent --out $GPU_DIR --device cuda --jobs 1
python scripts/reliability_study.py report --out $GPU_DIR --device cuda --bootstrap 1000
```

Under `--device cuda` the worker requires `torch.cuda.is_available()` and
records the device name. The legacy evaluator then uses `float16` inputs and
CUDA-event timing exactly as historically. Run the GPU step only within the
approved allocation and after checking `nvidia-smi`; see the handoff resource
rules. Use `--jobs 1` unless a GPU is reserved for this purpose.

Tests: `CUDA_VISIBLE_DEVICES="" python -m pytest tests/ci/test_reliability_study.py -q`.
They need the pinned commits in local history, so the CPU CI job now checks
out with `fetch-depth: 0`.

## Corpus provenance

| Corpus | Provenance | Location (read only) | Notes |
| --- | --- | --- | --- |
| `probes` | `constructed_probe` | `benchmark/reliability/probes.py` | 28 plain-PyTorch candidates on `add`, `adam_update`, `argmax`, `relu` and three inline probe tasks (`rs_fft` complex, `rs_big_int` int64 above 2**53, `rs_log` with reference NaN/-inf). Inline tasks exist only in the study's frozen spec file. |
| `tritonareana` | `natural_model_output` | `/home/yichen/workspace/TritonAreana/generated_code/<model>/<method>/<op>_code.py` | Historical Triton outputs from the original TritonGym runs (file mtimes 2025-09-21 to 2025-11-21), 10 models × {oneshot, geak, alphaevolve, leader}. `generated_code/leader/` has no recorded model and is labelled `unrecorded`. Generation commit, prompts and seeds were not recorded with the files. |
| `arena-test` | `natural_model_output` | `/home/yichen/workspace/test/TritonArena/generated_code` | Small older run. In the `--max-input-numel 10000` subset, every file was excluded by task or size. |

Excluded and not guessed: 3,307 flat files directly under
`TritonAreana/generated_code` (`aa_leader_*` intermediate attempts and
flattened duplicates without reliable labels), 76 files for tasks outside the
selected suites (for example `tlx_*`), and 1,469 natural candidates whose
first-case input exceeds 10,000 elements. This size rule was set before
scoring to bound CPU-interpreter cost. It selects 81 of 152 Standard/OOD tasks;
the full corpus remains for the GPU run. Historical `logs/` JSON files were
inspected but not used as old verdicts. The checked files report "No CUDA GPUs
are available", so they are not original GPU results.

## Results run on December 1, 2026 (CPU)

Environment: Python 3.13.9, torch 2.10.0+cu128 with `CUDA_VISIBLE_DEVICES=""`,
Triton 3.6.0 (interpreter only where stated), one thread per worker. Scoring
used worker protocol `score-v1` (worker file `9ce41821…`, commit `3dc9fba`) and
independent protocol `independent-v2`. Evidence:
`/nvme2n1/yichen/tritongym-evidence/reports/reliability/`.

### Constructed probes (`probes-cpu/`)

Probe results only. They show how each revision handles a known failure
shape and say nothing about how often such failures occur.

28 probes; acceptances: `legacy` 16, `pr6` 14, `repaired` 10.

| Pair (older → newer) | both accept | both reject | older only | newer only | causes |
| --- | ---: | ---: | ---: | ---: | --- |
| legacy → repaired | 9 | 11 | 7 | 1 | nonfinite 3, wrong_shape_broadcast 2, missing_mutation 1, dtype_complex_cast 1 (older only); shared_input_aliasing 1 (newer only) |
| legacy → pr6 | 10 | 8 | 6 | 4 | nonfinite 3, wrong_shape_broadcast 2, missing_mutation 1 (older only); dtype_complex_cast 2, integer_precision_above_2_53 1, shared_input_aliasing 1 (newer only) |
| pr6 → repaired | 10 | 14 | 4 | 0 | dtype_complex_cast 3, integer_precision_above_2_53 1 (older only) |

Behaviour observed from the pinned legacy code:

- It accepts all-NaN and single-NaN outputs (`add_all_nan`, `add_one_nan`).
  It also accepts NaN replaced by zero where the reference legitimately has
  NaN (`log_nan_to_zero`). It accepts broadcast-equal wrong shapes
  (`add_extra_leading_dim`, `add_duplicated_batch`). It also accepts a float
  index for an int64 `argmax` (`argmax_float_index`).
- For the in-place `adam_update` task, the reference's returned tensor is the
  shared input `p`. The legacy comparison therefore reads one tensor twice:
  a do-nothing candidate is accepted (`adam_do_nothing`, a false acceptance),
  and a correct out-of-place candidate is rejected (`adam_correct_out_of_place`,
  a false rejection). The `float64` recomputation shows the no-op differs from
  the reference by 0.0103, just above the 1e-2 tolerance. A no-op therefore
  fails by only a small margin under this legacy task/tolerance. This is a
  benchmark-health observation for the legacy dataset.
- PR #6's `float64` comparison accepts the dropped imaginary part
  (`fft_real_part_only`), the conjugated FFT (`fft_conjugated`), and int64
  answers off by one above 2**53 (`big_int_off_by_one`). The legacy code
  rejected all three. The repaired revision rejects them again. These
  probes show the regression that PR #9 fixed.
- All revisions agree on the positive controls and on the compile, runtime,
  timeout, off-by-one and list-output probes. All revisions accept the
  pure-PyTorch `add` candidate because this path has no eligibility check.

All 11 probe disagreements are `unadjudicated` in `adjudication.json`. Their
automatic suggestions match the construction labels for the 10
correct/incorrect probes. `argmax_float_index` is
`manual_review_values_match_but_dtype_category_differs`, a contract question.
CPU worker wall time: legacy 233.7 s, pr6 201.6 s, repaired 194.3 s, and
independent recomputation 57.5 s. The intentional timeout probe accounts for
60 s per revision.

### Natural historical candidates, CPU interpreter (`natural-n10k-cpu-interp/`)

Diagnostic protocol: CPU, `float32` inputs, `TRITON_INTERPRET=1`, 120 s per
candidate including process start, one shape case (index 0), seed 42. The
corpus has 1,950 frozen natural candidates covering 81 tasks and
29 model|method configurations from `tritonareana`
(`corpus_sha256 66a80d5a…`). Every candidate was scored under all three
revisions, with no unscored pairs. Each revision had three symmetric
timeouts. Many candidates fail under the CPU interpreter for reasons unrelated
to the evaluator, including 681 runtime errors, 249 compile/import failures
and 14 process crashes under `repaired`. Absolute acceptance rates therefore
do not estimate GPU pass rates.

| Revision | accepted | of 1,950 |
| --- | ---: | ---: |
| legacy | 708 | 36.3% |
| pr6 | 658 | 33.7% |
| repaired | 658 | 33.7% |

| Pair | both accept | both reject | older only | newer only |
| --- | ---: | ---: | ---: | ---: |
| legacy → repaired | 654 | 1,238 | 54 | 4 |
| legacy → pr6 | 654 | 1,238 | 54 | 4 |
| pr6 → repaired | 658 | 1,292 | 0 | 0 |

Cause categories for the 58 legacy→repaired disagreements are derived from
the evaluator messages and the `float64` recomputation. They are not verdicts:

| Cause | legacy only | repaired only | Tasks |
| --- | ---: | ---: | --- |
| nondeterministic_reference (reference draws from the global RNG) | 25 | 0 | `flash_decode2_llama` 12, `flash_decode2_phi` 13 |
| shared_input_aliasing | 16 | 2 | `uniform_sampling` 9, `index_select_bwd` 7; `adam_update` 2 (repaired only) |
| nonfinite | 8 | 0 | `cross_entropy_loss` 3, `flash_decode2_phi`, `index_select_bwd`, `index_select_cat`, `logsumexp_fwd`, `dequantize_rowwise` |
| wrong_shape_broadcast | 3 | 0 | `argmax` 2, `softmax_flaggems` 1 |
| dtype_complex_cast (non-tensor output for an int64 reference) | 2 | 0 | `argmax` |
| tolerance_only | 0 | 2 | `fast_rope_embedding`, `masked_select` |

All 58 sheet rows are `unadjudicated`. Automatic suggestions:
29 `manual_review_reference_draws_global_rng`, 17 inconsistent at tolerance,
3 inconsistent shape, 3 inconsistent non-finite pattern, 2 non-tensor output,
and 4 `consistent_with_float64_reference`. The 4 consistent rows are exactly the
repaired-only acceptances: two `adam_update` kernels rejected by legacy
input aliasing, plus `fast_rope_embedding` and `masked_select`. In those two,
the legacy error was 2.6e6 and 2.8e21, which suggests uninitialized output
memory in the legacy timing-loop output. This needs review. Most legacy-only
acceptances concentrate in tasks the benchmark health audit already flagged:
nondeterministic references and in-place references. Reviewers must decide
those cases against a contract, not against either evaluator. No natural
candidate in this subset triggered the PR #6 complex or above-2**53 integer
regressions; `pr6` and `repaired` agree on all 1,950.

Ranking sensitivity, legacy → repaired, over the same 81 tasks with missing
candidates counted as failures (task-bootstrap 95% interval, 1,000 resamples):

| Systems | Count | Kendall tau-b | Interval | Discordant pairs | Max rank change |
| --- | ---: | ---: | --- | ---: | ---: |
| model|method | 29 | 0.950 | 0.881–0.981 | 6 of 406 | 3.0 |
| model | 10 | 0.944 | 0.822–1.000 | 1 of 45 | 1.0 |
| method | 4 | 1.000 | 0.667–1.000 | 0 of 6 | 0 |

The method order is unchanged (oneshot, alphaevolve, leader, geak), but the
levels drop: leader 115→101 accepted of 405 slots (−3.5 points), alphaevolve
235→218 of 729, oneshot 229→218 of 648, and geak 129→121 of 567. Of the six
model|method order flips, three involve a `leader` configuration. In this
CPU diagnostic, the repair mainly lowers acceptance levels. It reorders a
few near-tied configurations but not methods. A GPU rerun and adjudication
are needed before this becomes a paper claim.

CPU worker wall time, summed over parallel workers: legacy 13,101 s, pr6
9,129 s, repaired 11,200 s, independent 296 s. The study used 12 workers at
nice 10 with one thread each and made no GPU or model calls.

## What still needs GPU or human work

- **GPU rerun.** Run the same frozen natural corpus under `--device cuda`
  (`float16` inputs, real Triton, CUDA timing loop), then the full corpus
  without the size cap. Until then, natural-candidate numbers are a
  CPU-interpreter diagnostic. The interpreter differs from CUDA in
  precision, unsupported features, out-of-bounds behaviour and speed.
- **Semantic adjudication.** Every disagreement row is `unadjudicated`. A
  reviewer should record verdicts against the task contract, using the
  `float64` recomputation as evidence, not as the verdict. Fill a second
  independent review before publishing agreement rates.
- **Eligibility.** The legacy `benchmark/eval` path never checks Triton
  runtime eligibility. In all three revisions, the pure-PyTorch probe is
  accepted. The study reports this gap and does not change it. Eligibility
  belongs to the shared scorer (`benchmark/taskpacks/eligibility.py`).
- **Ranking claims.** Rankings come from historical runs with unrecorded
  generation settings and one shape case per task. Treat rank changes as a
  sensitivity check of the evaluator, not as a model leaderboard.
