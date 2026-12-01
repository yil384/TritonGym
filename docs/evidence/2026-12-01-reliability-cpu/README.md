# Reliability study: CPU evidence, December 1, 2026

Compact copies of the CPU-only runs described in
[`docs/tritongym2-reliability-study.md`](../../tritongym2-reliability-study.md).
Full results, including per-candidate JSONL and source snapshots, are on the
lab server under `/nvme2n1/yichen/tritongym-evidence/reports/reliability/`.

- `probes-cpu/`: 28 deliberately constructed probes. These show how each
  evaluator revision treats known failure modes. They are **not prevalence**.
- `natural-n10k-cpu-interp/`: 1,950 historical model-generated kernels (tasks
  with first-shape inputs of at most 10,000 elements) scored **on CPU under the
  Triton interpreter**. Absolute acceptance rates do not transfer to GPU;
  930 kernels failed to compile or run under the interpreter.

Every disagreement in `adjudication.csv` is still `unadjudicated`. Two
independent semantic reviewers must fill `semantic_verdict` before any claim
about false acceptance. A GPU re-score of the same frozen corpus
(`corpus_sha256 66a80d5a…`) is pending.
