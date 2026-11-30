# Legacy evaluator correctness revision

This revision integrates Yogya's original PR #6 and closes the numeric
regressions found during review. The original contribution is retained in
commit ancestry. It changes acceptance behavior in both agent feedback and the
legacy scoring command, so record the repository commit for all new results.
Historical leaderboard data is not recomputed by this change.

## Shared comparison rules

- The candidate output must be a tensor with exactly the reference shape.
- Boolean, integer, real floating, and complex categories must match.
- Boolean and integer values must be exact. Integer widths may differ, but
  values never pass through floating point during comparison. Signed and
  unsigned representations cannot alias a negative value.
- Real floating precision may differ. The existing absolute tolerance remains
  `1e-2`; the relative-error statistic remains diagnostic.
- Complex outputs retain both components. Error is the magnitude of the
  complex difference; matching nonfinite values in one component cannot hide
  a changed finite value in the other.
- As specified in PR #6, matching NaN and signed-infinity patterns in a legacy
  reference remain accepted. The separate TritonGym 2.0 task-pack protocol
  requires finite reference results and has its own declared tolerances.

The reference and candidate receive independent input copies. Correctness is
judged on a fresh call, separately from timed repeated execution. This closes
the shared-input false acceptance for in-place operators. It does not establish
stable timing for mutated workloads or prove Triton eligibility.

## Regression evidence

The CPU suite exercises all-NaN outputs, broadcastable wrong shapes, missing
in-place updates, complex-to-real casts, adjacent int64 values above `2**53`,
signed/unsigned boundaries, and partially nonfinite complex values. Positive
controls retain valid real, complex, discrete, empty, and noncontiguous results.

```bash
python -m pytest tests/ci/test_evaluator_correctness.py \
  tests/ci/test_evaluator_numeric_precision.py \
  tests/ci/test_legacy_complex_regression.py -q
python -m pytest tests/ci -q
```

The original H100 probe results in PR #6 belong to its original revision.
Rerun GPU probes and agent comparisons under the final merged revision before
reporting updated counts. CPU regressions are not a substitute for that run.
