# Reliability study summary (cpu)

Corpus `918950cd36cf8321`; candidates by provenance: {'constructed_probe': 28}.

| Revision | Commit | Scored |
| --- | --- | ---: |
| legacy | `3befd9aebbd1` | 28 |
| pr6 | `3ead5b8e4892` | 28 |
| repaired | `40ccb2f693e1` | 28 |

## legacy->pr6

| Provenance | both accept | both reject | older only | newer only | unscored |
| --- | ---: | ---: | ---: | ---: | ---: |
| constructed_probe | 10 | 8 | 6 | 4 | 0 |

constructed_probe causes: dtype_complex_cast 2, integer_precision_above_2_53 1, missing_mutation 1, nonfinite 3, shared_input_aliasing 1, wrong_shape_broadcast 2

## pr6->repaired

| Provenance | both accept | both reject | older only | newer only | unscored |
| --- | ---: | ---: | ---: | ---: | ---: |
| constructed_probe | 10 | 14 | 4 | 0 | 0 |

constructed_probe causes: dtype_complex_cast 3, integer_precision_above_2_53 1

## legacy->repaired

| Provenance | both accept | both reject | older only | newer only | unscored |
| --- | ---: | ---: | ---: | ---: | ---: |
| constructed_probe | 9 | 11 | 7 | 1 | 0 |

constructed_probe causes: dtype_complex_cast 1, missing_mutation 1, nonfinite 3, shared_input_aliasing 1, wrong_shape_broadcast 2

Limits:
- Constructed probes measure evaluator behaviour on known failure shapes; they are not a prevalence estimate.
- Natural-candidate results depend on the device protocol recorded under 'environment'. CPU runs use float32 inputs (CUDA runs use float16) and Triton's interpreter when enabled; they are not GPU results.
- Cause categories explain why revisions differ. Semantic correctness is the adjudication sheet's separate verdict field; the repaired evaluator is not treated as ground truth.
