# Reliability study summary (cpu)

Corpus `66a80d5acbf99481`; candidates by provenance: {'natural_model_output': 1950}.

| Revision | Commit | Scored |
| --- | --- | ---: |
| legacy | `3befd9aebbd1` | 1950 |
| pr6 | `3ead5b8e4892` | 1950 |
| repaired | `40ccb2f693e1` | 1950 |

## legacy->pr6

| Provenance | both accept | both reject | older only | newer only | unscored |
| --- | ---: | ---: | ---: | ---: | ---: |
| natural_model_output | 654 | 1238 | 54 | 4 | 0 |

natural_model_output causes: candidate_input_mutation 1, large_error_not_reproduced 1, non_tensor_output 2, nondeterministic_reference 25, nonfinite 7, shared_input_aliasing 18, tolerance_only 1, wrong_shape_broadcast 3

## pr6->repaired

| Provenance | both accept | both reject | older only | newer only | unscored |
| --- | ---: | ---: | ---: | ---: | ---: |
| natural_model_output | 658 | 1292 | 0 | 0 | 0 |

## legacy->repaired

| Provenance | both accept | both reject | older only | newer only | unscored |
| --- | ---: | ---: | ---: | ---: | ---: |
| natural_model_output | 654 | 1238 | 54 | 4 | 0 |

natural_model_output causes: candidate_input_mutation 1, large_error_not_reproduced 1, non_tensor_output 2, nondeterministic_reference 25, nonfinite 8, shared_input_aliasing 18, wrong_shape_broadcast 3

Ranking `tritonareana` legacy->pr6 (model|method, 81 tasks): Kendall tau-b 0.9566395663956639, 4 order flips, max |rank change| 3.0.

Ranking `tritonareana` pr6->repaired (model|method, 81 tasks): Kendall tau-b 1.0, 0 order flips, max |rank change| 0.0.

Ranking `tritonareana` legacy->repaired (model|method, 81 tasks): Kendall tau-b 0.9566395663956639, 4 order flips, max |rank change| 3.0.

Limits:
- Constructed probes measure evaluator behaviour on known failure shapes; they are not a prevalence estimate.
- Natural-candidate results depend on the device protocol recorded under 'environment'. CPU runs use float32 inputs (CUDA runs use float16) and Triton's interpreter when enabled; they are not GPU results.
- Cause categories explain why revisions differ. Semantic correctness is the adjudication sheet's separate verdict field; the repaired evaluator is not treated as ground truth.
