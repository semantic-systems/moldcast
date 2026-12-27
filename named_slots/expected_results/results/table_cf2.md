# Round 2: MOLDCAST-KG on CounterFact (functional relations, cleaned queries)

## Data

16 relations (one slot each): P30 (place), P27 (place), P176 (organisation), P103 (language), P495 (place), P17 (place), P20 (place), P449 (organisation), P740 (place), P19 (place), P159 (place), P364 (language), P127 (organisation), P140 (other), P641 (other), P36 (place).

| Split | Pairs | Queries | Passages | Pairs with a held-out template |
| --- | --- | --- | --- | --- |
| train | 7391 | 14782 | 14782 | 0 |
| dev | 441 | 882 | 882 | 0 |
| test | 2476 | 4952 | 4952 | 1655 |

## Table 1. Retrieval (test; exact search over the whole corpus)

| System | NDCG@10 | Pairwise (%) | Query-free pairwise (%) | Test-only NDCG@10 | Hard: NDCG@10 / pairwise (%) | Oracle: NDCG@10 / pairwise (%) | Top-10 false clashes (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Zero-shot cosine | 0.589 | 0.0 | - | 0.618 | - | - | 77.7 |
| SparseCL | 0.883 ± 0.038 | 77.2 ± 8.4 | 1.1 ± 0.4 | 0.901 ± 0.034 | - | - | - |
| property slots, round 1 (sigmoid) | 0.963 ± 0.003 | 97.9 ± 0.1 | 0.0 ± 0.0 | 0.980 ± 0.001 | 0.725 ± 0.016 / 47.9 ± 2.6 | 0.804 ± 0.006 / 61.8 ± 6.8 | 82.5 ± 0.7 |
| property slots, softmax + detached + bounded | 0.899 ± 0.002 | 82.9 ± 6.2 | 0.0 ± 0.0 | 0.920 ± 0.011 | 0.878 ± 0.011 / 83.4 ± 1.0 | 0.829 ± 0.008 / 84.2 ± 1.1 | 89.2 ± 1.3 |
| property slots, gold-routed training | 0.908 ± 0.003 | 87.9 ± 0.3 | 0.0 ± 0.0 | 0.935 ± 0.002 | 0.904 ± 0.003 / 89.6 ± 0.3 | 0.909 ± 0.003 / 90.1 ± 0.3 | 89.4 ± 0.1 |
| free slots (paper 1) | 0.985 ± 0.000 | 98.4 ± 0.2 | 0.0 ± 0.0 | 0.991 ± 0.001 | 0.604 ± 0.022 / 6.0 ± 8.7 | - / - | 74.8 ± 0.4 |
| control for sd: shuffled labels | 0.975 ± 0.001 | 98.5 ± 0.4 | 0.0 ± 0.0 | 0.988 ± 0.001 | 0.604 ± 0.016 / 5.0 ± 4.8 | 0.850 ± 0.013 / 70.7 ± 2.8 | 76.3 ± 0.2 |
| control for routed: shuffled labels | 0.958 ± 0.001 | 95.7 ± 0.1 | 0.0 ± 0.0 | 0.976 ± 0.000 | 0.607 ± 0.020 / 6.5 ± 7.0 | 0.879 ± 0.001 / 81.4 ± 0.1 | 74.3 ± 0.1 |
| sd + subject binding | 0.905 ± 0.007 | 89.4 ± 0.3 | 0.0 ± 0.0 | 0.936 ± 0.004 | 0.884 ± 0.012 / 83.8 ± 0.8 | 0.868 ± 0.007 / 85.3 ± 0.8 | 89.1 ± 0.2 |
| routed + subject binding | 0.892 ± 0.004 | 80.6 ± 1.0 | 0.0 ± 0.0 | 0.915 ± 0.004 | 0.892 ± 0.004 / 86.4 ± 0.6 | 0.903 ± 0.004 / 87.3 ± 0.6 | 88.0 ± 0.2 |
| control for sd + binding: shuffled labels | 0.951 ± 0.002 | 96.6 ± 0.4 | 0.0 ± 0.0 | 0.975 ± 0.001 | 0.620 ± 0.008 / 14.0 ± 4.7 | 0.780 ± 0.013 / 57.7 ± 2.8 | 78.7 ± 0.1 |
| control for routed + binding: shuffled labels | 0.915 ± 0.006 | 89.8 ± 0.7 | 0.0 ± 0.0 | 0.945 ± 0.003 | 0.599 ± 0.009 / 9.6 ± 2.2 | 0.795 ± 0.003 / 71.2 ± 1.2 | 77.6 ± 0.5 |

Hard: every text uses only its most committed slot. Oracle: every text uses only the slot of its gold relation (property-supervised models). Each with its own alpha, chosen on dev.

## Table 2. E1: does slot P commit exactly when a passage states P?

| System | Macro AUC | Argmax = relation (%) | Argmax, held-out templates (%) | Commitment, gold slot | Commitment, other slots |
| --- | --- | --- | --- | --- | --- |
| linear probe on frozen bge | - | 96.9 | 96.5 | - | - |
| property slots, round 1 (sigmoid) | 0.977 ± 0.002 | 86.9 ± 1.2 | 86.7 ± 0.7 | 0.57 ± 0.01 | 0.12 ± 0.00 |
| property slots, softmax + detached + bounded | 1.000 ± 0.000 | 99.6 ± 0.1 | 99.7 ± 0.1 | 0.96 ± 0.00 | 0.00 ± 0.00 |
| property slots, gold-routed training | 1.000 ± 0.000 | 99.7 ± 0.0 | 99.7 ± 0.0 | 0.97 ± 0.00 | 0.00 ± 0.00 |
| free slots (paper 1) | 0.530 ± 0.025 | 6.6 ± 1.3 | 6.9 ± 1.2 | 0.49 ± 0.01 | 0.49 ± 0.01 |
| control for sd: shuffled labels | 0.495 ± 0.025 | 7.9 ± 4.1 | 7.7 ± 4.4 | 0.07 ± 0.00 | 0.06 ± 0.00 |
| control for routed: shuffled labels | 0.494 ± 0.030 | 7.0 ± 2.6 | 6.7 ± 2.7 | 0.07 ± 0.00 | 0.06 ± 0.00 |
| sd + subject binding | 1.000 ± 0.000 | 99.1 ± 0.1 | 99.2 ± 0.1 | 0.94 ± 0.00 | 0.00 ± 0.00 |
| routed + subject binding | 1.000 ± 0.000 | 99.1 ± 0.1 | 99.2 ± 0.2 | 0.94 ± 0.00 | 0.00 ± 0.00 |
| control for sd + binding: shuffled labels | 0.488 ± 0.016 | 6.8 ± 1.6 | 6.5 ± 1.7 | 0.07 ± 0.00 | 0.06 ± 0.00 |
| control for routed + binding: shuffled labels | 0.485 ± 0.012 | 6.8 ± 1.8 | 6.5 ± 1.7 | 0.07 ± 0.00 | 0.06 ± 0.00 |

Free slots matched to relations post hoc (Hungarian, dev).

## Table 3. E2: is the clash attributed to the property that changed?

| System | Top-1 (%) | Top-1, held-out templates (%) | Gold slot's share (%) | Misattributions to the top-2 wrong slots (%) |
| --- | --- | --- | --- | --- |
| property slots, round 1 (sigmoid) | 79.2 ± 2.8 | 78.8 ± 2.6 | 52.4 ± 2.4 | 48.7 ± 4.7 |
| property slots, softmax + detached + bounded | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.0 | 66.7 ± 57.7 |
| property slots, gold-routed training | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.0 | 100.0 ± 0.0 |
| free slots (paper 1) | 13.3 ± 2.7 | 13.8 ± 3.5 | 7.7 ± 0.1 | 26.8 ± 5.5 |
| control for sd: shuffled labels | 7.8 ± 3.1 | 7.7 ± 3.2 | 7.0 ± 0.4 | 37.4 ± 2.2 |
| control for routed: shuffled labels | 7.5 ± 2.7 | 7.2 ± 2.8 | 6.9 ± 0.3 | 42.0 ± 3.0 |
| sd + subject binding | 99.7 ± 0.0 | 99.7 ± 0.1 | 99.5 ± 0.0 | 90.0 ± 2.9 |
| routed + subject binding | 99.7 ± 0.0 | 99.7 ± 0.0 | 99.5 ± 0.0 | 78.6 ± 3.3 |
| control for sd + binding: shuffled labels | 6.9 ± 2.2 | 6.7 ± 2.3 | 6.9 ± 0.7 | 33.5 ± 0.8 |
| control for routed + binding: shuffled labels | 7.2 ± 2.7 | 7.0 ± 2.4 | 6.9 ± 0.3 | 36.2 ± 0.9 |

Chance: 6.2%.

## Table 4. E3: switching off one slot

| System | Pairwise (%) | Own slot's share of the drop (%) | Largest drop on own slot (%) | Mean drop, own slot (points) | Mean drop, other slot (points) |
| --- | --- | --- | --- | --- | --- |
| property slots, round 1 (sigmoid) | 97.9 ± 0.1 | 66.3 ± 3.2 | 83.3 ± 3.6 | 48.1 ± 5.1 | 1.4 ± 0.1 |
| property slots, softmax + detached + bounded | 82.9 ± 6.2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 82.1 ± 6.5 | -0.0 ± 0.0 |
| property slots, gold-routed training | 87.8 ± 0.3 | 100.0 ± 0.0 | 100.0 ± 0.0 | 86.2 ± 0.7 | 0.0 ± 0.0 |
| free slots (paper 1) | 98.4 ± 0.2 | 7.6 ± 1.3 | 6.2 ± 0.0 | 1.2 ± 0.3 | 1.3 ± 0.1 |
| control for sd: shuffled labels | 98.5 ± 0.4 | 9.3 ± 4.1 | 10.4 ± 3.6 | 0.9 ± 0.1 | 1.1 ± 0.1 |
| control for routed: shuffled labels | 95.7 ± 0.1 | 5.5 ± 1.2 | 8.3 ± 3.6 | 2.0 ± 0.2 | 2.4 ± 0.2 |
| sd + subject binding | 89.4 ± 0.4 | 99.8 ± 0.1 | 100.0 ± 0.0 | 87.3 ± 0.5 | 0.0 ± 0.0 |
| routed + subject binding | 80.6 ± 1.0 | 99.9 ± 0.0 | 100.0 ± 0.0 | 76.4 ± 1.4 | 0.0 ± 0.0 |
| control for sd + binding: shuffled labels | 96.6 ± 0.4 | 7.3 ± 4.8 | 8.3 ± 3.6 | 1.4 ± 0.1 | 1.9 ± 0.2 |
| control for routed + binding: shuffled labels | 89.8 ± 0.7 | 6.0 ± 0.9 | 2.1 ± 3.6 | 2.7 ± 0.2 | 3.5 ± 0.2 |

## Table 5. E4: do the values encode the object?

| System | Decoding top-1 (%) | Chance (%) | Clash: same / different object | Clash: paraphrase / contradiction |
| --- | --- | --- | --- | --- |
| property slots, round 1 (sigmoid) | 99.8 ± 0.1 | 4.6 ± 0.0 | 0.027 ± 0.001 | 0.017 ± 0.000 |
| property slots, softmax + detached + bounded | 98.9 ± 0.9 | 4.6 ± 0.0 | 0.019 ± 0.003 | 0.017 ± 0.001 |
| property slots, gold-routed training | 99.5 ± 0.4 | 4.6 ± 0.0 | 0.020 ± 0.002 | 0.021 ± 0.001 |
| free slots (paper 1) | 99.7 ± 0.0 | 4.6 ± 0.0 | 0.025 ± 0.003 | 0.018 ± 0.001 |
| control for sd: shuffled labels | 99.8 ± 0.0 | 4.6 ± 0.0 | 0.016 ± 0.004 | 0.008 ± 0.002 |
| control for routed: shuffled labels | 100.0 ± 0.0 | 4.6 ± 0.0 | 0.007 ± 0.000 | 0.004 ± 0.000 |
| sd + subject binding | 96.5 ± 0.2 | 4.6 ± 0.0 | 0.107 ± 0.009 | 0.011 ± 0.000 |
| routed + subject binding | 96.9 ± 0.1 | 4.6 ± 0.0 | 0.126 ± 0.008 | 0.011 ± 0.001 |
| control for sd + binding: shuffled labels | 84.9 ± 0.3 | 4.6 ± 0.0 | 0.244 ± 0.007 | 0.006 ± 0.001 |
| control for routed + binding: shuffled labels | 92.7 ± 1.1 | 4.6 ± 0.0 | 0.214 ± 0.010 | 0.006 ± 0.001 |

## Table 6. E5: interventions on the values

| System | Swap gold slot: flips (%) | Swap random slot: flips (%) | Transplant query's object: flips (%) | Transplant other object: flips (%) | Other object: clash after / before (median) |
| --- | --- | --- | --- | --- | --- |
| property slots, round 1 (sigmoid) | 87.3 ± 3.3 | 4.0 ± 0.3 | 55.4 ± 4.5 | 1.7 ± 0.5 | 0.96 ± 0.02 |
| property slots, softmax + detached + bounded | 100.0 ± 0.0 | 0.0 ± 0.0 | 99.8 ± 0.3 | 19.8 ± 4.8 | 0.88 ± 0.00 |
| property slots, gold-routed training | 100.0 ± 0.0 | 0.0 ± 0.0 | 100.0 ± 0.0 | 13.3 ± 0.6 | 0.94 ± 0.00 |
| free slots (paper 1) | 4.2 ± 0.5 | 3.6 ± 0.4 | 1.1 ± 0.3 | 0.2 ± 0.1 | 0.93 ± 0.03 |
| control for sd: shuffled labels | 3.4 ± 0.2 | 3.5 ± 0.2 | 0.9 ± 0.1 | 0.1 ± 0.1 | 0.98 ± 0.02 |
| control for routed: shuffled labels | 5.8 ± 0.5 | 6.0 ± 0.2 | 2.1 ± 0.3 | 0.3 ± 0.1 | 0.97 ± 0.02 |
| sd + subject binding | 99.9 ± 0.0 | 0.1 ± 0.0 | 99.4 ± 0.3 | 13.3 ± 0.5 | 1.02 ± 0.01 |
| routed + subject binding | 100.0 ± 0.0 | 0.0 ± 0.0 | 99.7 ± 0.1 | 14.9 ± 0.3 | 1.06 ± 0.01 |
| control for sd + binding: shuffled labels | 7.2 ± 1.3 | 7.4 ± 0.1 | 1.1 ± 0.1 | 0.2 ± 0.0 | 1.22 ± 0.02 |
| control for routed + binding: shuffled labels | 12.6 ± 1.4 | 11.7 ± 0.3 | 2.7 ± 0.2 | 0.5 ± 0.1 | 1.16 ± 0.02 |

## Table 6b. E5 at the alpha that maximises dev pairwise accuracy (from the alpha sweep)

| System | Pairwise (%) | Swap gold slot: flips (%) | Swap random slot: flips (%) | Transplant query's object: flips (%) | Transplant other object: flips (%) |
| --- | --- | --- | --- | --- | --- |
| property slots, round 1 (sigmoid) | 99.9 ± 0.2 | 73.0 ± 3.8 | 1.4 ± 0.8 | 22.5 ± 11.8 | 0.0 ± 0.0 |
| property slots, softmax + detached + bounded | 99.7 ± 0.2 | 99.8 ± 0.0 | 0.0 ± 0.0 | 97.2 ± 2.5 | 0.4 ± 0.5 |
| property slots, gold-routed training | 99.5 ± 0.1 | 100.0 ± 0.0 | 0.0 ± 0.0 | 99.0 ± 0.8 | 0.4 ± 0.3 |
| free slots (paper 1) | 100.0 ± 0.0 | 0.3 ± 0.3 | 0.3 ± 0.3 | 0.0 ± 0.1 | 0.0 ± 0.0 |
| control for sd: shuffled labels | 99.9 ± 0.1 | 0.7 ± 0.1 | 0.9 ± 0.1 | 0.1 ± 0.0 | 0.0 ± 0.0 |
| control for routed: shuffled labels | 100.0 ± 0.0 | 0.2 ± 0.0 | 0.3 ± 0.1 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| sd + subject binding | 99.8 ± 0.1 | 99.8 ± 0.0 | 0.0 ± 0.0 | 44.5 ± 19.4 | 0.2 ± 0.2 |
| routed + subject binding | 99.8 ± 0.0 | 99.8 ± 0.1 | 0.1 ± 0.0 | 22.8 ± 10.3 | 0.1 ± 0.0 |
| control for sd + binding: shuffled labels | 99.9 ± 0.0 | 1.4 ± 0.3 | 1.7 ± 0.2 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| control for routed + binding: shuffled labels | 99.9 ± 0.1 | 0.6 ± 0.0 | 0.9 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |

## Table 10. Alpha sweep (test): at the paper's alpha (best dev NDCG) and at the best dev-pairwise alpha

| System | NDCG@10 | Pairwise (%) | Top-10 false clashes (%) | NDCG@10 at high α | Pairwise at high α (%) | Top-10 false clashes at high α (%) |
| --- | --- | --- | --- | --- | --- | --- |
| property slots, round 1 (sigmoid) | 0.963 ± 0.003 | 97.9 ± 0.1 | 82.5 ± 0.7 | 0.697 ± 0.279 | 99.9 ± 0.2 | 83.7 ± 5.4 |
| property slots, softmax + detached + bounded | 0.899 ± 0.002 | 82.9 ± 6.2 | 89.2 ± 1.3 | 0.132 ± 0.138 | 99.7 ± 0.2 | 99.4 ± 0.1 |
| property slots, gold-routed training | 0.908 ± 0.003 | 87.9 ± 0.3 | 89.4 ± 0.1 | 0.187 ± 0.124 | 99.5 ± 0.1 | 99.5 ± 0.1 |
| free slots (paper 1) | 0.985 ± 0.000 | 98.4 ± 0.2 | 74.8 ± 0.4 | 0.980 ± 0.010 | 100.0 ± 0.0 | 78.2 ± 1.0 |
| control for sd: shuffled labels | 0.975 ± 0.001 | 98.5 ± 0.4 | 76.3 ± 0.2 | 0.966 ± 0.002 | 99.9 ± 0.1 | 79.9 ± 0.4 |
| control for routed: shuffled labels | 0.958 ± 0.001 | 95.7 ± 0.1 | 74.3 ± 0.1 | 0.886 ± 0.007 | 100.0 ± 0.0 | 78.3 ± 0.3 |
| sd + subject binding | 0.905 ± 0.007 | 89.4 ± 0.3 | 89.1 ± 0.2 | 0.038 ± 0.017 | 99.8 ± 0.1 | 99.0 ± 0.3 |
| routed + subject binding | 0.892 ± 0.004 | 80.6 ± 1.0 | 88.0 ± 0.2 | 0.016 ± 0.002 | 99.8 ± 0.0 | 99.0 ± 0.1 |
| control for sd + binding: shuffled labels | 0.951 ± 0.002 | 96.6 ± 0.4 | 78.7 ± 0.1 | 0.777 ± 0.004 | 99.9 ± 0.0 | 79.8 ± 0.4 |
| control for routed + binding: shuffled labels | 0.915 ± 0.006 | 89.8 ± 0.7 | 77.6 ± 0.5 | 0.429 ± 0.021 | 99.9 ± 0.1 | 73.4 ± 0.9 |

## Table 7. E6: other subjects (no subject binding yet)

| System | Other subject clashes >= contradiction (%) |
| --- | --- |
| property slots, round 1 (sigmoid) | 49.3 ± 0.6 |
| property slots, softmax + detached + bounded | 48.4 ± 1.3 |
| property slots, gold-routed training | 48.6 ± 0.6 |
| free slots (paper 1) | 51.6 ± 0.6 |
| control for sd: shuffled labels | 47.6 ± 0.5 |
| control for routed: shuffled labels | 49.2 ± 0.6 |
| sd + subject binding | 39.4 ± 0.5 |
| routed + subject binding | 44.6 ± 1.0 |
| control for sd + binding: shuffled labels | 26.1 ± 0.8 |
| control for routed + binding: shuffled labels | 44.3 ± 0.4 |

## Table 8. By object type (round 1: hub slots took over places and languages)

| System | Group | Queries | E2 top-1 (%) | Gold slot's share (%) | E3 own share (%) | E5 swap flips (%) |
| --- | --- | --- | --- | --- | --- | --- |
| property slots, round 1 (sigmoid) | place | 2806 | 79.4 ± 2.9 | 49.8 ± 1.0 | 59.5 ± 3.7 | 89.1 ± 1.3 |
| property slots, round 1 (sigmoid) | language | 806 | 69.2 ± 12.1 | 52.7 ± 8.3 | 68.4 ± 12.3 | 80.6 ± 13.6 |
| property slots, round 1 (sigmoid) | organisation | 944 | 80.4 ± 0.5 | 56.1 ± 2.5 | 64.4 ± 2.3 | 84.0 ± 1.0 |
| property slots, round 1 (sigmoid) | other | 396 | 95.7 ± 7.4 | 61.5 ± 10.6 | 97.7 ± 1.9 | 95.7 ± 7.1 |
| property slots, softmax + detached + bounded | place | 2806 | 100.0 ± 0.0 | 99.8 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.0 |
| property slots, softmax + detached + bounded | language | 806 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| property slots, softmax + detached + bounded | organisation | 944 | 100.0 ± 0.0 | 99.9 ± 0.1 | 100.0 ± 0.0 | 100.0 ± 0.1 |
| property slots, softmax + detached + bounded | other | 396 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| property slots, gold-routed training | place | 2806 | 99.9 ± 0.0 | 99.9 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| property slots, gold-routed training | language | 806 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| property slots, gold-routed training | organisation | 944 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.2 | 100.0 ± 0.0 |
| property slots, gold-routed training | other | 396 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| control for sd: shuffled labels | place | 2806 | 9.3 ± 6.0 | 7.8 ± 0.7 | 11.1 ± 8.2 | 5.0 ± 0.5 |
| control for sd: shuffled labels | language | 806 | 1.8 ± 2.4 | 5.9 ± 0.8 | 4.6 ± 2.2 | 0.9 ± 0.3 |
| control for sd: shuffled labels | organisation | 944 | 11.8 ± 10.8 | 7.7 ± 1.8 | 9.0 ± 7.8 | 1.9 ± 0.4 |
| control for sd: shuffled labels | other | 396 | 0.0 ± 0.0 | 1.7 ± 0.3 | 0.0 ± 0.0 | 0.1 ± 0.1 |
| control for routed: shuffled labels | place | 2806 | 8.8 ± 5.8 | 7.8 ± 0.7 | 6.3 ± 1.6 | 8.6 ± 0.7 |
| control for routed: shuffled labels | language | 806 | 1.2 ± 0.8 | 6.2 ± 0.5 | 4.0 ± 1.7 | 1.7 ± 0.5 |
| control for routed: shuffled labels | organisation | 944 | 12.2 ± 8.3 | 7.2 ± 0.7 | 5.7 ± 1.2 | 3.7 ± 0.8 |
| control for routed: shuffled labels | other | 396 | 0.0 ± 0.0 | 1.6 ± 0.4 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| sd + subject binding | place | 2806 | 99.9 ± 0.1 | 99.7 ± 0.1 | 99.8 ± 0.1 | 100.0 ± 0.0 |
| sd + subject binding | language | 806 | 99.3 ± 0.3 | 99.1 ± 0.2 | 99.2 ± 0.1 | 99.7 ± 0.2 |
| sd + subject binding | organisation | 944 | 99.6 ± 0.1 | 99.4 ± 0.1 | 99.9 ± 0.2 | 100.0 ± 0.0 |
| sd + subject binding | other | 396 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| routed + subject binding | place | 2806 | 99.9 ± 0.1 | 99.7 ± 0.1 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| routed + subject binding | language | 806 | 99.2 ± 0.1 | 99.0 ± 0.1 | 99.7 ± 0.1 | 99.9 ± 0.2 |
| routed + subject binding | organisation | 944 | 99.4 ± 0.1 | 99.2 ± 0.1 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| routed + subject binding | other | 396 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| control for sd + binding: shuffled labels | place | 2806 | 8.4 ± 3.9 | 7.8 ± 1.3 | 10.0 ± 7.9 | 10.0 ± 2.4 |
| control for sd + binding: shuffled labels | language | 806 | 4.7 ± 1.7 | 6.1 ± 1.2 | 1.9 ± 1.6 | 2.9 ± 1.4 |
| control for sd + binding: shuffled labels | organisation | 944 | 7.3 ± 2.5 | 6.7 ± 1.4 | 7.0 ± 3.8 | 6.0 ± 2.3 |
| control for sd + binding: shuffled labels | other | 396 | 0.0 ± 0.0 | 1.7 ± 0.8 | 0.9 ± 1.6 | 0.2 ± 0.3 |
| control for routed + binding: shuffled labels | place | 2806 | 9.3 ± 5.1 | 7.9 ± 0.7 | 6.7 ± 0.8 | 17.9 ± 2.3 |
| control for routed + binding: shuffled labels | language | 806 | 3.4 ± 1.2 | 6.1 ± 0.7 | 7.4 ± 2.7 | 5.8 ± 1.8 |
| control for routed + binding: shuffled labels | organisation | 944 | 7.5 ± 4.1 | 6.8 ± 1.1 | 5.4 ± 0.2 | 9.2 ± 1.4 |
| control for routed + binding: shuffled labels | other | 396 | 0.0 ± 0.0 | 1.5 ± 0.4 | 1.1 ± 1.1 | 0.5 ± 0.5 |

Slots that absorb most misattributed clashes (seed 0): property slots, round 1 (sigmoid): P19 32%, P495 22%, P103 16%; property slots, softmax + detached + bounded: P495 100%, P30 0%, P27 0%; property slots, gold-routed training: P495 100%, P30 0%, P27 0%; free slots (paper 1): P449 11%, P364 9%, P159 8%; control for sd: shuffled labels: P27 25%, P30 15%, P176 15%; control for routed: shuffled labels: P27 21%, P176 19%, P30 19%; sd + subject binding: P495 47%, P103 40%, P176 7%; routed + subject binding: P103 41%, P495 41%, P176 12%; control for sd + binding: shuffled labels: P30 19%, P103 14%, P27 12%; control for routed + binding: shuffled labels: P27 21%, P30 16%, P103 16%.

## Table 9. Round-1 property model on the round-1 benchmark: all slots, hard, gold slot only

| Scoring | NDCG@10 | Pairwise (%) |
| --- | --- | --- |
| all slots (round 1) | 0.946 ± 0.001 | 98.8 ± 0.1 |
| most committed slot only | 0.578 ± 0.009 | 16.8 ± 4.2 |
| gold relation's slot only (oracle) | 0.714 ± 0.020 | 47.5 ± 6.6 |

## Criteria fixed before round 1 (unchanged)

| Criterion | property slots, round 1 (sigmoid) | property slots, softmax + detached + bounded | property slots, gold-routed training | sd + subject binding | routed + subject binding |
| --- | --- | --- | --- | --- | --- |
| E2 attribution >= 90% | 0.792 (FAIL) | 1.000 (pass) | 1.000 (pass) | 0.997 (pass) | 0.997 (pass) |
| E3 own slot's share of the drop >= 80% | 0.663 (FAIL) | 1.000 (pass) | 1.000 (pass) | 0.998 (pass) | 0.999 (pass) |
| E4 decoding >= 5x chance | 21.465 (pass) | 21.262 (pass) | 21.395 (pass) | 20.764 (pass) | 20.831 (pass) |
| E5 swap flips >= 80%, random slot <= 10% | 0.873 (pass) | 1.000 (pass) | 1.000 (pass) | 0.999 (pass) | 1.000 (pass) |
| pairwise within 3 points of free slots | 0.979 (pass) | 0.829 (FAIL) | 0.879 (FAIL) | 0.894 (FAIL) | 0.806 (FAIL) |
| its shuffled-label control: attribution <= 2x chance | 0.078 (pass) | 0.078 (pass) | 0.075 (pass) | 0.069 (pass) | 0.072 (pass) |

## Explanations (property slots, softmax + detached + bounded, seed 0)

| Query | Contradiction retrieved | Gold | Clash slot (share) | Query value → | Target value → |
| --- | --- | --- | --- | --- | --- |
| Odesza formed in Seattle. | Odesza was founded in Brooklyn. | P740 | P740 (100%) | Seattle | Brooklyn |
| Odesza was started in Brooklyn. | Odesza was founded in Seattle. | P740 | P740 (100%) | Brooklyn | Seattle |
| Adrienne Monnier, a native French. | Adrienne Monnier spoke the language English. | P103 | P103 (100%) | French | English |
| The mother tongue of Adrienne Monnier is English. | Adrienne Monnier spoke the language French. | P103 | P103 (100%) | English | French |
| Masahiko Nishimura, who has a citizenship from Japan. | Masahiko Nishimura, a citizen of Italy. | P27 | P27 (100%) | Japan | Italy |
| Masahiko Nishimura, who holds a citizenship from Italy. | Masahiko Nishimura, a citizen of Japan. | P27 | P27 (100%) | Italy | Japan |
| The language of Uspekhi Fizicheskikh Nauk was Russian. | The language of Uspekhi Fizicheskikh Nauk is Hindi. | P364 | P364 (100%) | Russian | Hindi |
| The original language of Uspekhi Fizicheskikh Nauk is Hindi. | The language of Uspekhi Fizicheskikh Nauk is Russian. | P364 | P364 (100%) | Hindi | Russian |
| Jean-Baptiste Henri Lacordaire spoke the language French. | Jean-Baptiste Henri Lacordaire is a native speaker of English. | P103 | P103 (100%) | French | English |
| Jean-Baptiste Henri Lacordaire, speaker of English. | Jean-Baptiste Henri Lacordaire is a native speaker of French. | P103 | P103 (100%) | English | French |
| The mother tongue of Don Cossacks is Russian. | Don Cossacks is a native speaker of Italian. | P103 | P103 (100%) | Russian | Italian |
| Don Cossacks, a native Italian. | Don Cossacks is a native speaker of Russian. | P103 | P103 (100%) | Italian | Russian |
