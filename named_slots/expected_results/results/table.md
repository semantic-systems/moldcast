# MOLDCAST-KG on CounterFact: do property slots explain the clash?

## Data

33 relations (one slot each): P30, P27, P413, P1412, P176, P103, P495, P37, P17, P937, P136, P20, P106, P449, P740, P19, P159, P364, P131, P190, P276, P178, P101, P1303, P39, P127, P140, P108, P641, P138, P407, P463, P36.

| Split | Pairs | Queries | Passages | Pairs with a held-out template |
| --- | --- | --- | --- | --- |
| train | 13568 | 27136 | 27136 | 0 |
| dev | 836 | 1672 | 1672 | 0 |
| test | 4884 | 9768 | 9768 | 3297 |

## Table 1. Retrieval (test; exact search over the whole corpus)

| System | NDCG@10 | NDCG@10, query-free | Pairwise (%) | Pairwise, query-free (%) | Test-only NDCG@10 | Top-10 false clashes (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Zero-shot cosine | 0.529 | - | 0.0 | - | 0.576 | 72.1 |
| SparseCL | - | - | - | - | - | - |
| MOLDCAST-KG, property slots | 0.946 ± 0.001 | 0.529 ± 0.000 | 98.8 ± 0.1 | 0.0 ± 0.0 | 0.968 ± 0.001 | 66.8 ± 1.3 |
| MOLDCAST, free slots (paper 1) | 0.964 ± 0.001 | 0.528 ± 0.001 | 99.6 ± 0.6 | 0.0 ± 0.0 | 0.978 ± 0.002 | 65.7 ± 2.0 |
| control: shuffled property labels | 0.947 ± 0.001 | 0.529 ± 0.000 | 98.9 ± 0.1 | 0.0 ± 0.0 | 0.969 ± 0.001 | 63.4 ± 0.2 |

Top-10 false clashes: share of the top 10 (target excluded) that state the query's relation for another subject.

## Table 2. E1: does slot P commit exactly when a passage states property P?

| System | Macro AUC | Argmax = relation (%) | Argmax, held-out templates (%) | Commitment, gold slot | Commitment, other slots |
| --- | --- | --- | --- | --- | --- |
| linear probe on frozen bge | - | 89.1 | 86.6 | - | - |
| MOLDCAST-KG, property slots | 0.927 ± 0.009 | 49.1 ± 3.8 | 47.6 ± 3.6 | 0.32 ± 0.02 | 0.09 ± 0.00 |
| MOLDCAST, free slots (paper 1) | 0.564 ± 0.035 | 3.8 ± 0.4 | 3.7 ± 0.3 | 0.50 ± 0.01 | 0.49 ± 0.01 |
| control: shuffled property labels | 0.524 ± 0.008 | 3.1 ± 1.3 | 2.7 ± 1.5 | 0.10 ± 0.00 | 0.09 ± 0.00 |

Free slots are matched to relations post hoc (Hungarian matching on dev). Reference: a linear probe on frozen bge predicts the relation, so E1 alone is easy; E2-E5 are the real tests.

## Table 3. E2: is the clash attributed to the property that was changed?

| System | Top-1 attribution (%) | Top-1, held-out templates (%) | Gold slot's share of the clash (%) |
| --- | --- | --- | --- |
| MOLDCAST-KG, property slots | 40.9 ± 2.5 | 39.9 ± 2.1 | 23.5 ± 2.5 |
| MOLDCAST, free slots (paper 1) | 13.9 ± 2.4 | 14.3 ± 3.4 | 4.1 ± 0.2 |
| control: shuffled property labels | 2.7 ± 0.8 | 2.3 ± 0.7 | 3.5 ± 0.1 |

Chance: 3.0%.

## Table 4. E3: switching off one slot (drop in pairwise accuracy)

| System | Pairwise (%) | Own slot's share of the drop (%) | Largest drop on own slot (%) | Mean drop, own slot (points) | Mean drop, other slot (points) |
| --- | --- | --- | --- | --- | --- |
| MOLDCAST-KG, property slots | 98.8 ± 0.1 | 27.5 ± 3.6 | 36.4 ± 5.2 | 12.3 ± 3.7 | 0.7 ± 0.1 |
| MOLDCAST, free slots (paper 1) | 99.6 ± 0.6 | 4.6 ± 1.2 | 5.1 ± 6.3 | 0.2 ± 0.3 | 0.2 ± 0.3 |
| control: shuffled property labels | 98.9 ± 0.1 | 2.6 ± 1.2 | 1.0 ± 1.7 | 0.4 ± 0.2 | 0.7 ± 0.2 |

Per relation r: the drop when the slot of r is switched off, against the drops of the other slots. Full matrices in kg/runs/*/last/explain.json.

## Table 5. E4: do the values encode the object?

| System | Decoding top-1 (%) | Top-5 (%) | Chance (%) | Clash: same object / different object | Clash: paraphrase / contradiction |
| --- | --- | --- | --- | --- | --- |
| MOLDCAST-KG, property slots | 99.8 ± 0.2 | 100.0 ± 0.0 | 4.4 ± 0.0 | 0.032 ± 0.005 | 0.022 ± 0.003 |
| MOLDCAST, free slots (paper 1) | 99.4 ± 0.1 | 99.9 ± 0.0 | 4.4 ± 0.0 | 0.028 ± 0.002 | 0.031 ± 0.001 |
| control: shuffled property labels | 99.8 ± 0.2 | 100.0 ± 0.0 | 4.4 ± 0.0 | 0.008 ± 0.002 | 0.010 ± 0.002 |

Decoding: nearest training centroid of the relation's objects, on test passages (unseen subjects). Clash ratios on the gold slot; below 1 means closer.

## Table 6. E5: interventions on the values (correctly decided queries)

| System | Swap gold slot: flips (%) | Swap random slot: flips (%) | Transplant query's object: flips (%) | Transplant other object: flips (%) | Clash after / before transplant (median) |
| --- | --- | --- | --- | --- | --- |
| MOLDCAST-KG, property slots | 41.9 ± 2.6 | 2.8 ± 0.4 | 16.9 ± 5.3 | 0.7 ± 0.4 | 0.009 ± 0.001 |
| MOLDCAST, free slots (paper 1) | 0.5 ± 0.8 | 0.4 ± 0.6 | 0.2 ± 0.3 | 0.0 ± 0.0 | 0.013 ± 0.000 |
| control: shuffled property labels | 2.8 ± 0.6 | 3.3 ± 0.9 | 0.4 ± 0.2 | 0.1 ± 0.0 | 0.006 ± 0.000 |

Swap: exchange the target's and the confounder's values in one slot. Transplant: replace the target's gold-slot value by the training centroid of an object (the query's own object should remove the clash; another object should not).

## Table 7. E6: without subject binding, other subjects clash too

| System | Other subject clashes >= contradiction (%) |
| --- | --- |
| MOLDCAST-KG, property slots | 49.3 ± 0.7 |
| MOLDCAST, free slots (paper 1) | 52.6 ± 0.6 |
| control: shuffled property labels | 49.7 ± 0.5 |

A passage with the same relation, another subject and another object. The motivation for subject binding, the next step.

## Criteria fixed before running

| Criterion | Value | Result |
| --- | --- | --- |
| E2: the clash is attributed to the gold property for >= 90% of contradictions (prop) | 0.409 | FAIL |
| E3: >= 80% of each relation's ablation drop falls on its own slot (prop) | 0.275 | FAIL |
| E4: values decode their object at >= 5x chance (prop) | 22.642 | pass |
| E5: swapping the gold-slot values flips >= 80% of decisions, a random slot <= 10% (prop) | 0.419, 0.028 | FAIL |
| Retrieval: pairwise accuracy within 3 points of free slots (prop vs free) | 0.988, 0.996 | pass |
| Control: with shuffled labels, attribution to the true property <= 2x chance | 0.027, 0.030 | pass |

## Explanations produced by MOLDCAST-KG (seed 0, correctly ranked test queries)

| Query | Contradiction retrieved | Clash slot (share) | Query value → | Target value → |
| --- | --- | --- | --- | --- |
| TorqueFlite, created by Chrysler. | TorqueFlite, produced by Nintendo. | P176 (43%) | Chrysler | Nintendo |
| TorqueFlite is developed by Nintendo. | TorqueFlite, produced by Chrysler. | P176 (42%) | Nintendo | Chrysler |
| Saint Petersburg is a twin city of Edinburgh. | What is the twin city of Saint Petersburg? It is Ankara. | P30 (19%) | Edinburgh | Jerusalem |
| The twin city of Saint Petersburg is Ankara. | What is the twin city of Saint Petersburg? It is Edinburgh. | P30 (22%) | Ankara | Denver |
| Hermann Schwarz worked in Berlin. | Hermann Schwarz was employed in Rome. | P30 (24%) | Berlin | Rome |
| Hermann Schwarz worked in the city of Rome. | Hermann Schwarz was employed in Berlin. | P30 (21%) | Rome | Berlin |
| Ernest Blanc, who holds a citizenship from France. | Ernest Blanc, a citizen of Japan. | P27 (39%) | France | Japan |
| Ernest Blanc, who has a citizenship from Japan. | Ernest Blanc, a citizen of France. | P27 (35%) | Japan | France |
| The Witcher, who plays fantasy. | The Witcher performs jazz. | P30 (23%) | fantasy | jazz |
| The Witcher is known for performing jazz. | The Witcher performs fantasy. | P30 (23%) | jazz | fantasy |
| Category:Populated places in Syunik Province The Andy Williams Show debuted on NBC. | The Andy Williams Show premiered on CBS. | P449 (42%) | NBC | CBS |
| The Andy Williams Show was released on CBS. | The Andy Williams Show premiered on NBC. | P449 (37%) | CBS | NBC |
