# Natural text: T-REx sentences (trex2)

| Split | Pairs | Queries | Mean words per sentence | Subject named differently from its label |
| --- | --- | --- | --- | --- |
| train | 3979 | 7958 | 24.6 | 29.3 |
| dev | 552 | 1104 | 23.6 | 28.3 |
| test | 1173 | 2346 | 24.9 | 30.8 |

Relations: P30 (463), P27 (325), P176 (412), P103 (244), P495 (410), P17 (414), P20 (431), P449 (474), P740 (563), P19 (275), P159 (570), P364 (220), P127 (358), P140 (247), P36 (298)

## Retrieval (test; alpha chosen on T-REx dev)

| System | Setting | NDCG@10 | Pairwise (%) | Query-free pairwise (%) | Top-10 false clashes (%) | Entity binding: NDCG@10 | Entity binding: pairwise (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| zero-shot cosine | - | 0.630 | 0.0 | - | 44.4 | 0.631 | 0.0 |
| property slots, sigmoid | zero-shot | 0.818 ± 0.006 | 60.0 ± 5.9 | 15.5 ± 2.3 | 32.6 ± 3.4 | 0.981 ± 0.001 | 97.2 ± 0.3 |
| property slots, softmax + detached + bounded | zero-shot | 0.733 ± 0.007 | 33.4 ± 0.7 | 10.6 ± 0.4 | 40.1 ± 0.4 | 0.975 ± 0.001 | 95.0 ± 0.3 |
| property slots, softmax + detached + bounded | in-domain | 0.927 ± 0.004 | 86.4 ± 2.7 | 15.5 ± 0.5 | 56.4 ± 0.7 | 0.989 ± 0.000 | 97.9 ± 0.1 |
| property slots, gold-routed | zero-shot | 0.711 ± 0.007 | 24.2 ± 2.2 | 7.9 ± 2.0 | 44.1 ± 0.4 | 0.973 ± 0.001 | 94.2 ± 0.4 |
| property slots, gold-routed | in-domain | 0.836 ± 0.004 | 62.0 ± 0.3 | 14.9 ± 1.3 | 56.7 ± 0.5 | 0.988 ± 0.000 | 97.8 ± 0.1 |
| free slots | zero-shot | 0.884 ± 0.007 | 73.8 ± 1.5 | 18.2 ± 3.2 | 27.7 ± 1.7 | 0.981 ± 0.000 | 97.4 ± 0.1 |
| free slots | in-domain | 0.983 ± 0.001 | 96.2 ± 0.2 | 28.7 ± 0.3 | 38.9 ± 0.1 | 0.991 ± 0.001 | 97.9 ± 0.3 |
| control for sd: shuffled labels | zero-shot | 0.902 ± 0.007 | 80.2 ± 1.7 | 20.4 ± 1.0 | 35.8 ± 0.1 | 0.979 ± 0.001 | 96.8 ± 0.4 |
| control for sd: shuffled labels | in-domain | 0.977 ± 0.002 | 95.5 ± 0.8 | 27.7 ± 2.7 | 40.2 ± 0.9 | 0.990 ± 0.001 | 97.8 ± 0.1 |
| control for routed: shuffled labels | zero-shot | 0.905 ± 0.004 | 78.1 ± 1.0 | 19.5 ± 1.4 | 35.4 ± 0.6 | 0.981 ± 0.001 | 97.3 ± 0.0 |

Entity binding: the clash only between texts about the same Wikidata subject.

## Explanations (test)

| System | Setting | E1 argmax = relation (%) | E2 top-1 (%) | E2 gold share (%) | E3 own share (%) | E4 decoding (%) | E4 chance (%) | E5 swap gold / random (%) | E5 at high α: gold / random (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| linear probe on frozen bge | - | 64.2 | - | - | - | - | - | - | - |
| property slots, sigmoid | zero-shot | 38.8 ± 1.8 | 34.5 ± 3.1 | 20.5 ± 0.8 | 21.9 ± 1.2 | 27.7 ± 1.4 | 3.0 ± 0.0 | 44.1 ± 2.7 / 10.9 ± 1.3 | 11.3 ± 1.0 / 0.5 ± 0.2 |
| property slots, softmax + detached + bounded | zero-shot | 48.7 ± 1.1 | 51.0 ± 0.3 | 48.5 ± 0.7 | 55.6 ± 3.0 | 23.6 ± 0.7 | 3.0 ± 0.0 | 72.1 ± 2.1 / 3.4 ± 0.5 | 48.9 ± 0.6 / 2.9 ± 0.5 |
| property slots, softmax + detached + bounded | in-domain | 69.4 ± 0.8 | 72.5 ± 0.3 | 66.6 ± 0.6 | 71.4 ± 2.6 | 54.0 ± 0.5 | 3.0 ± 0.0 | 80.2 ± 0.3 / 3.2 ± 0.2 | 69.3 ± 0.8 / 2.0 ± 0.2 |
| property slots, gold-routed | zero-shot | 48.3 ± 0.8 | 50.1 ± 1.1 | 48.0 ± 1.0 | 55.5 ± 1.2 | 23.8 ± 1.2 | 3.0 ± 0.0 | 73.2 ± 0.5 / 2.5 ± 0.7 | 48.7 ± 1.6 / 3.0 ± 0.2 |
| property slots, gold-routed | in-domain | 67.2 ± 0.5 | 70.3 ± 1.0 | 64.8 ± 0.7 | 65.5 ± 1.5 | 54.1 ± 1.2 | 3.0 ± 0.0 | 85.8 ± 0.2 / 3.1 ± 0.2 | 67.4 ± 1.1 / 1.8 ± 0.4 |
| free slots | zero-shot | 8.3 ± 0.7 | 9.7 ± 0.4 | 6.9 ± 0.1 | 6.7 ± 0.7 | 26.4 ± 0.3 | 3.0 ± 0.0 | 6.6 ± 0.4 / 5.9 ± 0.7 | 0.3 ± 0.1 / 0.3 ± 0.1 |
| free slots | in-domain | 8.4 ± 0.2 | 9.1 ± 1.6 | 7.1 ± 0.1 | 7.8 ± 4.5 | 57.9 ± 0.9 | 3.0 ± 0.0 | 1.4 ± 0.4 / 1.3 ± 0.2 | 0.0 ± 0.0 / 0.0 ± 0.0 |
| control for sd: shuffled labels | zero-shot | 6.6 ± 1.4 | 6.9 ± 1.0 | 6.8 ± 0.2 | 6.8 ± 2.1 | 30.9 ± 1.4 | 3.0 ± 0.0 | 4.4 ± 0.5 / 4.5 ± 0.7 | 0.5 ± 0.3 / 0.2 ± 0.1 |
| control for sd: shuffled labels | in-domain | 9.9 ± 3.0 | 9.9 ± 2.5 | 7.9 ± 0.8 | 7.5 ± 2.0 | 61.2 ± 4.3 | 3.0 ± 0.0 | 2.9 ± 1.0 / 2.3 ± 0.6 | 0.6 ± 0.3 / 0.2 ± 0.1 |
| control for routed: shuffled labels | zero-shot | 6.5 ± 1.6 | 6.2 ± 0.8 | 6.7 ± 0.1 | 6.6 ± 0.9 | 33.8 ± 1.7 | 3.0 ± 0.0 | 4.8 ± 0.9 / 5.1 ± 0.6 | 0.2 ± 0.1 / 0.2 ± 0.1 |

E4 decoding: centroids from T-REx training passages (also for zero-shot models).

