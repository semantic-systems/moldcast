# Natural text: T-REx sentences (trex3)

| Split | Pairs | Queries | Mean words per sentence | Subject named differently from its label |
| --- | --- | --- | --- | --- |
| train | 4247 | 8494 | 24.6 | 28.6 |
| dev | 603 | 1206 | 23.6 | 27.9 |
| test | 1194 | 2388 | 24.8 | 30.7 |

Relations: P30 (450), P27 (354), P176 (403), P103 (318), P495 (450), P17 (464), P20 (438), P449 (490), P740 (569), P19 (288), P159 (591), P364 (283), P127 (369), P140 (258), P36 (319)

## Retrieval (test; alpha chosen on T-REx dev)

| System | Setting | NDCG@10 | Pairwise (%) | Query-free pairwise (%) | Top-10 false clashes (%) | Entity binding: NDCG@10 | Entity binding: pairwise (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| zero-shot cosine | - | 0.630 | 0.1 | - | 43.3 | 0.631 | 0.1 |
| property slots, sigmoid | zero-shot | 0.835 ± 0.002 | 60.2 ± 3.8 | 16.4 ± 2.3 | 33.5 ± 1.8 | 0.982 ± 0.001 | 97.9 ± 0.1 |
| property slots, softmax + detached + bounded | zero-shot | 0.741 ± 0.005 | 35.5 ± 1.9 | 9.8 ± 0.5 | 38.8 ± 0.7 | 0.977 ± 0.001 | 95.5 ± 0.3 |
| property slots, softmax + detached + bounded | in-domain | 0.929 ± 0.003 | 82.8 ± 1.1 | 15.6 ± 0.5 | 55.4 ± 0.3 | 0.989 ± 0.001 | 98.0 ± 0.0 |
| property slots, gold-routed | zero-shot | 0.714 ± 0.001 | 24.9 ± 0.6 | 7.3 ± 1.3 | 42.3 ± 0.4 | 0.977 ± 0.001 | 94.9 ± 0.5 |
| property slots, gold-routed | in-domain | 0.845 ± 0.006 | 65.5 ± 1.0 | 12.9 ± 1.7 | 57.2 ± 0.9 | 0.989 ± 0.001 | 98.2 ± 0.1 |
| free slots | zero-shot | 0.895 ± 0.008 | 76.8 ± 1.4 | 17.0 ± 0.6 | 27.8 ± 1.7 | 0.983 ± 0.001 | 98.2 ± 0.3 |
| free slots | in-domain | 0.982 ± 0.001 | 96.6 ± 0.4 | 29.2 ± 0.3 | 37.9 ± 0.4 | 0.993 ± 0.001 | 98.4 ± 0.1 |
| control for sd: shuffled labels | zero-shot | 0.909 ± 0.009 | 79.6 ± 4.1 | 21.0 ± 0.4 | 35.7 ± 1.8 | 0.982 ± 0.001 | 97.7 ± 0.4 |
| control for sd: shuffled labels | in-domain | 0.979 ± 0.001 | 96.0 ± 0.4 | 28.0 ± 1.8 | 39.2 ± 0.3 | 0.992 ± 0.000 | 98.1 ± 0.2 |
| control for routed: shuffled labels | zero-shot | 0.909 ± 0.004 | 79.7 ± 0.8 | 19.7 ± 1.5 | 34.3 ± 0.2 | 0.983 ± 0.000 | 97.9 ± 0.1 |

Entity binding: the clash only between texts about the same Wikidata subject.

## Explanations (test)

| System | Setting | E1 argmax = relation (%) | E2 top-1 (%) | E2 gold share (%) | E3 own share (%) | E4 decoding (%) | E4 chance (%) | E5 swap gold / random (%) | E5 at high α: gold / random (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| linear probe on frozen bge | - | 62.9 | - | - | - | - | - | - | - |
| property slots, sigmoid | zero-shot | 37.5 ± 1.7 | 33.4 ± 1.9 | 20.3 ± 0.9 | 23.4 ± 1.3 | 28.9 ± 0.3 | 2.7 ± 0.0 | 46.6 ± 2.1 / 11.0 ± 1.9 | 11.4 ± 1.8 / 0.7 ± 0.1 |
| property slots, softmax + detached + bounded | zero-shot | 47.2 ± 1.5 | 48.7 ± 0.9 | 46.5 ± 1.0 | 54.9 ± 2.3 | 25.0 ± 0.7 | 2.7 ± 0.0 | 69.6 ± 2.3 / 3.1 ± 0.6 | 46.9 ± 1.8 / 3.0 ± 0.2 |
| property slots, softmax + detached + bounded | in-domain | 70.4 ± 0.8 | 72.2 ± 1.2 | 66.4 ± 0.7 | 71.2 ± 0.4 | 55.0 ± 2.4 | 2.7 ± 0.0 | 82.0 ± 0.6 / 3.5 ± 0.4 | 70.3 ± 1.7 / 1.8 ± 0.3 |
| property slots, gold-routed | zero-shot | 46.4 ± 1.0 | 48.3 ± 0.7 | 46.0 ± 1.0 | 57.9 ± 1.3 | 24.3 ± 1.2 | 2.7 ± 0.0 | 74.6 ± 1.0 / 1.7 ± 0.1 | 47.1 ± 1.0 / 3.1 ± 0.7 |
| property slots, gold-routed | in-domain | 68.0 ± 1.3 | 70.5 ± 0.9 | 65.0 ± 1.0 | 67.9 ± 1.2 | 56.2 ± 1.9 | 2.7 ± 0.0 | 84.7 ± 0.8 / 3.0 ± 0.6 | 68.0 ± 1.3 / 1.7 ± 0.2 |
| free slots | zero-shot | 8.1 ± 1.3 | 9.5 ± 0.3 | 6.9 ± 0.1 | 6.8 ± 0.8 | 27.0 ± 0.5 | 2.7 ± 0.0 | 6.1 ± 0.4 / 5.1 ± 0.3 | 0.1 ± 0.0 / 0.2 ± 0.1 |
| free slots | in-domain | 7.9 ± 0.4 | 9.2 ± 0.5 | 7.0 ± 0.0 | 6.5 ± 2.4 | 57.5 ± 0.6 | 2.7 ± 0.0 | 1.4 ± 0.3 / 1.3 ± 0.1 | 0.0 ± 0.0 / 0.1 ± 0.0 |
| control for sd: shuffled labels | zero-shot | 6.2 ± 1.1 | 5.8 ± 1.8 | 6.6 ± 0.3 | 5.9 ± 1.0 | 31.3 ± 0.9 | 2.7 ± 0.0 | 4.3 ± 0.7 / 5.4 ± 1.0 | 0.2 ± 0.1 / 0.4 ± 0.1 |
| control for sd: shuffled labels | in-domain | 8.7 ± 0.4 | 8.9 ± 1.1 | 7.3 ± 0.4 | 7.5 ± 1.8 | 60.8 ± 3.3 | 2.7 ± 0.0 | 3.1 ± 0.0 / 2.3 ± 0.1 | 0.1 ± 0.0 / 0.2 ± 0.1 |
| control for routed: shuffled labels | zero-shot | 6.3 ± 1.5 | 6.0 ± 1.5 | 6.7 ± 0.2 | 5.2 ± 0.4 | 35.4 ± 1.4 | 2.7 ± 0.0 | 4.3 ± 0.3 / 4.5 ± 0.4 | 0.2 ± 0.1 / 0.3 ± 0.1 |

E4 decoding: centroids from T-REx training passages (also for zero-shot models).

