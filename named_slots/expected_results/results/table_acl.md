# Additional experiments for the ACL submission

Test splits; mean ± standard deviation over seeds; alpha chosen on dev for every system and gate.

## 1. The entity linker on T-REx

{'linker': 'ReFinED', 'model': 'wikipedia_model', 'entity_set': 'wikipedia', 'texts': 14858, 'with_entity': 14816}

| Measure | dev | test |
| --- | --- | --- |
| queries | 1104 | 2346 |
| query has entity | 99.7% | 99.7% |
| subject found in query | 81.1% | 80.9% |
| subject found in target | 83.4% | 83.3% |
| subject found in both | 79.3% | 79.3% |
| first entity is subject | 37.2% | 38.1% |
| query and target share an entity | 96.7% | 97.0% |
| query and confounder share an entity | 99.4% | 99.6% |
| entities per query | 3.7 | 3.8 |
| other passages sharing an entity | 165.5 | 158.4 |

## 2. T-REx retrieval: predicted against gold entities

| System | Seeds | no binding: NDCG@10 / pairwise (%) | linker, all entities (primary): NDCG@10 / pairwise (%) | linker, any shared entity: NDCG@10 / pairwise (%) | linker, first entity: NDCG@10 / pairwise (%) | linker, gold choice of subject (diagnostic): NDCG@10 / pairwise (%) | gold subject: NDCG@10 / pairwise (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cosine | 1 | 0.630 / 0.0 | 0.616 / 0.0 | 0.616 / 0.0 | 0.561 / 0.6 | 0.631 / 0.1 | 0.631 / 0.0 |
| SparseCL | 3 | 0.779 ± 0.017 / 44.9 ± 2.9 | 0.633 ± 0.000 / 1.0 ± 0.2 | 0.775 ± 0.016 / 48.2 ± 2.6 | 0.707 ± 0.007 / 44.8 ± 1.4 | 0.819 ± 0.006 / 51.4 ± 1.7 | 0.865 ± 0.008 / 64.0 ± 2.2 |
| free slots, trained on T-REx | 3 | 0.983 ± 0.001 / 96.2 ± 0.2 | 0.977 ± 0.000 / 94.3 ± 0.1 | 0.976 ± 0.000 / 94.2 ± 0.0 | 0.881 ± 0.000 / 68.3 ± 0.0 | 0.916 ± 0.001 / 77.5 ± 0.2 | 0.991 ± 0.001 / 97.9 ± 0.3 |
| Slotify SD, trained on T-REx | 3 | 0.927 ± 0.004 / 86.4 ± 2.7 | 0.964 ± 0.003 / 92.2 ± 1.4 | 0.942 ± 0.002 / 88.2 ± 2.1 | 0.872 ± 0.001 / 66.6 ± 0.4 | 0.915 ± 0.000 / 77.3 ± 0.0 | 0.989 ± 0.000 / 97.9 ± 0.1 |
| Slotify R, trained on T-REx | 3 | 0.836 ± 0.004 / 62.0 ± 0.3 | 0.940 ± 0.002 / 88.6 ± 2.1 | 0.871 ± 0.002 / 74.9 ± 4.1 | 0.855 ± 0.003 / 64.7 ± 1.8 | 0.915 ± 0.000 / 77.3 ± 0.1 | 0.988 ± 0.000 / 97.8 ± 0.1 |
| shuffled control (SD), trained on T-REx | 3 | 0.977 ± 0.002 / 95.5 ± 0.8 | 0.973 ± 0.002 / 93.1 ± 0.7 | 0.972 ± 0.001 / 93.7 ± 0.3 | 0.879 ± 0.000 / 67.7 ± 0.1 | 0.915 ± 0.000 / 77.3 ± 0.1 | 0.990 ± 0.001 / 97.8 ± 0.1 |
| free slots, trained on CounterFact | 3 | 0.884 ± 0.007 / 73.8 ± 1.5 | 0.917 ± 0.009 / 80.3 ± 3.7 | 0.896 ± 0.007 / 76.3 ± 4.9 | 0.840 ± 0.003 / 59.2 ± 0.9 | 0.910 ± 0.000 / 77.1 ± 0.1 | 0.981 ± 0.000 / 97.4 ± 0.1 |
| Slotify SD, trained on CounterFact | 3 | 0.733 ± 0.007 / 33.4 ± 0.7 | 0.840 ± 0.003 / 63.9 ± 0.7 | 0.774 ± 0.006 / 47.7 ± 5.0 | 0.805 ± 0.003 / 59.2 ± 4.3 | 0.905 ± 0.001 / 75.2 ± 0.4 | 0.975 ± 0.001 / 95.0 ± 0.3 |
| Slotify R, trained on CounterFact | 3 | 0.711 ± 0.007 / 24.2 ± 2.2 | 0.789 ± 0.005 / 51.9 ± 4.3 | 0.732 ± 0.003 / 29.8 ± 1.4 | 0.795 ± 0.002 / 57.3 ± 3.3 | 0.904 ± 0.001 / 74.7 ± 0.3 | 0.973 ± 0.001 / 94.2 ± 0.4 |
| shuffled control (SD), trained on CounterFact | 3 | 0.902 ± 0.007 / 80.2 ± 1.7 | 0.922 ± 0.006 / 81.3 ± 0.6 | 0.911 ± 0.007 / 77.5 ± 1.7 | 0.841 ± 0.004 / 58.2 ± 1.1 | 0.908 ± 0.001 / 76.6 ± 0.2 | 0.979 ± 0.001 / 96.8 ± 0.4 |
| free slots, trained on T-REx, 128 tokens | 3 | 0.990 ± 0.001 / 98.1 ± 0.2 | 0.983 ± 0.001 / 95.9 ± 0.5 | 0.983 ± 0.000 / 96.0 ± 0.1 | 0.887 ± 0.000 / 69.9 ± 0.1 | 0.923 ± 0.000 / 79.2 ± 0.1 | 0.999 ± 0.000 / 99.8 ± 0.2 |
| Slotify SD, trained on T-REx, 128 tokens | 3 | 0.936 ± 0.006 / 86.4 ± 4.3 | 0.971 ± 0.001 / 93.6 ± 0.9 | 0.951 ± 0.004 / 89.3 ± 1.4 | 0.877 ± 0.002 / 68.0 ± 0.4 | 0.922 ± 0.000 / 79.1 ± 0.1 | 0.996 ± 0.001 / 99.6 ± 0.0 |
| Slotify R, trained on T-REx, 128 tokens | 3 | 0.849 ± 0.004 / 65.1 ± 1.0 | 0.949 ± 0.003 / 91.4 ± 1.2 | 0.884 ± 0.006 / 79.7 ± 1.1 | 0.860 ± 0.003 / 66.1 ± 1.4 | 0.921 ± 0.001 / 79.0 ± 0.3 | 0.996 ± 0.001 / 99.7 ± 0.0 |
| shuffled control (SD), trained on T-REx, 128 tokens | 3 | 0.985 ± 0.002 / 97.0 ± 0.2 | 0.981 ± 0.000 / 95.4 ± 0.3 | 0.980 ± 0.001 / 95.7 ± 0.2 | 0.886 ± 0.000 / 69.5 ± 0.1 | 0.922 ± 0.001 / 79.1 ± 0.2 | 0.997 ± 0.001 / 99.6 ± 0.3 |

## 3. CounterFact: baselines with alpha chosen on dev under the same gate

| System | Seeds | no binding: NDCG@10 / pairwise (%) | gold subject: NDCG@10 / pairwise (%) |
| --- | --- | --- | --- |
| cosine | 1 | 0.589 / 0.0 | 0.630 / 0.0 |
| SparseCL | 3 | 0.883 ± 0.037 / 75.8 ± 7.1 | 0.971 ± 0.015 / 92.4 ± 4.0 |

## 4. CounterFact: the three training choices, removed one at a time

| System | Seeds | Pairwise, no binding (%) | Pairwise, gold binding (%) | E1 argmax (%) | E2 top-1 (%) | E2 gold share (%) | E3 own share (%) | E4 decoding (%) | E5 swap gold / random (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Slotify SD | 3 | 82.9 ± 6.2 | 99.7 ± 0.2 | 99.6 ± 0.1 | 100.0 ± 0.0 | 99.9 ± 0.0 | 100.0 ± 0.0 | 98.9 ± 0.9 | 100.0 ± 0.0 / 0.0 ± 0.0 |
| SD, independent (sigmoid) commitments | 3 | 95.1 ± 0.5 | 100.0 ± 0.0 | 69.7 ± 4.1 | 72.2 ± 2.4 | 41.4 ± 1.8 | 57.6 ± 1.5 | 99.6 ± 0.2 | 83.3 ± 2.1 / 6.2 ± 0.3 |
| SD, clash trains the commitments | 3 | 80.0 ± 0.8 | 99.6 ± 0.4 | 99.6 ± 0.1 | 100.0 ± 0.0 | 99.6 ± 0.0 | 99.4 ± 0.3 | 99.4 ± 0.7 | 100.0 ± 0.0 / 0.1 ± 0.0 |
| SD, unbounded values | 3 | 86.0 ± 5.0 | 99.7 ± 0.2 | 99.5 ± 0.2 | 100.0 ± 0.0 | 99.9 ± 0.0 | 100.0 ± 0.0 | 99.0 ± 0.6 | 100.0 ± 0.0 / 0.0 ± 0.0 |
| Slotify sigma (all three removed) | 3 | 97.9 ± 0.1 | 99.9 ± 0.2 | 86.9 ± 1.2 | 79.2 ± 2.8 | 52.4 ± 2.4 | 66.3 ± 3.2 | 99.8 ± 0.1 | 87.3 ± 3.3 / 4.0 ± 0.3 |

## 5. T-REx: 64 against 128 tokens

| Texts | Mean tokens | Longest | Cut at 64 | Object lost at 64 | Cut at 128 | Object lost at 128 |
| --- | --- | --- | --- | --- | --- | --- |
| counterfact2/train/passages | 11.3 | 25 | 0.0% | 0.0% | 0.0% | 0.0% |
| counterfact2/train/queries | 11.4 | 27 | 0.0% | 0.0% | 0.0% | 0.0% |
| counterfact2/dev/passages | 11.3 | 20 | 0.0% | 0.0% | 0.0% | 0.0% |
| counterfact2/dev/queries | 11.4 | 21 | 0.0% | 0.0% | 0.0% | 0.0% |
| counterfact2/test/passages | 11.6 | 23 | 0.0% | 0.0% | 0.0% | 0.0% |
| counterfact2/test/queries | 11.4 | 24 | 0.0% | 0.0% | 0.0% | 0.0% |
| trex2/train/passages | 37.1 | 114 | 4.5% | 1.3% | 0.0% | 0.0% |
| trex2/train/queries | 34.3 | 267 | 2.3% | 0.5% | 0.1% | 0.0% |
| trex2/dev/passages | 35.6 | 110 | 4.0% | 1.6% | 0.0% | 0.0% |
| trex2/dev/queries | 32.8 | 110 | 2.4% | 0.4% | 0.0% | 0.0% |
| trex2/test/passages | 37.2 | 99 | 4.8% | 1.8% | 0.0% | 0.0% |
| trex2/test/queries | 34.4 | 83 | 3.1% | 0.7% | 0.0% | 0.0% |

| System | Seeds | Pairwise, no binding (%) | Pairwise, gold binding (%) | E1 argmax (%) | E2 top-1 (%) | E2 gold share (%) | E3 own share (%) | E4 decoding (%) | E5 swap gold / random (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| free slots, 64 tokens | 3 | 96.2 ± 0.2 | 97.9 ± 0.3 | 8.4 ± 0.2 | 9.1 ± 1.6 | 7.1 ± 0.1 | 7.8 ± 4.5 | 57.9 ± 0.9 | 1.4 ± 0.4 / 1.3 ± 0.2 |
| free slots, 128 tokens | 3 | 98.1 ± 0.2 | 99.8 ± 0.2 | 7.6 ± 1.4 | 9.4 ± 0.9 | 7.0 ± 0.1 | 7.2 ± 3.5 | 60.9 ± 1.1 | 1.3 ± 0.3 / 1.2 ± 0.3 |
| Slotify SD, 64 tokens | 3 | 86.4 ± 2.7 | 97.9 ± 0.1 | 69.4 ± 0.8 | 72.5 ± 0.3 | 66.6 ± 0.6 | 71.4 ± 2.6 | 54.0 ± 0.5 | 80.2 ± 0.3 / 3.2 ± 0.2 |
| Slotify SD, 128 tokens | 3 | 86.4 ± 4.3 | 99.6 ± 0.0 | 70.2 ± 0.3 | 72.7 ± 0.2 | 67.0 ± 0.6 | 70.4 ± 0.7 | 54.8 ± 0.2 | 82.2 ± 1.0 / 3.6 ± 0.4 |
| Slotify R, 64 tokens | 3 | 62.0 ± 0.3 | 97.8 ± 0.1 | 67.2 ± 0.5 | 70.3 ± 1.0 | 64.8 ± 0.7 | 65.5 ± 1.5 | 54.1 ± 1.2 | 85.8 ± 0.2 / 3.1 ± 0.2 |
| Slotify R, 128 tokens | 3 | 65.1 ± 1.0 | 99.7 ± 0.0 | 67.4 ± 0.4 | 70.5 ± 0.8 | 65.4 ± 0.6 | 67.4 ± 1.0 | 56.4 ± 1.4 | 86.1 ± 0.9 / 2.7 ± 0.5 |
| shuffled control (SD), 64 tokens | 3 | 95.5 ± 0.8 | 97.8 ± 0.1 | 9.9 ± 3.0 | 9.9 ± 2.5 | 7.9 ± 0.8 | 7.5 ± 2.0 | 61.2 ± 4.3 | 2.9 ± 1.0 / 2.3 ± 0.6 |
| shuffled control (SD), 128 tokens | 3 | 97.0 ± 0.2 | 99.6 ± 0.3 | 9.9 ± 3.3 | 10.5 ± 2.9 | 7.9 ± 0.9 | 7.1 ± 0.1 | 62.3 ± 3.7 | 3.5 ± 0.7 / 2.3 ± 0.6 |

