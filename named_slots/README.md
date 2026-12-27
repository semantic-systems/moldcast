# Named slots: one slot per Wikidata property

The second part of the paper (Sections 6 and 7, and the appendix). Each slot of the clash is tied to one
Wikidata property, so that the score says which property two texts disagree about. This folder is
self-contained: run every command from inside it.

## Contents

```
rerun_all.py            every experiment of this part, as SLURM jobs or on this machine's GPUs
run_all.sh, run_acl.sh  the steps behind it (called by rerun_all.py; can also be run one by one)
setup.sh, download.py   one-time setup and downloads

build_counterfact.py    the CounterFact benchmark (subject-disjoint splits, held-out templates)
build_trex.py           the T-REx benchmark (Wikipedia sentences aligned to Wikidata)
check_benchmark.py      automatic checks of both

kg/model.py             slot encoder, exclusive commitments, clash, inner-product form
kg/train.py             training: retrieval loss and property loss
kg/evaluate.py          NDCG@10, pairwise accuracy, query-free control, test-only corpus
kg/explain.py           the tests of the explanations (E1-E6)
kg/entity_gate.py       entity binding with gold entities
kg/link_entities.py     the entity linker (ReFinED)
kg/linked_gate.py       entity binding with the linker's entities
kg/alpha_sweep.py       results over the whole range of alpha
kg/annotate.py          a sheet for checking the T-REx labels by hand, and the results on the clean part

make_table*.py          the tables (CRITERIA in make_table.py: the criteria fixed in advance)
expected_results/       the outputs behind the paper, and benchmarks.tar.gz: the exact benchmark files
tests/                  tests on fake data
```

## Names

| In the paper | In the code |
| --- | --- |
| named slots | arm `sd` ("Slotify SD" in `table_acl.md`) |
| free slots (the control with this folder's slot head) | arm `free` |
| shuffled labels | arm `shuffled_sd` |
| separate sigmoids / clash trains commitments / values of any length | `abl_sigmoid` / `abl_joint` / `abl_unbounded` |
| all three taken back | arm `prop` |
| attribution, ablation, intervention | E2, E3, E5 (E1: commitments, E4: values) |
| CounterFact, T-REx | `counterfact2`, `trex2` |

The other arms and benchmarks (`routed`, `*_bound`, `trex3`, 128 tokens) were further experiments and
are not in the paper. The preliminary benchmark with all 33 properties is `counterfact`.

## Running

```
python rerun_all.py setup      # once, with internet
python rerun_all.py check      # environments, GPUs, data, disk space
python rerun_all.py run        # SLURM: one job per task; otherwise here (inside tmux; GPUS=0,1)
python rerun_all.py status     # progress
```

`ONLY=core python rerun_all.py run` leaves out the experiments that are not in the paper, and the
preliminary benchmark. The same command continues after an interruption. **At its first start,
`run` moves older results in this folder to `before_rerun/`.** SLURM settings: `GPU`, `CPUS`, `MEM`,
`TIME`. To use the exact benchmarks of the paper instead of building them again, unpack them first:

```
tar xzf expected_results/benchmarks.tar.gz
```

## Where the numbers are

| In the paper | File in `expected_results/results/` |
| --- | --- |
| Table 3, CounterFact | `table_cf2.md` (Tables 3, 4 and 6) |
| Table 3, T-REx | `table_natural_trex2.md` |
| Table 4 | `table_acl.md` (Sections 2 and 3); SparseCL on CounterFact without binding: `table_cf2.md` |
| Table 6 | `table_acl.md` (Section 4) |
| Preliminary benchmark (40.9%) | `table.md` |

A new run writes the same files to `results/`.
