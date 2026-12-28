# Named slots: one slot per Wikidata property

The named version of MOLDCAST (Sections 3 and 7 of the paper, and Appendices A, B and D). Each slot of the clash is tied to one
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
| attribution | E2 (top-1) |
| intervention: exchanging the values of target and confounder | E5 (swap) |
| commitments and values tested directly (Appendix D) | E1, E4 |
| entity linker | gate `linked_soft` ("linker, all entities" in `table_acl.md`) |
| CounterFact, T-REx | `counterfact2`, `trex2` |

Some experiments in this folder are not in the paper: the ablation of single slots (E3), the share of
the gold slot, the tests on other subjects beyond the 48.4% in Section 7 (E6), the other linker variants
and the linker results of the other systems, the arms `routed` and `*_bound`, the benchmark `trex3`, and
texts of 128 tokens.

Before the first experiment, we fixed six criteria for the named slots (`CRITERIA` in `make_table.py`).
The paper does not report them, but the scripts still check them. A first model failed two of them on a
preliminary benchmark with all 33 properties (`counterfact`), which led to the current model and
benchmarks.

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
| Table 3, attribution | `table_cf2.md` (its Table 3) and `table_natural_trex2.md` |
| Table 3, retrieval on CounterFact | `table_cf2.md`, `entity_gate_cf2.md` and `table_acl.md` (its Section 3) |
| Table 3, retrieval on T-REx | `table_acl.md` (its Section 2) |
| Table 5 | `table_acl.md` (its Section 4) |
| Section 7, exchanging the values | `table_cf2.md` (its Table 6) and `table_natural_trex2.md` |
| Section 7, entity linker (92.2%) | `table_acl.md` (its Section 2) |
| Section 7, trained on CounterFact, tested on T-REx (51.0%); linear classifier (64.2%) | `table_natural_trex2.md` |
| Not in the paper: preliminary benchmark | `table.md` |

A new run writes the same files to `results/`.
