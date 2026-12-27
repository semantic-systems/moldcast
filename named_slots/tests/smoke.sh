#!/usr/bin/env bash
# smoke.sh - the round-2 pipeline on fake data with a tiny random model: CPU, a few minutes.
# Checks that every script runs and that the table is written; the numbers mean nothing.
set -euo pipefail
cd "$(dirname "$0")/.."
T=tests/tmp
DS=counterfact2
rm -rf $T && mkdir -p $T
python tests/make_fake.py $T
M=$T/tiny_bert
python build_counterfact.py --raw $T/counterfact.json --out $T/data --name $DS --min_records 10 \
  --test_frac 0.2 --dev_frac 0.15
python check_benchmark.py --data $T/data --dataset $DS
python kg/evaluate.py --data $T/data --dataset $DS --cosine_only --cos_model $M --cache_dir $T/cache \
  --out $T/results/cosine_cf2.json
NEW="--commit softmax --value_norm 3 --scale_lr 1e-2"
BIND="--subject_dim 4 --subject_negs 2 --subject_loss 1"
for arm in prop free sd routed shuffled_sd shuffled_routed sd_bound routed_bound shuffled_sd_bound shuffled_routed_bound; do
  case $arm in
    prop) F="--commit_loss 1";; free) F="--commit_loss 0 --floor 0.2";;
    sd) F="--commit_loss 1 $NEW --detach_commit";; routed) F="--commit_loss 1 $NEW --route_gold";;
    shuffled_sd) F="--commit_loss 1 $NEW --detach_commit --shuffle_labels";;
    shuffled_routed) F="--commit_loss 1 $NEW --route_gold --shuffle_labels";;
    sd_bound) F="--commit_loss 1 $NEW $BIND --detach_commit";;
    routed_bound) F="--commit_loss 1 $NEW $BIND --route_gold";;
    shuffled_sd_bound) F="--commit_loss 1 $NEW $BIND --detach_commit --shuffle_labels";;
    shuffled_routed_bound) F="--commit_loss 1 $NEW $BIND --route_gold --shuffle_labels";;
  esac
  R=$T/kg/runs_cf2/${arm}_s0
  python kg/train.py --data $T/data --dataset $DS --out $R --seed 0 --backbone $M --cos_model $M \
    --bs 16 --epochs 1 --max_steps 6 --cache_dir $T/cache $F
  python kg/evaluate.py --data $T/data --dataset $DS --model $R/last --cos_model $M --cache_dir $T/cache \
    --out $R/last/eval.json
  python kg/explain.py --data $T/data --dataset $DS --model $R/last --cos_model $M --cache_dir $T/cache --pairs 2000
done
python kg/alpha_sweep.py --data $T/data --dataset $DS --cos_model $M --cache_dir $T/cache --models $T/kg/runs_cf2/*_s0/last
(cd $T && PYTHONPATH=../.. python ../../kg/alpha_sweep.py --summary --runs kg/runs_cf2 --out results/alpha_sweep_cf2.md > /dev/null)
test -s $T/results/alpha_sweep_cf2.md
python kg/explain.py --data $T/data --dataset $DS --model $T/kg/runs_cf2/routed_bound_s0/last --cos_model $M \
  --cache_dir $T/cache --pairs 2000 > /dev/null
grep -q E5_high_alpha $T/kg/runs_cf2/routed_bound_s0/last/explain.json
python kg/entity_gate.py --data $T/data --dataset $DS --cos_model $M --cache_dir $T/cache --results_dir $T/results \
  --models $T/kg/runs_cf2/sd_s0/last $T/kg/runs_cf2/routed_bound_s0/last $T/kg/runs_cf2/free_s0/last --baselines \
  --sparsecl_dumps "$T/none_{seed}.npz"
python kg/entity_gate.py --summary --runs $T/kg/runs_cf2 --results_dir $T/results --out $T/results/entity_gate_cf2.md > /dev/null
test -s $T/results/entity_gate_cf2.md
# natural text (fake LAMA): build, zero-shot evaluation of a CounterFact model, in-domain training
python tests/make_fake_trex.py $T/raw_lama
python build_trex.py --raw $T/raw_lama --out $T/data --name trex2 --relations_from $T/data/$DS"_labels.json" \
  --paraphraser test_stub --min_records 10 > /dev/null
python check_benchmark.py --data $T/data --dataset trex2 > /dev/null
python kg/evaluate.py --data $T/data --dataset trex2 --cosine_only --cos_model $M --cache_dir $T/cache --out $T/results/cosine_trex2.json > /dev/null
python kg/entity_gate.py --data $T/data --dataset trex2 --cos_model $M --cache_dir $T/cache --results_dir $T/results \
  --baselines --no_sparsecl --tag trex2 > /dev/null
R=$T/kg/runs_cf2/sd_s0/last
python kg/evaluate.py --data $T/data --dataset trex2 --model $R --cos_model $M --cache_dir $T/cache --out $R/eval_trex2.json > /dev/null
python kg/alpha_sweep.py --data $T/data --dataset trex2 --cos_model $M --cache_dir $T/cache --models $R --tag trex2 > /dev/null
python kg/entity_gate.py --data $T/data --dataset trex2 --cos_model $M --cache_dir $T/cache --models $R --tag trex2 --gates none oracle hash4096 > /dev/null
python kg/explain.py --data $T/data --dataset trex2 --model $R --cos_model $M --cache_dir $T/cache --pairs 2000 \
  --eval $R/eval_trex2.json --sweep $R/alpha_sweep_trex2.json --out $R/explain_trex2.json > /dev/null
R2=$T/kg/runs_trex2/sd_s0
python kg/train.py --data $T/data --dataset trex2 --out $R2 --seed 0 --backbone $M --cos_model $M --bs 16 --epochs 1 \
  --max_steps 4 --cache_dir $T/cache --commit_loss 1 $NEW --detach_commit > /dev/null
python kg/evaluate.py --data $T/data --dataset trex2 --model $R2/last --cos_model $M --cache_dir $T/cache --out $R2/last/eval.json > /dev/null
python kg/explain.py --data $T/data --dataset trex2 --model $R2/last --cos_model $M --cache_dir $T/cache --pairs 2000 > /dev/null
(cd $T && PYTHONPATH=../.. python ../../make_table_natural.py --dataset trex2 > /dev/null)
test -s $T/results/table_natural_trex2.md
# annotation: export, fill with random y/n, rescore, clean-subset evaluation
python kg/annotate.py export --data $T/data --dataset trex2 --n 40 --out $T/results/annotation_trex2.csv > /dev/null
python - <<'PY'
import csv, random
p = "tests/tmp/results/annotation_trex2.csv"
rows = list(csv.DictReader(open(p)))
rng = random.Random(0)
for r in rows:
    for c in ("expresses_property", "coherent_edit", "paraphrases_ok"):
        r[c] = "y" if rng.random() < 0.8 else "n"
w = csv.DictWriter(open(p, "w", newline=""), fieldnames=list(rows[0]))
w.writeheader(); w.writerows(rows)
PY
python kg/annotate.py rescore --annotations $T/results/annotation_trex2.csv --second $T/results/annotation_trex2.csv \
  --subset_out $T/results/clean_trex2.txt > /dev/null
SUB=$T/results/clean_trex2.txt
python kg/evaluate.py --data $T/data --dataset trex2 --model $R --cos_model $M --cache_dir $T/cache --subset $SUB \
  --out $R/eval_trex2_clean.json > /dev/null
python kg/entity_gate.py --data $T/data --dataset trex2 --cos_model $M --cache_dir $T/cache --models $R --subset $SUB \
  --tag trex2_clean --gates none oracle > /dev/null
python kg/explain.py --data $T/data --dataset trex2 --model $R --cos_model $M --cache_dir $T/cache --pairs 2000 \
  --subset $SUB --eval $R/eval_trex2.json --sweep $R/alpha_sweep_trex2.json --out $R/explain_trex2_clean.json > /dev/null
(cd $T && PYTHONPATH=../.. python ../../make_table_natural.py --dataset trex2 --variant clean > /dev/null)
test -s $T/results/table_natural_trex2_clean.md
# type-consistent replacements
python build_trex.py --raw $T/raw_lama --out $T/data --name trex3 --typed --relations_from $T/data/$DS"_labels.json" \
  --paraphraser test_stub --min_records 10 > /dev/null
python check_benchmark.py --data $T/data --dataset trex3 > /dev/null
python kg/test_model.py
(cd $T && PYTHONPATH=../.. python ../../make_table_cf2.py --out results/table_cf2.md > /dev/null)
test -s $T/results/table_cf2.md && echo "smoke test passed: $T/results/table_cf2.md"
