#!/usr/bin/env bash
# tests/smoke_extra.sh - run_extra.sh end to end on fake data: tiny random models, a fake SparseCL and
# a random NLI model (CPU, a few minutes). Checks that everything runs, that a second run has nothing
# left to do, and that the tables fill; the numbers mean nothing. Works in a temporary folder.
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=$PWD
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
mkdir -p "$T/w/cr" && cp ./*.py run_extra.sh "$T/w/" && cp cr/*.py "$T/w/cr/" && cp -r named_slots "$T/ns"
cd "$T/ns"
python tests/make_fake.py "$T/w" > /dev/null
python build_counterfact.py --raw "$T/w/counterfact.json" --out "$T/w/data" --name counterfact2 --min_records 10 \
  --test_frac 0.2 --dev_frac 0.15 > /dev/null
python tests/make_fake_trex.py "$T/raw_lama"
python build_trex.py --raw "$T/raw_lama" --out "$T/w/data" --name trex2 --paraphraser test_stub --min_records 10 \
  --relations_from "$T/w/data/counterfact2_labels.json" > /dev/null
cd "$T/w"
python cr/test_ip.py tiny_bert
mkdir -p sparsecl_repo/results sparsecl_repo/test_results
ln -s ../data sparsecl_repo/data
cat > sparsecl_repo/train.py <<'PY'
import os, sys
o = sys.argv[sys.argv.index("--output_dir") + 1]
os.makedirs(o, exist_ok=True); open(o + "/config.json", "w").write("{}")
PY
cat > sparsecl_repo/test_qf.py <<'PY'
import os, random, sys
arg = lambda k: sys.argv[sys.argv.index(k) + 1]
os.makedirs(arg("--write_path"), exist_ok=True)
x = lambda: "{'NDCG@10': %.4f}" % random.random()
open(f"{arg('--write_path')}/{arg('--dataset_name')}_parallel_output", "w").write(
    f"final alpha 1.5\ncos contradiction retrieval results\n{x()}\nsparsity contradiction retrieval results\n{x()}\n")
PY
# the same stand-in for SparseCL's own test script as in named_slots/tests/smoke_acl.sh
sed -n '/test_contradiction_faiss_final.py <</,/^PY$/p' "$SRC/named_slots/tests/smoke_acl.sh" | sed '1d;$d' \
  > sparsecl_repo/test_contradiction_faiss_final.py
python - <<'PY'
from transformers import AutoTokenizer, BertConfig, BertForSequenceClassification
t = AutoTokenizer.from_pretrained("tiny_bert")
BertForSequenceClassification(BertConfig(vocab_size=len(t), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
    intermediate_size=64, num_labels=3, id2label={0: "contradiction", 1: "entailment", 2: "neutral"},
    label2id={"contradiction": 0, "entailment": 1, "neutral": 2})).save_pretrained("tiny_nli")
t.save_pretrained("tiny_nli")
PY
export LOCAL=1 SEEDS="0 1" DATASETS="counterfact2 trex2" BGE=$PWD/tiny_bert NLI=$PWD/tiny_nli SPARSECL_PY=python \
  TRAIN_EXTRA="--bs 16 --max_steps 4 --max_len 64 --d_model 32"
bash run_extra.sh all
bash run_extra.sh all > second.txt 2>&1
if grep -E "running (cr16|ip16|sparsecl|nli|cos)_" second.txt; then echo "FAILED: finished steps were not skipped"; exit 1; fi
cat results/extra_tables.md
python - <<'PY'
t = open("results/extra_tables.md").read()
for name in ("CounterFact", "T-REx"):
    rows = [l for l in t.split(f"## {name}\n")[1].split("\n## ")[0].splitlines() if l.startswith(("| MOLDCAST", "| SparseCL", "| Plain"))]
    assert len(rows) == 3, name
    for l in rows:
        assert " - |" not in "|".join(l.split("|")[:7]) + "|", l
PY
echo "smoke test passed"
