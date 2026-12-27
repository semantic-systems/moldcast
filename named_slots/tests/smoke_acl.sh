#!/usr/bin/env bash
# smoke_acl.sh - run_acl.sh end to end on fake data: tiny random models, a fake linker and a fake
# SparseCL (CPU, a few minutes). Checks that everything runs and fits together; the numbers mean nothing.
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=$PWD
T=$SRC/tests/tmp_acl
rm -rf "$T" && mkdir -p "$T/w"
cp -r kg tests "$T/w/" 2>/dev/null || true
rm -rf "$T/w/kg/runs" "$T/w/tests/tmp"*
cp ./*.py run_acl.sh "$T/w/"
cd "$T/w"
python tests/make_fake.py . > /dev/null
export BGE=$PWD/tiny_bert LOCAL=1 SEEDS="0 1" TRAIN_EXTRA="--bs 16 --epochs 1 --max_steps 6"
python build_counterfact.py --raw counterfact.json --out data --name counterfact2 --min_records 10 --test_frac 0.2 --dev_frac 0.15 > /dev/null
python tests/make_fake_trex.py raw_lama
python build_trex.py --raw raw_lama --out data --name trex2 --relations_from data/counterfact2_labels.json --paraphraser test_stub --min_records 10 > /dev/null
NEW="--commit softmax --value_norm 3 --scale_lr 1e-2"
for spec in "counterfact2 kg/runs_cf2" "trex2 kg/runs_trex2"; do
  set -- $spec
  for s in 0 1; do for arm in sd free; do
    F="--commit_loss 1 $NEW --detach_commit"; [ $arm = free ] && F="--commit_loss 0 --floor 0.2"
    python kg/train.py --data data --dataset $1 --out $2/${arm}_s$s --seed $s --backbone $BGE --cos_model $BGE $TRAIN_EXTRA $F > /dev/null
    python kg/evaluate.py --data data --dataset $1 --model $2/${arm}_s$s/last --cos_model $BGE --out $2/${arm}_s$s/last/eval.json > /dev/null
  done; done
done
# a linker that finds the subject in 80% of the texts, and SparseCL with random embeddings
mkdir -p refined_env/bin sparsecl_repo/results
cat > fake_linker.py <<'PY'
import json, random, sys
a = sys.argv
texts, out = json.load(open(a[a.index("--texts") + 1])), a[a.index("--out") + 1]
lab, r = json.load(open("data/trex2_labels.json")), random.Random(0)
L = {}
for i in texts:
    x = (lab["queries"].get(i) or lab["passages"].get(i))
    L[i] = ([[x["subject"], "s", 0, 0.9]] if r.random() < 0.8 else []) + ([[x["object"], "o", 9, 0.8]] if r.random() < 0.8 else [])
json.dump(dict(meta=dict(linker="fake"), links=L), open(out, "w"))
PY
printf '#!/usr/bin/env bash\nshift\nexec python fake_linker.py "$@"\n' > refined_env/bin/python && chmod +x refined_env/bin/python
ln -s ../data sparsecl_repo/data
touch sparsecl_repo/test_qf.py
cat > sparsecl_repo/train.py <<'PY'
import os, sys
o = sys.argv[sys.argv.index("--output_dir") + 1]
os.makedirs(o, exist_ok=True); open(o + "/config.json", "w").write("{}")
PY
cat > sparsecl_repo/test_contradiction_faiss_final.py <<'PY'
import math, os, pickle, sys
import numpy as np
arg = lambda k: sys.argv[sys.argv.index(k) + 1]
if True:
    corpus, queries = {}, {}
    for s in ("train", "dev", "test"):
        with open(f"data/{arg('--dataset_name')}_{s}_retrieval_gpt4_final.pkl", "rb") as f:
            corpus.update(pickle.load(f)); q = pickle.load(f)
            if s == arg("--split"):
                queries = q
    r = np.random.default_rng(0)
    passage_id = list(corpus)
    input_embeddings, cos_input_embeddings = r.normal(size=(len(corpus), 16)), r.normal(size=(len(corpus), 16))
    query_embeddings, cos_query_embeddings = r.normal(size=(len(queries), 16)), r.normal(size=(len(queries), 16))
    sqrt_dim=math.sqrt(input_embeddings.shape[1])
PY
SPARSECL_PY=python bash run_acl.sh all
SPARSECL_PY=python bash run_acl.sh all | tee second_run.txt       # a second run must have nothing left to do
if grep -q ": job" second_run.txt; then echo "FAILED: finished steps were not skipped"; exit 1; fi
bash run_acl.sh collect
test -s shared_results/results/table_acl.md
if find shared_results -name '*.pt' -o -name '*.npz' -o -name '*_labels.json' | grep -q .; then echo "FAILED: large files collected"; exit 1; fi
python tests/test_linked_gate.py
echo "smoke test passed: $T/w/results/table_acl.md"
