#!/usr/bin/env bash
# smoke_rerun.sh - rerun_all.py end to end on fake data (tiny random models, a fake linker, a fake
# SparseCL; CPU). Two tasks at a time, one injected failure, then an interruption and a restart.
# The numbers mean nothing. In the copy, run_all.sh gets the tiny encoder and very short training.
set -euo pipefail
cd "$(dirname "$0")/.."
T=$PWD/tests/tmp_rerun
rm -rf "$T" && mkdir -p "$T/w"
cp -r kg tests "$T/w/" 2>/dev/null || true
rm -rf "$T/w/kg/runs"* "$T/w/tests/tmp"*
cp ./*.py ./*.sh round2_results.txt "$T/w/"
mkdir -p "$T/w/results" "$T/w/data/raw" && cp results/*.md "$T/w/results/" && cp data/*_stats.json "$T/w/data/"
cd "$T/w"
python tests/make_fake.py . > /dev/null
mv counterfact.json data/raw/
python tests/make_fake_trex.py data/raw/lama
export BGE=$PWD/tiny_bert TRAIN_EXTRA="--bs 16 --epochs 1 --max_steps 4" RERUN_TEST=1 POLL=0.5 GPUS=0,0
export OMP_NUM_THREADS=1
sed -i "s#^BGE=.*#BGE=$BGE#; s#--grad_ckpt#--grad_ckpt $TRAIN_EXTRA#; s#--clean v2 &&#--clean v2 --min_records 10 --test_frac 0.2 --dev_frac 0.15 \&\&#; \
  s#--relations_from data#--paraphraser test_stub --min_records 10 --relations_from data#" run_all.sh
sed -i 's#"--relations all --clean v1; }#"--relations all --clean v1 --min_records 10 --test_frac 0.2 --dev_frac 0.15; }#' rerun_all.py
mkdir -p refined_env/bin sparsecl_env/bin sparsecl_repo/results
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
printf '#!/usr/bin/env bash\nshift\nexec python fake_linker.py "$@"\n' > refined_env/bin/python
printf '#!/usr/bin/env bash\nexec python "$@"\n' > sparsecl_env/bin/python
chmod +x refined_env/bin/python sparsecl_env/bin/python
ln -s ../data sparsecl_repo/data
cat > sparsecl_repo/train.py <<'PY'
import os, sys
o = sys.argv[sys.argv.index("--output_dir") + 1]
if o.endswith("trex2-bge-sparsity-s1") and not os.path.exists("failed_once"):     # the injected failure
    open("failed_once", "w").close(); sys.exit("injected failure")
os.makedirs(o, exist_ok=True); open(o + "/config.json", "w").write("{}")
PY
cat > sparsecl_repo/test_qf.py <<'PY'
import os, sys
p = sys.argv[sys.argv.index("--write_path") + 1]
name = sys.argv[sys.argv.index("--dataset_name") + 1]
for f in FILES(p, name):
    os.makedirs(os.path.dirname(f), exist_ok=True); open(f, "w").write("final alpha 1.0\n")
PY
sed -n '/test_contradiction_faiss_final.py <</,/^PY$/p' tests/smoke_acl.sh | sed '1d;$d' > sparsecl_repo/test_contradiction_faiss_final.py
sed -i 's#^for f in FILES(p, name):#for f in [f"{p}/{name}_parallel_output"]:#' sparsecl_repo/test_qf.py
# 1. start, interrupt after a while; 2. the same command continues and finishes; 3. nothing is left to do
python rerun_all.py run > run1.txt 2>&1 & P=$!
sleep "${INTERRUPT:-200}"; kill -0 $P || { cat run1.txt; exit 1; }; python rerun_all.py status > status1.txt; kill -TERM $P; wait $P || true
grep -q "stopped; the same command continues" run1.txt
sleep 1; if pgrep -f "$PWD/tiny_bert" > /dev/null; then echo "FAILED: processes survived the interruption"; exit 1; fi
python rerun_all.py run > run2.txt 2>&1 || { tail -30 run2.txt; exit 1; }
grep -q "all experiments finished" run2.txt
grep -q "trying once more" run1.txt run2.txt
python rerun_all.py run > run3.txt 2>&1
if grep -q "  start  " run3.txt; then echo "FAILED: finished tasks were repeated"; exit 1; fi
N=$(python -c "import rerun_all as r; print(len(r.tasks()))")
grep -q "^$N of $N tasks already finished" run3.txt
for f in table_cf2 table_natural_trex2 table_natural_trex3 table_acl entity_gate_cf2 alpha_sweep_cf2 table; do test -s shared_results/results/$f.md; done
test -s shared_results/benchmarks.tar.gz && test -s results_nov2026/table_cf2.md
if find shared_results -name '*.pt' -o -name '*.npz' | grep -q .; then echo "FAILED: large files collected"; exit 1; fi
echo "smoke test passed"
