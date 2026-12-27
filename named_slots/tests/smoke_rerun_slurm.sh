#!/usr/bin/env bash
# smoke_rerun_slurm.sh - the SLURM mode of rerun_all.py, with a stand-in queue (tests/mock_slurm), on fake data (tiny random models, a fake linker, a fake
# SparseCL; CPU). Old results are set aside; a refused, a cancelled and a failed job; resubmission.
# The numbers mean nothing. In the copy, run_all.sh gets the tiny encoder and very short training.
set -euo pipefail
cd "$(dirname "$0")/.."
T=$PWD/tests/tmp_rerun_slurm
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
cp rerun_all.py full.py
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
unset GPUS; export PATH=$PWD/tests/mock_slurm:$PATH MOCK_Q=$PWD/mock_q ONLY=${ONLY:-core}
# a result of November without its model: must not be reused
mkdir -p kg/runs_cf2/sd_s0/last && echo '{"old": 1, "E5_high_alpha": 1}' > kg/runs_cf2/sd_s0/last/explain.json
sed -i 's#os.path.exists("failed_once")#os.path.exists("cause_fixed")#' sparsecl_repo/train.py     # fails until the cause is fixed
N=$(python -c "import rerun_all as r; print(len(r.selected()))")
if MOCK_REFUSE_AFTER=20 python rerun_all.py run > s1.txt 2>&1; then echo "FAILED: refusal not reported"; exit 1; fi
grep -q "sbatch refused" s1.txt && test -s before_rerun/kg/runs_cf2/sd_s0/last/explain.json && test ! -e kg/runs_cf2/sd_s0
python rerun_all.py run > s2.txt; grep -q "0 of $N tasks already finished, 19 in the queue, $((N-19)) to submit" s2.txt
python rerun_all.py run > s3.txt; grep -q "$N in the queue, 0 to submit" s3.txt
[ "${DRY:-0}" = 1 ] && { echo "dry test passed"; exit 0; }
drain > d1.txt
python rerun_all.py status > s4.txt; grep -q "FAILED   sparsecl_trex2_s1" s4.txt; grep -q "CANCELLED sparsecl_dev_alpha" d1.txt || grep -q "CANCELLED slotify_sparsecl_dev_alpha" d1.txt
touch cause_fixed
python rerun_all.py run > s5.txt; grep -q ", 0 in the queue, 3 to submit" s5.txt
drain > d2.txt
python rerun_all.py status > s6.txt; grep -q "^$N of $N tasks finished" s6.txt
test "$(python -c "import json; print('old' in json.load(open('kg/runs_cf2/sd_s0/last/explain.json')))")" = False
test -s shared_results/results/table_acl.md && test -s shared_results/benchmarks.tar.gz && test -s shared_results/rerun_logs/state.json
echo "slurm smoke test passed"
