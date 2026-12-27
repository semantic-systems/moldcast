#!/usr/bin/env bash
# setup.sh - run ONCE, from this folder, on a machine with internet access (e.g. a login node).
#
#   1. downloads: bge-base into the Hugging Face cache, CounterFact into data/raw/counterfact.json
#   2. (unless SPARSECL=0) SparseCL's own environment (sparsecl_env/) and repository
#      (sparsecl_repo/, at the commit of ../setup.sh) with test_qf.py = its test script plus the
#      query-free switch, its data folder linked to ./data
#
# The main environment (the one you run run_all.sh from): Python >= 3.10 with
#   pip install torch transformers datasets numpy scipy
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/raw results

python download.py --out data/raw/counterfact.json

if [ "${SPARSECL:-1}" = 1 ]; then
  ENV=sparsecl_env
  REPO=sparsecl_repo
  SPARSECL_COMMIT=14fcd8bcfeef2603f37b1e805cd3626800430711
  command -v uv >/dev/null || { echo "uv not found (pip install uv), or run with SPARSECL=0"; exit 1; }
  [ -e $ENV ] || [ ! -d ../$ENV ] || ln -s ../$ENV $ENV        # the environment of ../setup.sh, if it exists
  [ -d $ENV ] || uv venv $ENV --python 3.11
  VIRTUAL_ENV=$PWD/$ENV uv pip install "torch==2.1.2" "transformers==4.36.2" "tokenizers==0.15.0" \
    "sentence-transformers==2.2.2" "beir==2.0.0" "faiss-cpu==1.7.4" "numpy==1.25.2" \
    "huggingface-hub==0.20.2" "accelerate==0.21.0" "datasets==2.14.4" "pyarrow==14.0.2" \
    "fsspec==2023.6.0" pandas tqdm scipy scikit-learn
  [ -d $REPO ] || git clone https://github.com/xuhaike/SparseCL $REPO
  git -C $REPO checkout -q $SPARSECL_COMMIT
  [ -e $REPO/data ] || ln -s ../data $REPO/data
  mkdir -p $REPO/results
  $ENV/bin/python - <<'PY'
src = open("sparsecl_repo/test_contradiction_faiss_final.py").read()
anchor = "    query_embeddings=query_embeddings.to(torch.float32).numpy()\n"
assert src.count(anchor) == 1, "SparseCL's test script changed: the query-free patch anchor is not unique"
patch = anchor + ('    if os.environ.get("SPARSECL_QUERY_FREE"):   # added: query-free control\n'
                  '        query_embeddings[:] = query_embeddings.mean(axis=0, keepdims=True)\n'
                  '        print("query-free: every query uses the average query sparse embedding")\n')
open("sparsecl_repo/test_qf.py", "w").write(src.replace(anchor, patch))
print("wrote sparsecl_repo/test_qf.py")
PY
  $ENV/bin/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-base-en-v1.5'); print('cached bge for beir')"
fi
echo "setup done: bash run_all.sh all   (or LOCAL=1 bash run_all.sh all without SLURM)"
