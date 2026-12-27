#!/usr/bin/env bash
# run_extra.sh - every system on all three symmetric benchmarks, with one set of settings, as SLURM
# jobs (or, with LOCAL=1, one after the other here). Run  bash setup.sh  once first. Finished steps
# are skipped, so it can be run again after a failure. It ends with results/extra_tables.md.
#
#   bash run_extra.sh all        everything below
#   bash run_extra.sh moldcast   MOLDCAST 16x8 on vitaminc, counterfact2 and trex2, exactly as in
#                                run_all.sh (same slot head and settings on every benchmark)
#   bash run_extra.sh ip         baseline without the clash form: the same encoder and head with a free
#                                asymmetric inner product of the same size (cr_train.py --score ip)
#   bash run_extra.sh sparsecl   SparseCL trained on each benchmark, normally and query-free
#   bash run_extra.sh nli        an off-the-shelf NLI cross-encoder, reranking the cosine top 100
#   bash run_extra.sh tables     only the tables
#
# Settings: SEEDS (default "0 1 2 3 4"), DATASETS, GPU, CPUS, TIME_TRAIN, TIME_EVAL, LOCAL=1.
# Models: cr/runs_extra/. The runs behind the paper's other tables (cr/runs/) are not touched.
set -euo pipefail
MODE=${1:-}
case "$MODE" in all|moldcast|ip|sparsecl|nli|tables) ;;
  *) sed -n '2,19p' "$0"; exit 1 ;; esac
cd "$(dirname "$0")"
SEEDS=${SEEDS:-"0 1 2 3 4"}
DATASETS=${DATASETS:-"vitaminc counterfact2 trex2"}
BGE=${BGE:-BAAI/bge-base-en-v1.5}
NLI=${NLI:-cross-encoder/nli-deberta-v3-base}
CPUS=${CPUS:-8}
GPU=${GPU:---gpus-per-node=1}
TIME_TRAIN=${TIME_TRAIN:-12:00:00}
TIME_EVAL=${TIME_EVAL:-04:00:00}
TRAIN_EXTRA=${TRAIN_EXTRA:-}                # for the smoke test
SPARSECL_PY=${SPARSECL_PY:-../sparsecl_env/bin/python}
RUNS=runs_extra
declare -A ARM_FLAGS=([cr16]="--score clash" [ip16]="--score ip")
mkdir -p logs/slurm logs/local logs/jobs results/extra data
want() { [ "$MODE" = all ] || [ "$MODE" = "$1" ]; }

SB="sbatch --parsable --nodes=1 --ntasks=1 --cpus-per-task=$CPUS --kill-on-invalid-dep=yes"
ALL=""
submit() {   # name time dependency-ids command -> job id
  local name=$1 time=$2 deps; deps=$(echo $3); shift 3
  local f=logs/jobs/extra_$name.sh
  printf '#!/usr/bin/env bash\nset -euo pipefail\ncd %q\n%s\n' "$PWD" "$*" > "$f"
  if [ "${LOCAL:-0}" = 1 ]; then
    echo "  running $name (log: logs/local/extra_$name.out)" >&2
    if ! bash "$f" > "logs/local/extra_$name.out" 2>&1; then
      echo "  $name FAILED: see logs/local/extra_$name.out; fix it and rerun" >&2
      kill -TERM $$; return 1
    fi
    echo "local-$name"; return 0
  fi
  local dep=""; [ -n "$deps" ] && dep="--dependency=afterok:$(echo $deps | tr ' ' ':')"
  $SB $GPU --time=$time --job-name=extra_$name --output=logs/slurm/%x-%j.out $dep "$f"
}
note() { echo "$1: job $2"; ALL="$ALL $2"; }

# ---------------------------------------------------------------- the benchmarks
if [ "$MODE" != tables ]; then
  B=named_slots/expected_results/benchmarks.tar.gz      # the files behind the paper
  for ds in $DATASETS; do
    [ -f data/${ds}_test_retrieval_gpt4_final.pkl ] && continue
    if [ $ds = vitaminc ]; then echo "data/vitaminc_* missing: run  bash run_all.sh round2  first (it builds them)"; exit 1; fi
    [ -f $B ] || { echo "$B missing"; exit 1; }
    tar xzf $B --wildcards "data/${ds}_*"
    echo "unpacked data/${ds}_*"
  done
fi

# ---------------------------------------------------------------- MOLDCAST and the plain inner product
for ds in $DATASETS; do
  { want moldcast || want ip; } || continue
  DEPS=""
  if [ ! -f results/cos_${ds}_test.json ]; then
    id=$(submit cos_$ds $TIME_EVAL "" "cd cr && python cr_eval.py --dataset $ds --data_dir ../data \
      --split test --cos_model $BGE --out ../results/cos_${ds}_test.json")
    note cos_$ds $id; DEPS="$DEPS $id"
  fi
  for arm in cr16 ip16; do
    { [ $arm = cr16 ] && want moldcast; } || { [ $arm = ip16 ] && want ip; } || continue
    for s in $SEEDS; do
      R=$RUNS/${arm}_${ds}_s$s/last
      [ -f cr/$R/model.pt ] && [ -f cr/$R/eval_${ds}_test_queryfree.json ] && continue
      E="python cr_eval.py --dataset $ds --data_dir ../data --model $R"
      id=$(submit ${arm}_${ds}_s$s $TIME_TRAIN "" "cd cr && { [ -f $R/model.pt ] || python cr_train.py --dataset $ds \
          --data_dir ../data --out ${R%/last} --seed $s --gate_dim 0 --n_slots 16 --value_dim 8 ${ARM_FLAGS[$arm]} \
          --backbone $BGE --cos_model $BGE --grad_ckpt --no_wandb $TRAIN_EXTRA; } \
        && $E --split dev && $E --split test && $E --split dev --query_free && $E --split test --query_free")
      note ${arm}_${ds}_s$s $id; DEPS="$DEPS $id"
    done
  done
  id=$(submit diag_$ds $TIME_EVAL "$DEPS" "python diagnose_ours.py --data data --runs cr/$RUNS --cos_model $BGE \
    --dataset $ds --arms cr16 ip16 --seeds $SEEDS --out results/extra/ours_$ds.json")
  note diag_$ds $id
done

# ---------------------------------------------------------------- SparseCL
scl_test() {   # dataset model seq_len write_path [queryfree] -> SparseCL's test script, dev then test
  local ds=$1 model=$2 len=$3 wp=$4 qf=${5:-}
  local env=""; [ -n "$qf" ] && env="SPARSECL_QUERY_FREE=1"
  echo "for split in dev test; do $env $SPARSECL_PY test_qf.py --dataset_name $ds --split \$split \
    --model_name_or_path $model --cos_model_name bge --write_path test_results/\${split}_$wp --pooler_type avg \
    --metric both_sum --max_seq_length $len; done"
}
if want sparsecl; then
  [ -f sparsecl_repo/test_qf.py ] || { echo "SparseCL is not set up: bash setup.sh"; exit 1; }
  for ds in $DATASETS; do
    len=128; [ $ds = vitaminc ] && len=256
    DEPS=""
    for s in $SEEDS; do
      M=results/$ds-bge-sparsity-s$s
      W=${ds}_bge_sparsity_s$s
      E=results/extra/sparsecl_${ds}_emb_s$s.npz
      [ -f $E ] && [ -f sparsecl_repo/test_results/test_${W}_qf/${ds}_parallel_output ] && continue
      id=$(submit sparsecl_${ds}_s$s $TIME_TRAIN "" "python make_dump_script.py && cd sparsecl_repo \
        && { [ -f $M/config.json ] || $SPARSECL_PY train.py --model_name our_bge \
             --model_name_or_path $BGE --train_file data/${ds}_train_gpt4_final.csv \
             --eval_file data/${ds}_dev_gpt4_final.csv --output_dir $M --gradient_checkpointing True \
             --num_train_epochs 3 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 \
             --gradient_accumulation_steps 1 --learning_rate 2e-5 --max_seq_length $len \
             --pad_to_max_length True --pooler_type avg --overwrite_output_dir --temp 0.02 \
             --loss_type sparsity --dataloader_drop_last True --do_train --do_eval --fp16 --seed $s; } \
        && $(scl_test $ds $M $len $W) && $(scl_test $ds $M $len ${W}_qf qf) \
        && SPARSECL_DUMP=../$E $SPARSECL_PY dump_emb.py --dataset_name $ds --split test --model_name_or_path $M \
           --cos_model_name bge --write_path test_results/extra_dump_${ds}_s$s --pooler_type avg --metric both_sum \
           --max_seq_length $len")
      note sparsecl_${ds}_s$s $id; DEPS="$DEPS $id"
    done
    id=$(submit diag_sparsecl_$ds $TIME_EVAL "$DEPS" "python diagnose_sparsecl.py --data data --dataset $ds --seeds $SEEDS \
      --dumps 'results/extra/sparsecl_${ds}_emb_s{seed}.npz' --out results/extra/sparsecl_$ds.json")
    note diag_sparsecl_$ds $id
  done
fi

# ---------------------------------------------------------------- the NLI cross-encoder
if want nli; then
  for ds in $DATASETS; do
    [ -f results/extra/nli_$ds.json ] && continue
    id=$(submit nli_$ds $TIME_EVAL "" "python nli_baseline.py --data data --dataset $ds --nli $NLI --cos_model $BGE \
      --out results/extra/nli_$ds.json")
    note nli_$ds $id
  done
fi

# ---------------------------------------------------------------- tables
T="python make_table_extra.py --seeds $SEEDS > results/extra_tables.md"
if [ -n "${ALL// /}" ] && [ "${LOCAL:-0}" != 1 ]; then
  printf '#!/usr/bin/env bash\ncd %q\n%s\n' "$PWD" "$T" > logs/jobs/extra_tables.sh
  id=$(sbatch --parsable --time=00:30:00 --job-name=extra_tables --output=logs/slurm/%x-%j.out \
       --dependency=afterany:$(echo $ALL | tr ' ' ':') logs/jobs/extra_tables.sh)
  echo "tables: job $id (results/extra_tables.md when everything has finished)"
else
  bash -c "$T" && echo "results/extra_tables.md written"
fi
