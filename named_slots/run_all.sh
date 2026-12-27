#!/usr/bin/env bash
# run_all.sh - round 2 of the CounterFact study, as SLURM jobs with dependencies (or, with LOCAL=1,
# one after the other on this machine). Run  bash setup.sh  once first. Finished steps are skipped,
# so a mode can be rerun safely after a failure. Every mode ends with results/table_cf2.md.
#
#   bash run_all.sh all        everything below, then the table
#   bash run_all.sh ours       build + check the round-2 benchmark (counterfact2: functional relations,
#                              cleaner queries); zero-shot cosine (+ bge probe); six arms x 3 seeds:
#                              train, evaluate (normal, query-free, hard, oracle), explain (E1-E6)
#   bash run_all.sh sparsecl   SparseCL trained on counterfact2 with its own code (3 seeds)
#   bash run_all.sh diag1      the gold-slot-only (oracle) and hard diagnostics of the round-1 prop
#                              models, on the round-1 benchmark (no retraining)
#   bash run_all.sh sweep      after round 2, no training: the alpha sweep of every round-2 model
#                              (results/alpha_sweep_cf2.md and .png), and explain.py rerun for the
#                              bounded-value arms (E5 transplants with centroids rescaled to the value
#                              length), then the table
#   bash run_all.sh bound      round 3: subject binding. Four arms x 3 seeds (sd_bound, routed_bound and
#                              their shuffled controls): train, evaluate, alpha sweep, explain; then
#                              the sweep summary over all round-2 and round-3 models and the table
#   bash run_all.sh entity     no training: subject binding with entity IDs. The clash only between texts
#                              about the same entity (oracle subject, and hashed into 16/256/4096
#                              buckets), alpha swept, for every round-2/3 model; cosine, cosine +
#                              subject filter, and SparseCL with the same gate; plus everything of
#                              "sweep" (re-sweep on the fine grid, E5 at the high alpha). Output:
#                              results/entity_gate_cf2.md, results/alpha_sweep_cf2.md, table_cf2.md
#   bash run_all.sh natural    natural text: builds the T-REx benchmark (Wikipedia sentences; needs
#                              python download.py --lama  once, with internet), evaluates the CounterFact
#                              models on it zero-shot, trains sd / routed / free / shuffled_sd on its
#                              training split (3 seeds), with alpha sweep, entity binding (Wikidata
#                              subject IDs) and explanations; results/table_natural.md
#                              NT=trex3 bash run_all.sh natural: the same with type-consistent
#                              replacements (a mention is replaced by one of the same surface shape)
#   bash run_all.sh clean      after annotating (python kg/annotate.py export / rescore): every T-REx
#                              model rescored on the clean subset results/clean_$NT.txt
#                              -> results/table_natural_${NT}_clean.md
#   bash run_all.sh tables     only rebuild results/table_cf2.md (and table_natural.md)
#
# Arms:  prop             round 1's property slots (sigmoid commitments, BCE), on the new data
#        free             free slots as in paper 1 (no property loss, commitment floor)
#        sd               softmax (exclusive) commitments, detached from the clash, bounded values
#        routed           as sd, but in training the clash uses the gold relation's slot only
#        shuffled_sd      control for sd: shuffled relation labels
#        shuffled_routed  control for routed: shuffled relation labels
#
# Settings (environment variables): CPUS, GPU (sbatch GPU option, e.g. "--gpus-per-node=1
# --partition=gpu"), TIME_TRAIN, TIME_EVAL, LOCAL=1, SEEDS ("0 1 2"), VALUE_DIM (8).
# Logs: logs/slurm/ (SLURM) or logs/local/ (LOCAL=1); job scripts: logs/jobs/.
set -euo pipefail
MODE=${1:-}
case "$MODE" in all|ours|sparsecl|diag1|sweep|bound|entity|natural|clean|tables) ;;
  *) echo "usage: bash run_all.sh all|ours|sparsecl|diag1|sweep|bound|entity|natural|clean|tables"; exit 1 ;; esac
cd "$(dirname "$0")"
SEEDS=${SEEDS:-"0 1 2"}
BGE=BAAI/bge-base-en-v1.5
DS=counterfact2
RUNS=kg/runs_cf2
NEW="--commit softmax --value_norm 3 --scale_lr 1e-2"
BIND="--subject_dim ${SUBJECT_DIM:-16} --subject_negs ${SUBJECT_NEGS:-2} --subject_loss 1"
CPUS=${CPUS:-8}
GPU=${GPU:---gpus-per-node=1}
TIME_TRAIN=${TIME_TRAIN:-12:00:00}
TIME_EVAL=${TIME_EVAL:-04:00:00}
VALUE_DIM=${VALUE_DIM:-8}
declare -A ARM_FLAGS=([prop]="--commit_loss 1" [free]="--commit_loss 0 --floor 0.2"
  [sd]="--commit_loss 1 $NEW --detach_commit" [routed]="--commit_loss 1 $NEW --route_gold"
  [shuffled_sd]="--commit_loss 1 $NEW --detach_commit --shuffle_labels"
  [shuffled_routed]="--commit_loss 1 $NEW --route_gold --shuffle_labels"
  [sd_bound]="--commit_loss 1 $NEW $BIND --detach_commit" [routed_bound]="--commit_loss 1 $NEW $BIND --route_gold"
  [shuffled_sd_bound]="--commit_loss 1 $NEW $BIND --detach_commit --shuffle_labels"
  [shuffled_routed_bound]="--commit_loss 1 $NEW $BIND --route_gold --shuffle_labels")
BOUND_ARMS="sd_bound routed_bound shuffled_sd_bound shuffled_routed_bound"
ARMS=${ARMS:-"prop free sd routed shuffled_sd shuffled_routed"}
mkdir -p logs/slurm logs/local logs/jobs results

if [ "$MODE" != tables ] && [ "$MODE" != diag1 ] && [ "$MODE" != sweep ] && [ "$MODE" != bound ] && [ "$MODE" != entity ] && [ "$MODE" != natural ] && [ "$MODE" != clean ]; then
  [ -f data/raw/counterfact.json ] || { echo "data/raw/counterfact.json missing: run  bash setup.sh  first"; exit 1; }
fi
if [ "$MODE" = all ] || [ "$MODE" = sparsecl ]; then
  [ -x sparsecl_env/bin/python ] && [ -f sparsecl_repo/test_qf.py ] || {
    echo "SparseCL is not set up: run  bash setup.sh  (or use  bash run_all.sh ours)"; exit 1; }
fi

SB="sbatch --parsable --nodes=1 --ntasks=1 --cpus-per-task=$CPUS --kill-on-invalid-dep=yes"
ALL=""
submit() {   # name time dependency-ids command -> job id; the command is written to logs/jobs/
  local name=$1 time=$2 deps=$3; shift 3
  local f=logs/jobs/$name.sh
  printf '#!/usr/bin/env bash\nset -euo pipefail\ncd %q\n%s\n' "$PWD" "$*" > "$f"
  if [ "${LOCAL:-0}" = 1 ]; then
    echo "  running $name (log: logs/local/$name.out)" >&2
    if ! bash "$f" > "logs/local/$name.out" 2>&1; then
      echo "  $name FAILED: see logs/local/$name.out; fix it and rerun (finished steps are skipped)" >&2
      kill -TERM $$
      return 1
    fi
    echo "local-$name"
    return 0
  fi
  local dep=""
  deps=$(echo $deps)
  [ -n "$deps" ] && dep="--dependency=afterok:$(echo $deps | tr ' ' ':')"
  $SB $GPU --time=$time --job-name=$name --output=logs/slurm/%x-%j.out $dep "$f"
}

# ---------------------------------------------------------------- the benchmark
BUILD=""
if [ "$MODE" != tables ] && [ "$MODE" != diag1 ] && [ "$MODE" != sweep ] && [ "$MODE" != bound ] && [ "$MODE" != entity ] && [ "$MODE" != natural ] && [ "$MODE" != clean ] && [ ! -f data/${DS}_labels.json ]; then
  BUILD=$(submit build_$DS $TIME_EVAL "" "python build_counterfact.py --raw data/raw/counterfact.json --out data \
    --name $DS --relations functional --clean v2 && python check_benchmark.py --data data --dataset $DS")
  echo "build_$DS: job $BUILD"; ALL="$ALL $BUILD"
fi

# ---------------------------------------------------------------- ours
if [ "$MODE" = all ] || [ "$MODE" = ours ]; then
  if [ ! -f results/cosine_cf2.json ]; then
    id=$(submit cosine_cf2 $TIME_EVAL "$BUILD" "python kg/evaluate.py --data data --dataset $DS --cosine_only \
      --cos_model $BGE --out results/cosine_cf2.json")
    echo "cosine_cf2: job $id"; ALL="$ALL $id"
  fi
  for arm in $ARMS; do
    for s in $SEEDS; do
      name=${arm}_s$s
      R=$RUNS/$name/last
      [ -f $R/explain.json ] && continue
      id=$(submit cf2_$name $TIME_TRAIN "$BUILD" "{ [ -f $R/model.pt ] || python kg/train.py --data data \
          --dataset $DS --out $RUNS/$name --seed $s --backbone $BGE --cos_model $BGE --value_dim $VALUE_DIM \
          --grad_ckpt ${ARM_FLAGS[$arm]}; } \
        && { [ -f $R/eval.json ] || python kg/evaluate.py --data data --dataset $DS --model $R --cos_model $BGE \
          --out $R/eval.json; } \
        && python kg/explain.py --data data --dataset $DS --model $R --cos_model $BGE --seed $s")
      echo "cf2_$name: job $id"; ALL="$ALL $id"
    done
  done
fi

# ---------------------------------------------------------------- SparseCL
scl_test() {   # model write_path [queryfree] -> SparseCL's test script, dev then test
  local model=$1 wp=$2 qf=${3:-}
  local env=""; [ -n "$qf" ] && env="SPARSECL_QUERY_FREE=1"
  echo "for split in dev test; do $env ../sparsecl_env/bin/python test_qf.py --dataset_name $DS \
    --split \$split --model_name_or_path $model --cos_model_name bge \
    --write_path test_results/\${split}_$wp --pooler_type avg --metric both_sum --max_seq_length 128; done"
}
if [ "$MODE" = all ] || [ "$MODE" = sparsecl ]; then
  DEPS=""
  for s in $SEEDS; do
    M=results/$DS-bge-sparsity-s$s
    [ -f results/sparsecl_cf2_emb_s$s.npz ] && continue
    id=$(submit sparsecl_cf2_s$s $TIME_TRAIN "$BUILD" "cd sparsecl_repo \
      && { [ -f $M/config.json ] || ../sparsecl_env/bin/python train.py --model_name our_bge \
           --model_name_or_path $BGE --train_file data/${DS}_train_gpt4_final.csv \
           --eval_file data/${DS}_dev_gpt4_final.csv --output_dir $M --gradient_checkpointing True \
           --num_train_epochs 3 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 \
           --gradient_accumulation_steps 1 --learning_rate 2e-5 --max_seq_length 128 \
           --pad_to_max_length True --pooler_type avg --overwrite_output_dir --temp 0.02 \
           --loss_type sparsity --dataloader_drop_last True --do_train --do_eval --fp16 --seed $s; } \
      && $(scl_test $M ${DS}_bge_sparsity_s$s) \
      && $(scl_test $M ${DS}_bge_sparsity_s${s}_qf qf) \
      && cd .. && python make_dump_script.py && cd sparsecl_repo \
      && SPARSECL_DUMP=../results/sparsecl_cf2_emb_s$s.npz ../sparsecl_env/bin/python dump_emb.py \
         --dataset_name $DS --split test --model_name_or_path $M --cos_model_name bge \
         --write_path test_results/cf2_dump_s$s --pooler_type avg --metric both_sum --max_seq_length 128")
    echo "sparsecl_cf2_s$s: job $id"; ALL="$ALL $id"; DEPS="$DEPS $id"
  done
  if [ ! -f results/diagnose_sparsecl_cf2.json ]; then
    id=$(submit diag_sparsecl_cf2 $TIME_EVAL "$DEPS" "python diagnose_sparsecl.py --data data --dataset $DS \
      --seeds $SEEDS --dumps 'results/sparsecl_cf2_emb_s{seed}.npz' --out results/diagnose_sparsecl_cf2.json")
    echo "diag_sparsecl_cf2: job $id"; ALL="$ALL $id"
  fi
fi

# ---------------------------------------------------------------- round-1 models: oracle / hard
if [ "$MODE" = all ] || [ "$MODE" = diag1 ]; then
  for s in $SEEDS; do
    R=kg/runs/prop_s$s/last
    if [ -f $R/model.pt ] && [ -f data/counterfact_labels.json ] && [ ! -f $R/eval_diag.json ]; then
      id=$(submit diag1_prop_s$s $TIME_EVAL "" "python kg/evaluate.py --data data --dataset counterfact \
        --model $R --cos_model $BGE --variants hard,oracle --out $R/eval_diag.json")
      echo "diag1_prop_s$s: job $id"; ALL="$ALL $id"
    fi
  done
fi

# ---------------------------------------------------------------- alpha sweep + E5 rerun (no training)
if [ "$MODE" = sweep ] || [ "$MODE" = entity ]; then
  ls $RUNS/*_s*/last/model.pt >/dev/null 2>&1 || { echo "no round-2 models in $RUNS: run  bash run_all.sh all  first"; exit 1; }
  id=$(submit sweep_cf2 $TIME_EVAL "" "python kg/alpha_sweep.py --data data --dataset $DS --cos_model $BGE \
    --models $RUNS/*_s*/last && python kg/alpha_sweep.py --summary --runs $RUNS --out results/alpha_sweep_cf2.md")
  echo "sweep_cf2: job $id"; ALL="$ALL $id"
  SWEEP=$id
  for arm in $ARMS $BOUND_ARMS; do
    for s in $SEEDS; do
      R=$RUNS/${arm}_s$s/last
      [ -f $R/model.pt ] || continue
      grep -q '"E5_high_alpha"' $R/explain.json 2>/dev/null && continue
      id=$(submit explain3_${arm}_s$s $TIME_EVAL "$SWEEP" "python kg/explain.py --data data --dataset $DS --model $R \
        --cos_model $BGE --seed $s")
      echo "explain3_${arm}_s$s: job $id"; ALL="$ALL $id"
    done
  done
fi

# ---------------------------------------------------------------- entity-ID gate (no training)
if [ "$MODE" = entity ]; then
  DEPS=""
  for arm in $ARMS $BOUND_ARMS; do
    MODELS=""
    for s in $SEEDS; do
      R=$RUNS/${arm}_s$s/last
      [ -f $R/model.pt ] && [ ! -f $R/entity_gate.json ] && MODELS="$MODELS $R"
    done
    [ -z "$MODELS" ] && continue
    id=$(submit entity_$arm $TIME_EVAL "" "python kg/entity_gate.py --data data --dataset $DS --cos_model $BGE \
      --models $MODELS")
    echo "entity_$arm: job $id"; ALL="$ALL $id"; DEPS="$DEPS $id"
  done
  if [ ! -f results/entity_gate_cosine.json ]; then
    id=$(submit entity_baselines $TIME_EVAL "" "python kg/entity_gate.py --data data --dataset $DS \
      --cos_model $BGE --baselines --seeds $SEEDS")
    echo "entity_baselines: job $id"; ALL="$ALL $id"; DEPS="$DEPS $id"
  fi
  id=$(submit entity_summary $TIME_EVAL "$DEPS" "python kg/entity_gate.py --summary --runs $RUNS \
    --out results/entity_gate_cf2.md")
  echo "entity_summary: job $id"; ALL="$ALL $id"
fi

# ---------------------------------------------------------------- natural text (T-REx)
NT=${NT:-trex2}
NRUNS=kg/runs_$NT
if [ "$MODE" = natural ]; then
  TYPED=""; [ "$NT" = trex2 ] || TYPED="--typed"
  [ -f data/${DS}_labels.json ] || { echo "data/${DS}_labels.json missing: run the CounterFact rounds first"; exit 1; }
  NB=""
  if [ ! -f data/${NT}_labels.json ]; then
    ls data/raw/lama >/dev/null 2>&1 || { echo "data/raw/lama missing: run  python download.py --lama  (internet)"; exit 1; }
    NB=$(submit build_$NT $TIME_EVAL "" "python build_trex.py --raw data/raw/lama --out data --name $NT $TYPED \
      --relations_from data/${DS}_labels.json && python check_benchmark.py --data data --dataset $NT")
    echo "build_$NT: job $NB"; ALL="$ALL $NB"
  fi
  if [ ! -f results/cosine_$NT.json ]; then
    id=$(submit cosine_$NT $TIME_EVAL "$NB" "python kg/evaluate.py --data data --dataset $NT --cosine_only \
      --cos_model $BGE --out results/cosine_$NT.json && python kg/entity_gate.py --data data --dataset $NT \
      --cos_model $BGE --baselines --no_sparsecl --tag $NT")
    echo "cosine_$NT: job $id"; ALL="$ALL $id"
  fi
  # zero-shot: the CounterFact models on T-REx (alpha chosen on T-REx dev)
  for arm in prop sd routed free shuffled_sd shuffled_routed; do
    for s in $SEEDS; do
      R=$RUNS/${arm}_s$s/last
      [ -f $R/model.pt ] || continue
      [ -f $R/explain_$NT.json ] && continue
      id=$(submit zs_${arm}_s$s $TIME_EVAL "$NB" "python kg/evaluate.py --data data --dataset $NT --model $R \
          --cos_model $BGE --out $R/eval_$NT.json \
        && python kg/alpha_sweep.py --data data --dataset $NT --cos_model $BGE --models $R --tag $NT \
        && python kg/entity_gate.py --data data --dataset $NT --cos_model $BGE --models $R --tag $NT \
          --gates none oracle hash4096 \
        && python kg/explain.py --data data --dataset $NT --model $R --cos_model $BGE --seed $s \
          --eval $R/eval_$NT.json --sweep $R/alpha_sweep_$NT.json --out $R/explain_$NT.json")
      echo "zs_${arm}_s$s: job $id"; ALL="$ALL $id"
    done
  done
  # in-domain: trained on T-REx
  for arm in sd routed free shuffled_sd; do
    for s in $SEEDS; do
      name=${arm}_s$s
      R=$NRUNS/$name/last
      [ -f $R/explain.json ] && continue
      id=$(submit ${NT}_$name $TIME_TRAIN "$NB" "{ [ -f $R/model.pt ] || python kg/train.py --data data \
          --dataset $NT --out $NRUNS/$name --seed $s --backbone $BGE --cos_model $BGE --value_dim $VALUE_DIM \
          --grad_ckpt ${ARM_FLAGS[$arm]}; } \
        && { [ -f $R/eval.json ] || python kg/evaluate.py --data data --dataset $NT --model $R --cos_model $BGE \
          --out $R/eval.json; } \
        && python kg/alpha_sweep.py --data data --dataset $NT --cos_model $BGE --models $R \
        && python kg/entity_gate.py --data data --dataset $NT --cos_model $BGE --models $R --gates none oracle hash4096 \
        && python kg/explain.py --data data --dataset $NT --model $R --cos_model $BGE --seed $s")
      echo "${NT}_$name: job $id"; ALL="$ALL $id"
    done
  done
fi

# ---------------------------------------------------------------- clean subset of the natural benchmark
if [ "$MODE" = clean ]; then
  SUB=results/clean_$NT.txt
  [ -s $SUB ] || { echo "$SUB missing: python kg/annotate.py export, annotate, then rescore"; exit 1; }
  for R in $RUNS/*_s*/last $NRUNS/*_s*/last; do
    [ -f $R/model.pt ] || continue
    case $R in $RUNS/*) T="_$NT"; [ -f $R/eval_$NT.json ] || continue;; *) T=""; [ -f $R/eval.json ] || continue;; esac
    [ -f $R/explain${T}_clean.json ] && continue
    name=clean_$(echo $R | tr '/' '_')
    id=$(submit $name $TIME_EVAL "" "python kg/evaluate.py --data data --dataset $NT --model $R --cos_model $BGE \
        --subset $SUB --out $R/eval${T}_clean.json \
      && python kg/entity_gate.py --data data --dataset $NT --cos_model $BGE --models $R --subset $SUB \
        --tag ${T#_}${T:+_}clean --gates none oracle \
      && python kg/explain.py --data data --dataset $NT --model $R --cos_model $BGE --subset $SUB \
        --eval $R/eval${T}.json --sweep $R/alpha_sweep${T}.json --out $R/explain${T}_clean.json")
    echo "$name: job $id"; ALL="$ALL $id"
  done
fi

# ---------------------------------------------------------------- round 3: subject binding
if [ "$MODE" = bound ]; then
  [ -f data/${DS}_labels.json ] || { echo "data/${DS}_labels.json missing: run round 2 first"; exit 1; }
  DEPS=""
  for arm in $BOUND_ARMS; do
    for s in $SEEDS; do
      name=${arm}_s$s
      R=$RUNS/$name/last
      [ -f $R/explain.json ] && continue
      id=$(submit cf2_$name $TIME_TRAIN "" "{ [ -f $R/model.pt ] || python kg/train.py --data data \
          --dataset $DS --out $RUNS/$name --seed $s --backbone $BGE --cos_model $BGE --value_dim $VALUE_DIM \
          --grad_ckpt ${ARM_FLAGS[$arm]}; } \
        && { [ -f $R/eval.json ] || python kg/evaluate.py --data data --dataset $DS --model $R --cos_model $BGE \
          --out $R/eval.json; } \
        && { [ -f $R/alpha_sweep.json ] || python kg/alpha_sweep.py --data data --dataset $DS --cos_model $BGE \
          --models $R; } \
        && python kg/explain.py --data data --dataset $DS --model $R --cos_model $BGE --seed $s")
      echo "cf2_$name: job $id"; ALL="$ALL $id"; DEPS="$DEPS $id"
    done
  done
  id=$(submit sweep_summary $TIME_EVAL "$DEPS" "python kg/alpha_sweep.py --summary --runs $RUNS \
    --out results/alpha_sweep_cf2.md")
  echo "sweep_summary: job $id"; ALL="$ALL $id"
fi

# ---------------------------------------------------------------- table
if [ -n "${ALL// /}" ] && [ "${LOCAL:-0}" != 1 ]; then
  printf '#!/usr/bin/env bash\ncd %q\npython make_table_cf2.py --out results/table_cf2.md\npython make_table_natural.py --dataset %s\n[ -s results/clean_%s.txt ] && python make_table_natural.py --dataset %s --variant clean\nexit 0\n' "$PWD" "$NT" "$NT" "$NT" > logs/jobs/table.sh
  id=$(sbatch --parsable --time=00:30:00 --job-name=table --output=logs/slurm/%x-%j.out \
       --dependency=afterany:$(echo $ALL | tr ' ' ':') logs/jobs/table.sh)
  echo "table: job $id (results/table_cf2.md when everything has finished)"
else
  python make_table_cf2.py --out results/table_cf2.md > /dev/null && echo "results/table_cf2.md written"
  python make_table_natural.py --dataset $NT > /dev/null && echo "results/table_natural_$NT.md written"
  [ -s results/clean_$NT.txt ] && python make_table_natural.py --dataset $NT --variant clean > /dev/null \
    && echo "results/table_natural_${NT}_clean.md written"
fi
