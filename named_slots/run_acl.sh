#!/usr/bin/env bash
# run_acl.sh - the additional experiments for the ACL submission, as SLURM jobs (LOCAL=1: here, one
# after the other). Needs the finished rounds of run_all.sh (kg/runs_cf2, kg/runs_trex2). Nothing that
# run_all.sh wrote is changed. Finished steps are skipped, so every mode can be rerun after a failure.
#
#   bash run_acl.sh setup      ONCE, on a login node with internet: the entity linker's own environment
#                              (refined_env/, Python 3.8, needs uv) and its files (refined_cache/)
#   bash run_acl.sh all        everything below, with dependencies
#   bash run_acl.sh length     how many texts the 64-token limit cuts off (CPU, seconds, no job)
#   bash run_acl.sh link       ReFinED over all T-REx texts, then `gates`
#   bash run_acl.sh gates      entity binding with predicted entities, every T-REx model (no training)
#   bash run_acl.sh sparsecl   SparseCL trained on T-REx (3 seeds); embeddings of the dev and test
#                              queries on T-REx and on CounterFact, so that its alpha is chosen on dev
#                              under the same gate as ours
#   bash run_acl.sh ablation   the three training choices of `sd`, removed one at a time (CounterFact)
#   bash run_acl.sh long       T-REx models retrained with 128 tokens instead of 64
#   bash run_acl.sh table      results/table_acl.md
#   bash run_acl.sh collect    the table, then every small result file into shared_results/ (to commit)
#
# Environment variables as in run_all.sh: GPU, CPUS, TIME_TRAIN, TIME_EVAL, SEEDS, LOCAL=1; also MEM
# (e.g. MEM=64G for the linker), REFINED_DIR (default refined_cache/).
set -euo pipefail
MODE=${1:-}
case "$MODE" in setup|all|length|link|gates|sparsecl|ablation|long|table|collect) ;;
  *) sed -n '2,24p' "$0"; exit 1 ;; esac
cd "$(dirname "$0")"
SEEDS=${SEEDS:-"0 1 2"}
BGE=${BGE:-BAAI/bge-base-en-v1.5}
NT=trex2
CF=counterfact2
LINKS=data/${NT}_links.json
CPUS=${CPUS:-8}
GPU=${GPU:---gpus-per-node=1}
TIME_TRAIN=${TIME_TRAIN:-12:00:00}
TIME_EVAL=${TIME_EVAL:-04:00:00}
VALUE_DIM=${VALUE_DIM:-8}
REFINED_DIR=${REFINED_DIR:-$PWD/refined_cache}
SPARSECL_PY=${SPARSECL_PY:-../sparsecl_env/bin/python}
TRAIN_EXTRA=${TRAIN_EXTRA:-}
NEW="--commit softmax --value_norm 3 --scale_lr 1e-2"
declare -A ARM_FLAGS=([free]="--commit_loss 0 --floor 0.2"
  [sd]="--commit_loss 1 $NEW --detach_commit" [routed]="--commit_loss 1 $NEW --route_gold"
  [shuffled_sd]="--commit_loss 1 $NEW --detach_commit --shuffle_labels"
  # sd with one choice removed: independent sigmoid commitments / a clash that trains the commitments /
  # unbounded values. Everything else, including the learning rates, is as in sd.
  [abl_sigmoid]="--commit_loss 1 --commit sigmoid --value_norm 3 --scale_lr 1e-2 --detach_commit"
  [abl_joint]="--commit_loss 1 $NEW"
  [abl_unbounded]="--commit_loss 1 --commit softmax --scale_lr 1e-2 --detach_commit")
mkdir -p logs/slurm logs/local logs/jobs results
want() { [ "$MODE" = all ] || [ "$MODE" = "$1" ]; }

SB="sbatch --parsable --nodes=1 --ntasks=1 --cpus-per-task=$CPUS --kill-on-invalid-dep=yes ${MEM:+--mem=$MEM}"
ALL=""
submit() {   # name time dependency-ids command -> job id
  local name=$1 time=$2 deps; deps=$(echo $3); shift 3
  local f=logs/jobs/$name.sh
  printf '#!/usr/bin/env bash\nset -euo pipefail\ncd %q\n%s\n' "$PWD" "$*" > "$f"
  if [ "${LOCAL:-0}" = 1 ]; then
    echo "  running $name (log: logs/local/$name.out)" >&2
    if ! bash "$f" > "logs/local/$name.out" 2>&1; then
      echo "  $name FAILED: see logs/local/$name.out" >&2
      kill -TERM $$; return 1
    fi
    echo "local-$name"; return 0
  fi
  local dep=""; [ -n "$deps" ] && dep="--dependency=afterok:$(echo $deps | tr ' ' ':')"
  $SB $GPU --time=$time --job-name=$name --output=logs/slurm/%x-%j.out $dep "$f"
}
note() { echo "$1: job $2"; ALL="$ALL $2"; }

# ---------------------------------------------------------------- one-time setup (login node)
if [ "$MODE" = setup ]; then
  command -v uv >/dev/null || { echo "uv not found: pip install uv"; exit 1; }
  [ -d refined_env ] || uv venv refined_env --python 3.8
  # Python 3.8 also keeps torch and transformers at versions that ReFinED (2022) still works with
  VIRTUAL_ENV=$PWD/refined_env uv pip install "torch<2.5" "transformers==4.36.2" "numpy<1.25" \
    "https://github.com/amazon-science/ReFinED/archive/refs/tags/V1.zip"
  refined_env/bin/python kg/link_entities.py --texts - --out - --data_dir "$REFINED_DIR" --download_only --device cpu
  echo "setup done: bash run_acl.sh all"
  exit 0
fi

# ---------------------------------------------------------------- the token limit
if want length; then
  python kg/check_length.py --datasets $CF $NT trex3 --backbone "$BGE" --out results/length_check.json
fi

# ---------------------------------------------------------------- the entity linker
LINK=""
if { want link; } && [ ! -f $LINKS ]; then
  [ -x refined_env/bin/python ] || { echo "the linker is not set up: bash run_acl.sh setup (login node)"; exit 1; }
  LINK=$(submit link_$NT $TIME_EVAL "" "python kg/export_texts.py --data data --dataset $NT --out data/${NT}_texts.json \
    && refined_env/bin/python kg/link_entities.py --texts data/${NT}_texts.json --out $LINKS \
       --data_dir '$REFINED_DIR' --no_download")
  note link_$NT $LINK
fi

# ---------------------------------------------------------------- models trained with 128 tokens
LONG_IDS=""
if want long; then
  for arm in sd routed free shuffled_sd; do
    for s in $SEEDS; do
      R=kg/runs_${NT}_len128/${arm}_s$s/last
      [ -f $R/explain.json ] && continue
      id=$(submit len128_${arm}_s$s $TIME_TRAIN "" "{ [ -f $R/model.pt ] || python kg/train.py --data data --dataset $NT \
          --out ${R%/last} --seed $s --backbone $BGE --cos_model $BGE --value_dim $VALUE_DIM --max_len 128 \
          --grad_ckpt $TRAIN_EXTRA ${ARM_FLAGS[$arm]}; } \
        && { [ -f $R/eval.json ] || python kg/evaluate.py --data data --dataset $NT --model $R --cos_model $BGE --out $R/eval.json; } \
        && python kg/alpha_sweep.py --data data --dataset $NT --cos_model $BGE --models $R \
        && python kg/explain.py --data data --dataset $NT --model $R --cos_model $BGE --seed $s")
      note len128_${arm}_s$s $id; LONG_IDS="$LONG_IDS $id"
    done
  done
fi

# ---------------------------------------------------------------- SparseCL
SCL_IDS=""
if want sparsecl; then
  [ -f sparsecl_repo/test_qf.py ] || { echo "SparseCL is not set up: bash setup.sh"; exit 1; }
  for ds in $NT $CF; do
    for s in $SEEDS; do
      M=results/$ds-bge-sparsity-s$s               # inside sparsecl_repo/
      E=results/sparsecl_${ds}_emb_s$s
      [ -f ${E}_dev.npz ] && [ -f ${E}_test.npz ] && continue
      id=$(submit sparsecl_${ds}_s$s $TIME_TRAIN "" "python make_dump_script.py && cd sparsecl_repo \
        && { [ -f $M/config.json ] || $SPARSECL_PY train.py --model_name our_bge \
             --model_name_or_path $BGE --train_file data/${ds}_train_gpt4_final.csv \
             --eval_file data/${ds}_dev_gpt4_final.csv --output_dir $M --gradient_checkpointing True \
             --num_train_epochs 3 --per_device_train_batch_size 64 --per_device_eval_batch_size 64 \
             --gradient_accumulation_steps 1 --learning_rate 2e-5 --max_seq_length 128 \
             --pad_to_max_length True --pooler_type avg --overwrite_output_dir --temp 0.02 \
             --loss_type sparsity --dataloader_drop_last True --do_train --do_eval --fp16 --seed $s; } \
        && for split in dev test; do SPARSECL_DUMP=../${E}_\$split.npz $SPARSECL_PY dump_emb.py \
             --dataset_name $ds --split \$split --model_name_or_path $M --cos_model_name bge \
             --write_path test_results/acl_dump_${ds}_s${s}_\$split --pooler_type avg --metric both_sum \
             --max_seq_length 128; done")
      note sparsecl_${ds}_s$s $id; SCL_IDS="$SCL_IDS $id"
    done
  done
  if [ ! -f results/linked_gate_${CF}_sparsecl_s${SEEDS##* }.json ]; then
    id=$(submit gate_base_$CF $TIME_EVAL "$SCL_IDS" "python kg/linked_gate.py --data data --dataset $CF --cos_model $BGE \
      --baselines --seeds $SEEDS")
    note gate_base_$CF $id
  fi
fi

# ---------------------------------------------------------------- binding with predicted entities (T-REx)
if want link || want gates; then
  if [ -z "$LINK" ] && [ ! -f $LINKS ]; then echo "$LINKS missing: bash run_acl.sh link"; exit 1; fi
  if [ ! -f results/linker_stats_$NT.json ]; then
    id=$(submit linker_stats $TIME_EVAL "$LINK" "python kg/linked_gate.py --data data --dataset $NT --cos_model $BGE \
      --links $LINKS --linker_stats")
    note linker_stats $id
  fi
  for spec in "kg/runs_$NT||" "kg/runs_cf2|$NT|" "kg/runs_${NT}_len128||$LONG_IDS"; do
    IFS='|' read -r base tag deps <<< "$spec"
    for arm in sd routed free shuffled_sd; do
      TODO=""
      for s in $SEEDS; do
        R=$base/${arm}_s$s/last
        [ -f $R/linked_gate${tag:+_$tag}.json ] && continue
        { [ -f $R/model.pt ] || [ -n "$deps" ]; } && TODO="$TODO $R"
      done
      [ -z "$TODO" ] && continue
      n=gate_$(basename $base)_$arm
      id=$(submit $n $TIME_EVAL "$LINK $deps" "python kg/linked_gate.py --data data --dataset $NT --cos_model $BGE \
        --links $LINKS --models $TODO ${tag:+--tag $tag}")
      note $n $id
    done
  done
  if [ ! -f results/linked_gate_${NT}_sparsecl_s${SEEDS##* }.json ]; then
    id=$(submit gate_base_$NT $TIME_EVAL "$LINK $SCL_IDS" "python kg/linked_gate.py --data data --dataset $NT \
      --cos_model $BGE --links $LINKS --baselines --seeds $SEEDS")
    note gate_base_$NT $id
  fi
fi

# ---------------------------------------------------------------- the three training choices
if want ablation; then
  for arm in abl_sigmoid abl_joint abl_unbounded; do
    for s in $SEEDS; do
      R=kg/runs_abl/${arm}_s$s/last
      [ -f $R/linked_gate.json ] && continue
      id=$(submit ${arm}_s$s $TIME_TRAIN "" "{ [ -f $R/model.pt ] || python kg/train.py --data data --dataset $CF \
          --out ${R%/last} --seed $s --backbone $BGE --cos_model $BGE --value_dim $VALUE_DIM --grad_ckpt $TRAIN_EXTRA ${ARM_FLAGS[$arm]}; } \
        && { [ -f $R/eval.json ] || python kg/evaluate.py --data data --dataset $CF --model $R --cos_model $BGE --out $R/eval.json; } \
        && { [ -f $R/explain.json ] || python kg/explain.py --data data --dataset $CF --model $R --cos_model $BGE --seed $s; } \
        && python kg/linked_gate.py --data data --dataset $CF --cos_model $BGE --models $R")
      note ${arm}_s$s $id
    done
  done
fi

# ---------------------------------------------------------------- table, and what to commit
if [ "$MODE" = table ] || [ "$MODE" = collect ] || [ "${LOCAL:-0}" = 1 ]; then
  python make_table_acl.py --out results/table_acl.md > /dev/null && echo "results/table_acl.md written"
fi
if [ "$MODE" = collect ]; then
  python make_table_natural.py --dataset $NT > /dev/null || true
  O=shared_results
  mkdir -p $O
  # results only: no models, no embeddings, no benchmark texts; the last lines of the logs of these jobs
  find results kg/runs* data -type f \( -name '*.json' -o -name '*.md' \) -size -2000k \
    ! -name '*_labels.json' ! -name '*_texts.json' ! -name '*_links.json' ! -path '*/raw/*' -print0 |
    while IFS= read -r -d '' f; do mkdir -p "$O/$(dirname "$f")"; cp -p "$f" "$O/$f"; done
  mkdir -p $O/logs
  for f in $(ls -t logs/slurm/*.out logs/local/*.out 2>/dev/null | head -80); do tail -n 60 "$f" > "$O/logs/$(basename "$f")"; done
  du -sh $O
  echo "now:  git add -f $(pwd)/$O && git commit -m 'ACL results' && git push"
fi
[ -n "${ALL// /}" ] && [ "${LOCAL:-0}" != 1 ] && echo "when all jobs have finished:  bash run_acl.sh collect"
exit 0
