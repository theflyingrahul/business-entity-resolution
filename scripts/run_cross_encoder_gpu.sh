#!/usr/bin/env bash
# Full cross-encoder run on a GPU machine. Safe to run again after a crash or Ctrl-C: every finished step
# (data, candidates, features, stage 1, cross-encoder checkpoints, scores) is reused.
#
#   bash scripts/run_cross_encoder_gpu.sh                      # mDeBERTa-v3-base
#   bash scripts/run_cross_encoder_gpu.sh ce_xlmr xlm-roberta-base
#
# The summary to paste back is printed at the end and saved in models/<name>/results.txt.
set -euo pipefail
NAME=${1:-ce_mdeberta}
MODEL=${2:-microsoft/mdeberta-v3-base}
TRAIN_S1=${TRAIN_S1:-400000}
CE_PAIRS=${CE_PAIRS:-1000000}
cd "$(dirname "$0")/.."
mkdir -p models

# 1. data: not in this repo, see data/README.md
if [ ! -f data/train/train_ground_truth.tsv ] || [ ! -f data/train/train_source3.tsv ]; then
  echo "put the challenge data in data/train first (see data/README.md)"; exit 1
fi

# 2. candidates: Vaibhav's temp blocker output if it's there, else the dev copy of it (all val S1s)
if [ -f data/cache/candidates_temp_train.parquet ]; then
  CANDS=(--cands candidates_temp)
else
  if [ ! -f data/cache/candidates_gpu_s1_train.parquet ]; then
    python scripts/dev_candidates.py --train-s1 "$TRAIN_S1" --val-s1 220428 --name candidates_gpu
  fi
  CANDS=(--cands candidates_gpu --s1-sample candidates_gpu_s1)
fi

# 3. stage 1 + cross-encoder + stage 2
# If the cross-encoder run fails and FALLBACK is set (default xlm-roberta-base, MIT), it runs again with that model,
# reusing the features and stage 1 already computed.
FALLBACK=${FALLBACK-xlm-roberta-base}
train() {  # name model
  (cd code/business_entity_resolution/src && python -m er.cascade train "${CANDS[@]}" --train-s1 "$TRAIN_S1" \
    --backend hf --hf-model "$2" --max-len 96 --batch 64 --lr 3e-5 --epochs 1 --ce-max-pairs "$CE_PAIRS" \
    --name "$1") 2>&1 | tee -a "models/$1.log"
}
if ! train "$NAME" "$MODEL"; then
  if [ -n "$FALLBACK" ] && [ "$FALLBACK" != "$MODEL" ]; then
    FB_NAME="${NAME}_fallback_$(basename "$FALLBACK")"
    echo "=== $MODEL failed, trying $FALLBACK as $FB_NAME ==="
    mkdir -p "models/$FB_NAME/work"
    for f in train_pairs.parquet val_pairs.parquet p1.npz; do
      if [ -f "models/$NAME/work/$f" ] && [ ! -f "models/$FB_NAME/work/$f" ]; then
        cp "models/$NAME/work/$f" "models/$FB_NAME/work/"
      fi
    done
    cp models/"$NAME"/stage1_*.txt "models/$FB_NAME/" 2>/dev/null || true
    train "$FB_NAME" "$FALLBACK"
  else
    exit 1
  fi
fi
