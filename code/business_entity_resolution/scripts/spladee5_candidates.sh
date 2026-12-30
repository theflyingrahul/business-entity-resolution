#!/usr/bin/env bash
# SPLADE + fine-tuned e5 candidates for the matcher, unattended (GPU server).
#
#   1. SPLADE on test (skipped if release/splade_test_k30.parquet exists; waits if another SPLADE job is running)
#   2. fuses SPLADE + e5 (reciprocal rank fusion, weights 1/1, top 20 per S1) for train and test into
#      data/cache/candidates_spladee5_{train,test}.parquet, the files `er.pipeline --cands candidates_spladee5` reads
#
# Needs release/{splade,e5}_{train,test}_k30.parquet (or the output/paper_blocking/<run>/candidates.parquet they
# were copied from). Val (20k sample): recall@20 99.2% vs 98.7% for e5 alone; perfect-matcher F0.5 0.9978 vs 0.9962.
#
#   source $VENV/bin/activate
#   bash scripts/spladee5_candidates.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."  # the root that has code/ and data/
REPO=$PWD
REL=$REPO/release
OUT=${ER_OUTPUT_DIR:-$REPO/output}/paper_blocking
DATA=${ER_DATA_DIR:-$REPO/data}
mkdir -p "$REL"
log() { echo "=== $1 ($(date +%H:%M))"; }

# the release copies, else the run outputs
pick() { if [ -f "$REL/$1" ]; then echo "$REL/$1"; elif [ -f "$OUT/$2/candidates.parquet" ]; then echo "$OUT/$2/candidates.parquet"; fi; }

cd code/business_entity_resolution/src
while pgrep -f "er.paper_blocking.splade" >/dev/null; do
  log "another SPLADE job is running, waiting for it"; sleep 300
done
if [ -z "$(pick splade_test_k30.parquet splade_test)" ]; then
  log "SPLADE on test"
  python -m er.paper_blocking.splade --name splade --stage search --split test --n-queries 0 --k 30
  cp "$OUT/splade_test/candidates.parquet" "$REL/splade_test_k30.parquet"
fi

for split in train test; do
  sp=$(pick splade_${split}_k30.parquet $([ $split = train ] && echo splade || echo splade_test))
  e5=$(pick e5_${split}_k30.parquet $([ $split = train ] && echo e5_ft || echo e5_ft_test))
  [ -n "$sp" ] && [ -n "$e5" ] || { echo "missing SPLADE or e5 $split candidates"; exit 1; }
  if [ ! -f "$DATA/cache/candidates_spladee5_${split}.parquet" ]; then
    log "fusing SPLADE + e5 ($split)"
    python -m er.paper_blocking.fuse --files "$sp" "$e5" --k 20 --out "$DATA/cache/candidates_spladee5_${split}.parquet"
  fi
done
log "done: $DATA/cache/candidates_spladee5_{train,test}.parquet"
