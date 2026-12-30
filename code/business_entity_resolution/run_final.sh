#!/usr/bin/env bash
# End-to-end run of the final submission (sub16, leaderboard 0.98507), in the order it was produced.
# From code/business_entity_resolution:  bash run_final.sh     (data in <root>/data/train, <root>/data/test)
# Steps marked GPU need a CUDA GPU (we used an RTX A6000 for SPLADE/e5, Kaggle 2x T4 for the cross-encoder
# training, an RTX 3050 for cross-encoder scoring). Everything else is CPU (16 cores, 16 GB RAM, one job at a time).
set -euo pipefail
cd "$(dirname "$0")/src"
ROOT=$(cd ../../.. && pwd)
export ER_WORKERS=${ER_WORKERS:-5}
STYLE=$(python -c "from er.features import STYLE_COLS; print(','.join(STYLE_COLS))")
log() { echo "=== $1 ($(date +%H:%M))"; }

log "1. key blocker, top 50 per S1 (CPU, ~1 h per split)"
python -m er.blocking train --name keys3
python -m er.blocking test --name keys3

log "2. SPLADE + fine-tuned e5, fused top 20 (GPU, see README)"
bash ../scripts/run_paper_blocking_gpu.sh "splade e5_ft" && bash ../scripts/spladee5_candidates.sh

log "3. fusion with the key blocker (RRF, weights 1 / 0.5, top 40)"
python -m er.paper_blocking.fuse --files "$ROOT/data/cache/candidates_spladee5_test.parquet" "$ROOT/data/cache/candidates_keys3_test.parquet" \
    --weights 1 0.5 --k 40 --depth 50 --out "$ROOT/data/cache/candidates_fused40_test.parquet"
python -m er.final.fuse_dev

log "4. dev-set feature caches (CPU)"
python -m er.final.exp feats --cands candidates_keys3
python -m er.final.exp feats --cands candidates_fused40

log "5. helper models: sub6 (key-blocker candidates) and e6 (fused) pick the pairs the cross-encoder scores"
python -m er.final.exp run --cands candidates_keys3 --name sub6 --stage2 --save
python -m er.final.exp run --cands candidates_fused40 --name e6 --stage2 --save

log "6. test features, stage-1 probabilities of e6 (CPU, ~70 min)"
python -m er.final.test_feats candidates_fused40 e6

log "7. cross-encoder: pair ids, training (GPU), scoring (GPU)"
python -m er.final.ce_data
python -m er.final.ce_extra
python -m er.final.ce_band
python -m er.final.ce_train                  # mdeberta-v3-base, 1 epoch on 1.48M pairs, scores dev_val/dev_s2/dev_gate
python -m er.final.ce_score extra_train_fused40_band test_fused40_band

log "8. competition summaries (who else could this record belong to), train and test"
python -m er.final.comp2 --split train
python -m er.final.comp2 --split test

log "9. final model e8: no style features, competition features, cross-encoder in stage 2"
python -m er.final.exp run --cands candidates_fused40 --name e8 --drop "$STYLE" --stage2 --comp --ce "$ROOT/data/cache/ce" --save

log "10. test predictions and the two output files (threshold 0.85)"
python -m er.final.test_stage2 --base e8 --out final_e8
python -m er.final.make_sub --prob "$ROOT/data/cache/testfeat/final_e8.parquet" --threshold 0.85 --out final_e8
mkdir -p "$ROOT/output"
cp "$ROOT/output/submissions/final_e8.tsv" "$ROOT/output/matching_results.tsv"
cp "$ROOT/output/submissions/final_e8_cands.tsv" "$ROOT/output/candidate_pairs.tsv"
log "done: output/matching_results.tsv, output/candidate_pairs.tsv"
