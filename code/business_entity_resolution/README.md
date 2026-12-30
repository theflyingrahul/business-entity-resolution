# business_entity_resolution

Our code for the Amazon ML Challenge 2026 (business entity resolution). This folder is
self-contained. The final submission is **sub16** (leaderboard 0.98507, our val 0.9889).

## Setup

```bash
python -m venv .venv
pip install -r requirements.txt        # read the note on torch / transformers inside first
```

Put the dataset in `<root>/data/train` and `<root>/data/test` (`<root>` = the folder that has `code/` and `output/`),
or run `python code/business_entity_resolution/scripts/setup_data.py` with `student_resource.zip` in `<root>`, or set `ER_DATA_DIR` to a folder with
`train/` and `test/` inside. Everything we generate goes to `<root>/data/cache`, models to `<root>/models`.

## Running the final pipeline

One script, same order we ran it in:

```bash
bash run_final.sh
```

It ends with `output/matching_results.tsv` and `output/candidate_pairs.tsv`.
Steps (details and timings are in the script):

| # | step | module | hardware |
|---|---|---|---|
| 1 | normalize + key blocker, top 50 per S1 | `er.blocking` (normalizing happens on first use, `er.normalize`) | CPU, ~1 h per split |
| 2 | SPLADE + fine-tuned multilingual-e5-small, fused top 20 | `er.paper_blocking.splade`, `er.paper_blocking.dense` (`e5_ft` in `scripts/run_paper_blocking_gpu.sh`), `scripts/spladee5_candidates.sh` | GPU (we used an RTX A6000) |
| 3 | fuse 2 with the key blocker (RRF, weights 1 / 0.5, top 40) | `er.paper_blocking.fuse`, `er.final.fuse_dev` | CPU, minutes |
| 4 | feature caches for the dev sets | `er.final.exp feats` | CPU, ~15 min |
| 5 | helper models sub6 / e6 (only used to pick which pairs the cross-encoder scores) | `er.final.exp run` | CPU, ~15 min each |
| 6 | test features + e6 stage-1 probabilities | `er.final.test_feats` | CPU, ~70 min |
| 7 | cross-encoder: pair ids, training, scoring | `er.final.ce_data`, `ce_extra`, `ce_band`, `ce_train`, `ce_score` | GPU (training 3.6 h on 2x T4, scoring ~1 h on an RTX 3050) |
| 8 | competitor summaries per candidate record | `er.final.comp2` | CPU, ~20 min per split |
| 9 | final model **e8** | `er.final.exp run --name e8 ...` | CPU, ~15 min |
| 10 | test predictions, threshold 0.85, output files | `er.final.test_stage2`, `er.final.make_sub` | CPU, ~35 min |

Notes:
- The laptop has 16 GB RAM, so we ran one heavy step at a time (`ER_WORKERS=4-5`).
- LightGBM runs multithreaded, so a rerun can differ from our file in a handful of borderline pairs.
- The cross-encoder training has a Kaggle mode too (that's how we ran it), see the top of `er/final/ce_train.py`.

## What's where

- `src/er/` pipeline modules: `normalize.py` (cleaning), `blocking.py` (key blocker), `features.py` (pair features),
  `model.py` (LightGBM + decision), `rescore.py` (stage 2), `paper_blocking/` (SPLADE, e5, fusion), `split.py`
  (hash split of train S1s), `metrics.py` (macro F0.5).
- `src/er/final/` the scripts of the final run (dev-set training harness `exp.py`, cross-encoder, competition
  features, test scoring, output files).
- `experiments/` our experiment log, submission history and the analysis scripts behind the decisions (not needed to
  reproduce the output, kept so the work is visible).
- older entry points (`python -m er.pipeline train/predict/submit`) still work for the earlier versions.

Tests: `pytest -q tests` from the repo folder.
