# experiments

Not needed to reproduce the output, it's here so you can see how we got to the final model.

- `../../../docs/EXPERIMENTS.md` every experiment we ran with its val F0.5 (also the ones that didn't work)
- `../../../docs/SUBMISSIONS.md` every leaderboard upload, what changed and the score
- `../../../docs/EDGE_CASES.md`, `UNSEEN_COUNTRY.md`, `CROSS_ENCODER.md`, `PAPER_BLOCKING.md`, `CANDIDATES.md`,
  `HOW_IT_WORKS.md`, `NOTES.md` notes on edge cases, the unseen country (France) problem, the cross-encoder, the
  retrieval methods we compared, and how normalization / blocking / the split work
- `overnight_summary.md` the last night's tests (unseen-country threshold, competition features, address counts)
- `edge_e6.log` edge case table of an earlier model (e6) on val
- `scripts/` the analysis scripts behind the decisions, for example:
  - `shift.py`, `predstats.py`, `crowd.py` test vs train (more decoys on test, what that does to recall@K)
  - `decoy_clusters.py` decoys are one-off records, not hidden entities
  - `loco.py`, `loco2.py` leave-one-country-out tests (which features hurt a new country, threshold choice)
  - `qwen_eval.py` local Qwen3-4B as a zero-shot judge (dropped, AUC 0.57)
  - `ce_quick.py`, `ce_repro.py` cross-encoder gain estimate, laptop vs Kaggle scores check
  - `errors.py`, `band.py` where the loss is and what a perfect model on the unsure pairs would give
  - `addr_counts.py` address frequency features (better on val, shifted on test, not used)

The scripts were run from our local scratch folder, so some paths at the top may need changing to run them again.
