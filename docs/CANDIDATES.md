# Candidate files (blocking output)

Whatever blocker we use, it writes its output like this so the matcher can use it without changes.

## Format

`data/cache/<name>_train.parquet` and `data/cache/<name>_test.parquet`, one row per (S1, candidate) pair:

| column | type | what |
|---|---|---|
| `s1_id` | string | e.g. `S1-925783039` |
| `cand_id` | string | S2 or S3 id |
| one column per method | float | e.g. `bm25`, `tfidf_word`, `tfidf_char3`, `dense`. NaN if that method didn't retrieve the pair |
| exact key hits | int / bool | optional, e.g. `exact` (how many exact keys the pair shares) |

- **Rows of one S1 must be next to each other**, just sort by `s1_id`. The files are read in batches
- Candidates only from the same country as the S1
- Train file: all train S1s (train, val and holdout splits). Test file: all test S1s
- Anything learned (dense fine-tuning, learned weights, thresholds) uses only S1s where
  `er.split.split_of(s1_id) == "train"`
- Report recall on the `val` split with `er.metrics.blocking_recall` (micro recall, same as EXPERIMENTS.md)

## Then

```bash
cd code/business_entity_resolution/src
python -m er.prefilter --cands <name> --keep 40      # small model on the score columns, keeps top 40 per S1
python -m er.pipeline train --cands <name>_top40 --name v4
```

The prefilter prints how much val recall is kept for K = 10 ... 100, so we can pick K.
