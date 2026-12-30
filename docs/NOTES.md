# Notes
- Each S2/S3 record matches at most one S1. This is a useful insight, we know something is wrong if we have an entry from S2/S3 matching multiple S1 entries in our output. 
- About 2.7M of the 10.3M S2/S3 records in train match nothing. A lot of the noise is decoys, so precision is going to be the main challenge

## EDA findings (details in notebooks/01_eda.ipynb)

- House number is the best decoy killer: same in 71% of true pairs vs 2.6% of name look-alike decoys. Many
  decoys copy an S1 name and street with the number shifted a bit (1929 vs 1930), true pairs differ by truncation (870 vs 8706)
- ~6% of true pairs have a useless name (gibberish/domain/native script) but 90% of those have a matching address.
  Address is as important as the name
- Test has 5.5-5.8 S2+S3 per S1 vs 4.7 in train, so probably more decoys in test. Keep thresholds strict
- France is 15% of test S1 with zero labels: SARL/SAS/EURL, Rue vs R., accents, no postcodes
- S1 is clean (no empties, no nulls, no Indic script), all noise is in S2/S3. Postcodes are almost never present
- Simple keys (core name OR house no + street) already catch 83% of true pairs
- S2 and S3 records are less similar to each other than to S1, so match straight to S1

## Train / validation split

Everyone uses the same split: `python scripts/make_split.py` (or `er.split.split_of(s1_id)` in code).
80% train, 10% val (compare ideas, tune thresholds), 10% holdout (only check before a leaderboard
submission, never tune on it). It's a hash of the S1 id so it's the same on every machine.
Always score on all S1s of the split including the no-match ones, and generate candidates for them from the
full S2/S3 pool. Write the val score in EXPERIMENTS.md.

## Data observations

- Sizes: train S1 2.2M, S2 5.0M, S3 5.3M. Test S1 1.7M, S2 4.9M, S3 5.1M. Won't fit comfortably in RAM all at once
  on our laptops, so work in chunks, save parquet in data/cache, and try ideas on a subset first
- Countries in train: US and India. Test also has France
- Things we saw in the names:
  - typos (Wilblims), accents (Énterprises)
  - Inc / LLC / Pvt Ltd / Private Limited all mixed up
  - words in different order (LLC Crystal Staffing Solutions)
  - junk at the start like [Corp], >>, M/s, Shri, Dr
  - website as the name (zanderblue.com, zblue.com)
  - DBA / aka / f/k/a names
  - sometimes the name is complete gibberish but the address is right
  - a lot of Indian names are in Hindi, Tamil, Telugu, Kannada, Bengali script
- Things we saw in the addresses:
  - empty addresses, "null" and "<NULL>" written in
  - state names in local script, US states sometimes short (NY) and sometimes full (New York)
  - house numbers with zeros in front (005208), ranges (1056-1060), cut off (870 instead of 8706)
  - city spelled wrong, parts in a different order

## How we write code

- Read the tsv files with `er.io.read_source` (it reads everything as string and doesn't turn empty/"NA" into NaN)
- Write outputs with `er.io.write_id_lists`, it makes sure there's one row per S1 and no duplicate ids
- Run the pipeline from `code/business_entity_resolution/src` with `python -m er.pipeline train` or `predict`
- Tests: `pytest -q tests` from the repo folder
