# Edge cases

Rahul's 36-case checklist, built into the pipeline so every model and every candidate set can be checked
against it. Code: `er/edge_cases.py`.

```bash
cd code/business_entity_resolution/src
python -m er.pipeline evaluate --split val --name v1 --edge-cases        # blocking + matcher per case
python -m er.pipeline blocking --cands candidates_temp                  # blocking only, no model needed
python -m er.pipeline blocking --cands candidates_temp --rescue-cands bm25   # case 30: what a second set adds
```

Tagging all 220k val S1s takes about 3 minutes the first time and is cached in
`data/cache/edge_tags_<split>{,_pairs}.parquet` (delete them after changing the rules).
The paper blocking thread can call `edge_cases.tag_split("val")` and `edge_cases.report(s1_tags, pair_tags, cands)`
with its own candidates (a DataFrame with `s1_key`, `cand_key`, `block_score`, int keys from `features.id_to_key`).

## How to read the table

- **S1 cases** (1-6, 25-28, 31, 35, 36) are a property of the S1. **Pair cases** (7-24) are a property of one
  (S1, true match) pair, and an S1 has the case if any of its true pairs has it. For pair cases, `block_recall`
  and `match_recall` count only the tagged true pairs, so they show exactly how many of those pairs get lost.
- `block_recall`: share of the true pairs that are in the candidates (case 35 is where it's lost).
- `match_recall`: share of the true pairs the model predicts. The gap to `block_recall` is the matcher's loss (case 36).
- `f05` and `best_possible` are the leaderboard metric on the tagged S1s, with this model and with a perfect
  matcher on the same candidates. `lost_f05` = (best_possible - f05) x share: what overall F0.5 would gain if
  the matcher were perfect on that case.
- Tags are computed from the raw text (not from normalize.py), so a cleaning change can't move S1s between
  cases. Only 25-27 (block sizes) use the normalized core name and address, which is what blocking keys on.

## How each case is tagged

| # | Case | Tagged when |
|---|------|-------------|
| 1-3 | zero / one / multiple matches | number of true matches in the ground truth |
| 4-6 | S2-only / S3-only / both | sources of the true matches |
| 7-10 | missing name / address / country / several | the field is empty or a null token on the S1 or a true match |
| 11 | name typo | a name word is within 2 edits (or a third of its length) of a word on the other side |
| 12 | abbreviation | Private/Limited/Corporation/Incorporated/Company on one side, Pvt/Ltd/Corp/Inc/Co on the other |
| 13 | legal suffix | the sets of legal words differ (Ltd vs none, Inc vs LLC) |
| 14 | word order | same core words, different order |
| 15 | punctuation | the punctuation characters differ |
| 16 | whitespace | same letters with different spacing, or double spaces |
| 17 | transliteration | one name is in Latin script, the other isn't (11-16 are switched off for these pairs) |
| 18 | Unicode | accented Latin letters, or text that NFKC normalization changes |
| 19 | Indic | Indic script in either name or address |
| 20 | address part missing | the match has fewer comma parts than the S1, or only one side has a house number |
| 21 | address abbreviation | Road/Rd, Street/St, ... or a state name vs its code |
| 22 | address reordering | the shared comma parts come in a different order |
| 23 | landmark | near / opp / behind / beside / next to ... |
| 24 | building / unit | unit, shop, flat, suite, #, 12A, 12-A, A-12, 2/13 ... |
| 25-27 | common / common address / rare | 20+ (or 0) *other* S2/S3 records of the country share the S1's core name / address |
| 28 | true match ranked > K | a true match is a candidate but outside the top 10 by block score; recall@1..200 printed below the table |
| 29 | duplicate candidates | count of repeated (S1, candidate) rows |
| 30 | multi-pass rescue | `--rescue-cands`: true pairs the second set finds that the first misses, and the union's size |
| 31 | large block | 40+ candidates; recall by candidate-count bucket printed below the table |
| 32 | cross-source noise | S2 vs S3 table (block recall, match recall, precision) |
| 33 | open-set country | per-country table. France is only in test, so use `train --train-countries US` (docs/UNSEEN_COUNTRY.md) to see an unseen country |
| 34 | validation leakage | checks no evaluated S1 is a train-split S1. Thresholds are tuned on val, so use `--split holdout` for an untouched number |
| 35 | blocking failure | a true match is not in the candidates |
| 36 | matcher failure | a true match is a candidate but not predicted |

Never seen in the train data: 7, 9 and 10 (no record has an empty name or country) and Indic S1s (S1 is always
Latin script, so 17 and 19 are always S2/S3 records in another script). Common addresses (26) are rare (158 val S1s).

## Results on val (220k S1s, shared stand-in candidates `candidates_temp`, stage 1 only)

Baseline = main (46 features). New = main + 5 features + Indic legal words (below).

| # | Case | S1s | block recall | match recall base -> new | F0.5 base -> new |
|---|------|-----|--------------|--------------------------|------------------|
| | all | 220,428 | 0.805 | 0.783 -> 0.786 | 0.8783 -> **0.8798** |
| 1 | zero matches | 12,205 | - | - | 0.981 -> 0.984 |
| 2 | one match | 11,850 | 0.805 | 0.782 -> 0.785 | 0.778 -> 0.781 |
| 8 | missing address (on the match) | 30,852 | 0.680 | **0.372 -> 0.417** | 0.857 -> 0.863 |
| 11 | name typo | 54,803 | 0.624 | 0.613 -> 0.616 | 0.885 -> 0.886 |
| 17 | transliteration | 27,673 | **0.356** | 0.350 -> 0.353 | 0.527 -> 0.530 |
| 19 | Indic | 59,614 | 0.558 | 0.551 -> 0.553 | 0.732 -> 0.734 |
| 20 | address part missing | 105,652 | 0.680 | 0.669 -> 0.670 | 0.832 -> 0.834 |
| 22 | address reordering | 102,024 | 0.758 | 0.751 -> 0.752 | 0.856 -> 0.857 |
| 24 | building / unit | 121,444 | 0.756 | 0.737 -> 0.740 | 0.852 -> 0.854 |
| 25 | common name | 63,744 | **0.572** | 0.559 -> 0.559 | 0.704 -> 0.705 |
| 27 | rare name | 63,469 | 0.888 | 0.872 -> 0.877 | 0.949 -> 0.951 |
| 31 | 40+ candidates | 35,271 | 0.822 | 0.785 -> 0.790 | 0.898 -> 0.900 |
| 33 | India / US | 88,564 / 131,864 | 0.681 / 0.889 | | 0.786 / 0.940 -> 0.788 / 0.942 |
| 35/36 | true pairs lost | | 19.5% by blocking | 2.2% -> 1.9% by the matcher | false matches 2,832 -> 2,532 |

Recall@k of the stand-in blocker: R@1 0.209, R@5 0.625, R@10 0.717, R@20 0.771, R@50 0.805 (it keeps at most 50).
No duplicate candidates.

### What the breakdown says

- **Blocking loses about 10x more than the matcher** (19.5% of true pairs vs 1.9%). Blocking belongs to the teammates
  (er/blocking.py), so these are reported, not fixed here:
  - transliterated records: only 36% of those true pairs are candidates. A key on the sound skeleton of the
    name (`features.skeleton`, "krishna technologies" and "krsna teknolojij" both give "krsn tknlk") would catch them.
  - common names (20+ other records share it): 57%, and S1s with 40+ candidates lose more (82% vs 89% at 30-40),
    so the 50-candidate cap cuts true matches. Rank by address inside a common-name block.
  - matches with no address (68%) or missing address parts (68%): these need a name-only key.
  - India 68% vs US 89%.
- **The matcher's worst case was matches with no address**: 68% are candidates but only 37% were predicted.
  Same-name decoys with no address outnumber true ones 52k to 22k among exact-name candidates, and the model
  had no way to tell a unique name from a common one. How many S1s share the candidate's name settles most of it
  (75% of candidates whose name only one S1 has are true, 5% when 10+ S1s share it).

## What changed (kept because val F0.5 went up)

| Change | Val F0.5 |
|--------|----------|
| baseline (main, 46 features) | 0.8783 |
| + `cn_s1_freq`, `cn_cand_freq`, `s1n_cand_freq` (how many S1s / S2+S3 records share the candidate's and the S1's core name) and `sk_ratio`, `sk_tsr` (sound-skeleton similarity of the core names) | 0.8797 |
| + Tamil / Bengali / Odia / Malayalam / Punjabi spellings of Private and Limited in `LEGAL_CANON` (NORM_VERSION 3) | 0.8798 |
| + stage 2 (`train2`) on top | 0.8815 (US 0.9434, India 0.7894) |

The legal-word fix adds only +0.0001 on its own (within noise), but it's a plain cleaning fix: "piraivet limitet"
etc. were left in S2/S3 core names about 180k times, which also hurts name-keyed blocking. NORM_VERSION 3 means the
normalized caches get rebuilt once (about 5 minutes).
