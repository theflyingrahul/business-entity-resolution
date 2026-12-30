# ML Challenge 2026: Business Entity Resolution Solution

**Team Name:** ASPIRES
**Team Members:** Vaibhav KE, Shubham Thakur, Pon Rahul Murugaraj
**Submission Date:** 27 Sep 2026 (final upload: sub16, leaderboard 0.98507)

---

## 1. Executive Summary

We did it as blocking + matching. Candidates come from our own key blocker plus a fine-tuned SPLADE and a fine-tuned
multilingual-e5-small retriever, fused by rank (top 40 per S1, 99.35% of true pairs kept on our val). Then a
two-stage LightGBM scores every pair, and a fine-tuned mDeBERTa cross-encoder re-reads the pairs LightGBM is unsure
about. Each S2/S3 record goes to at most one S1 and a threshold decides. Our val F0.5 is 0.9889, leaderboard 0.98507.

---

## 2. Methodology

### 2.1 Problem Analysis

Things we found in the data that ended up mattering:

- S1 is clean, all the noise is in S2/S3: typos, legal words added/dropped/short (Pvt vs Private, SARL, Inc),
  words swapped, punctuation, a website or a made-up word instead of the name, Indian names written in Hindi /
  Tamil / Bengali etc., missing or reordered address parts, house numbers with zeros in front, cut short or as ranges.
- Every S2/S3 record belongs to at most one S1. About a quarter of them match nothing, they are decoys. The decoys
  are one-off "sister" records of some S1: house number shifted a bit, one name word changed, or another business
  at the same address. Only 2% of decoys share name + house number with another decoy, vs 52% of true copies with
  another copy of the same S1, so decoys are not hidden entities with their own copies.
- House number is the best decoy killer (same in 71% of true pairs, 2.6% of name look-alike decoys).
- A record with exactly the S1's name and no address is a true match 97% of the time if only one S1 has that name,
  and about 1/k if k S1s share it (it's a copy of one of them). So we count how many S1s / records share a name.
- Test is different from train. It has about 1.9x the decoys per S1 (our predicted matches per S1 on test are the
  same as train's true rate, but there are more records), which pushes true matches down the candidate lists. And
  it has France (15% of test S1s) with no labels at all.

### 2.2 Solution Strategy

**Approach Type:** Blocking + two-stage gradient boosting + cross-encoder on the uncertain pairs
**Core Innovation:** fusing learned retrievers with a rule-based blocker; features built around how the data
generator makes decoys (house number relation, name frequency, "who else could this record belong to"); using the
cross-encoder only where LightGBM is unsure; checking every choice for a new country with a leave-one-country-out test.

How we validated: train S1s are split by a hash of the id (80% train / 10% val / 10% holdout). An S1 always keeps
its true matches, and candidates always come from the full S2/S3 pool like on test. We score the exact macro F0.5
over all val S1s (also the ones with no match) and compare ideas on the same 65,957 val S1s with a paired 95%
interval. Each model part trains on its own group of train S1s (stage 1: 198k, stage 2: 110k others, cross-encoder:
200k others), so nothing is scored by a model that saw it.

---

## 3. Candidate Generation (Blocking)

- **Key blocker (ours).** Normalize first: lowercase, NFKC, anyascii for Indian scripts plus a word table we learned
  from train pairs (e.g. "phud" -> food), legal words to one form, street types (Road/Rd, R./Rue), states and French
  departments to one form, house number pulled out. Keys per record: sorted core name, house number + street word,
  name without spaces (websites), first name words, rare name words, name word + rare address word, house number +
  name word. Keys shared by too many records are dropped, candidates ranked by the rarity of the keys they share,
  top 50, same country only. 96.4% recall on val.
- **SPLADE** (trained from distilbert-base-multilingual-cased, Apache 2.0) and **multilingual-e5-small** (MIT),
  both fine-tuned by Pon Rahul on train-split S1s only, fused to top 20: 99.2% recall. Same recall and scores on
  train and val S1s, so no leak from the retriever training.
- **Fusion:** reciprocal rank fusion of the retriever list (weight 1) and the key blocker (weight 0.5), top 40.
- **Candidate pairs generated:** 67.4M on test (about 39 per S1). Val recall **99.35%** (the union of all sources
  is 99.38%, so the fusion loses almost nothing).
- **How we made sure true matches are not lost:** the sources fail on different things (dense finds transliterated
  names, name keys find records with no address, address keys find made-up names), and we keep more candidates
  than val needs because test's extra decoys push true matches down. We checked it by counting each val decoy twice
  in the ranking: recall@20 drops about 1 point, recall@40 much less.

---

## 4. Matching Model

**Features used (64 in stage 1):**
- Name features: token set / sort ratio, ratio, partial ratio, Jaro-Winkler (normalized and core name), idf weighted
  word overlap, words only one side has, made-up words (not in any S1 name), initials / acronyms, similarity through
  our Indian-script word table, sound skeleton similarity (transliterations), dba/aka names, name without spaces.
- Address features: token set / sort ratio, house number same / cut short / log difference, overlap of all numbers,
  idf weighted overlap, empty address, numbers only one side has.
- Other: how many S1s and S2/S3 records share the S1's / candidate's name; fused block score, rank, number of
  candidates, gap to the S1's best candidate; 7 **competition** features = how well the candidate fits the best
  *other* S1 that also got it (name / address / both similarity, same house number or same name elsewhere, gap).

**Model type:**
- Stage 1: LightGBM on the 64 features.
- Cross-encoder: microsoft/mdeberta-v3-base (MIT, 280M params) reading "name | address" of both records as raw text,
  fine-tuned 1 epoch on 1.48M pairs (all true matches + the 4 hardest decoys of 200k train S1s) on Kaggle 2x T4
  (3.6 h). Used only on pairs with stage-1 p between 0.01 and 0.99 (about 3% of pairs). On those pairs it beats
  stage 1 alone (AUC 0.941 vs 0.929).
- Stage 2: LightGBM on the stage-1 probability and features, the S1's candidate list (rank, gap to the best),
  agreement between the S1's best S2 and best S3 candidates (true copies of one S1 look alike), and the
  cross-encoder score, its rank and gap inside the S1. Trained on S1s stage 1 never saw.

**Threshold selection method:** each S2/S3 record only goes to its best-scoring S1, then pairs with p >= 0.85 are
matches. 0.75 was best on val, but the curve is flat (0.85 costs 0.0002 on val) and the stricter one is safer with
test's extra decoys.

**France (not in train):** we faked an unseen country by training on US only and scoring India (and the other way).
The 25 features about how the candidate record is written (casing, brackets, "null" etc.) helped the seen country but
cost 0.014 on the unseen one, so they are out (with the cross-encoder they add nothing on val anyway). The competition
features helped the unseen Latin-script country (+0.004), so they stay. Two uploads that only changed the French rows
showed a French threshold of 0.5 vs 0.85 makes no difference, so one threshold for everyone.

---

## 5. Results & Error Analysis

- **F_0.5 Score (macro):** 0.9889 on our val (65,957 S1s), 0.98507 on the leaderboard.

| what we added | val F0.5 | leaderboard |
|---|---|---|
| key blocker v2 (93.5% recall) + LightGBM | 0.956 | 0.946 |
| better key blocker (96.4%) + stage 1 | 0.9736 | 0.967 |
| + stage 2, candidate style features | 0.9778 | - |
| fused SPLADE + e5 + key blocker (99.35%) | 0.9845 | - |
| + cross-encoder in stage 2, no style features | 0.9883 | 0.98462 |
| + competition features, threshold 0.85 (**final**) | **0.9889** | **0.98507** |

- **Common false positives (wrong merges):** sister decoys that only differ by a close house number (331 vs 333) or
  one extra name word ("... Holdings"), and same-name records with no address when several S1s have that name.
- **Common false negatives (missed matches):** copies with no address whose name belongs to several S1s. That's about
  40% of what's left and we think it can't be solved: we checked if the full name or how many copies each S1 already
  has points to the owner, and both are at chance level. Then made-up names at an address other businesses also use,
  house number edits on true copies that look like decoy shifts, and the 0.65% of true pairs no retriever found.

---

## 6. Conclusion

First recall was the problem (81% -> 99.35% by fusing learned retrievers with our key blocker), then the decoys. The
features that worked describe how the generator makes decoys, and the cross-encoder handles the messy text. The
biggest lesson for us was that val alone can fool you for a new country or a shifted test set, so we tested
transfer on purpose (unseen country, label-free rate checks) and dropped things that only helped on val.

---

## Appendix

### A. Code Artefacts

Everything is in `code/business_entity_resolution/`. `run_final.sh` runs the whole thing in order and writes
`output/matching_results.tsv` and `output/candidate_pairs.tsv` (the README has the steps, hardware and timings).
Main parts: `src/er/normalize.py`, `blocking.py` (key blocker), `paper_blocking/` (SPLADE, e5, fusion),
`features.py`, `model.py`, `rescore.py` (stage 2), and `src/er/final/` (final run: dev-set training, cross-encoder
training and scoring, competition features, test scoring, output files).

### B. Additional Results

`code/business_entity_resolution/experiments/` has our full experiment log (every idea with its val score, also the
ones that didn't work), the submission history, the edge case tables and the analysis scripts. Some things we tried
and dropped: a local LLM (Qwen3-4B) as a zero-shot judge (AUC 0.57 vs 0.80 for LightGBM on the hard pairs),
expected-F decision rules, an "any match" gate per S1, averaging several matchers, address frequency counts (better
on val but they shift with the pool size on test), a lower French threshold.

Compute: laptop (16 cores, 16 GB RAM, RTX 3050 4 GB) for most of it, Kaggle 2x T4 for the cross-encoder training,
an RTX A6000 for SPLADE / e5. No external data or APIs, all models MIT or Apache 2.0 and at most 280M parameters.
