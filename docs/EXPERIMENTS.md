# Experiments

Write down what you tried and the validation score, even if it didn't work.
Mention which train S1 ids you held out (seed / split) so the scores are comparable.

| Date | Who | Branch | What I tried | Blocking recall | Val F0.5 | Notes |
|------|-----|--------|--------------|-----------------|----------|-------|
| 25 Sep | Vaibhav | main 28e49c6 | temp blocker + LightGBM v1 (34 features), trained on 20k train S1 | 81.2% | 0.878 | quick test, threshold 0.675 |
| 25 Sep | Vaibhav | main 28e49c6 | same, trained on 400k train S1 | 81.2% | 0.882 | 20x more data only +0.004, blocking is the limit. threshold 0.675 |
| 25 Sep | Vaibhav | local scratch | blocker v2: rare-word keys (single name words, address number + rare word, rare word pairs), scored by rarity, top 50 | 93.5% (US 96.7%, India 88.6%) | - | was 81.3%. 36.8 cands per S1. top 20 already gives 91.5% |
| 25 Sep | Rahul | claude/cross-source-agreement-j8jsse | rerun of main's v1 (400k train S1) on the shared stand-in candidates (dev_candidates.py) | 80.5% | 0.8760 | baseline for the rows below, threshold 0.675. perfect matcher on these candidates = 0.891 |
| 25 Sep | Rahul | claude/cross-source-agreement-j8jsse | stage 2 on stage-1 score + in-S1 rank/gaps + agreement with the other source's and same source's best candidates, fit on 270k train S1s stage 1 never saw | 80.5% | 0.8778 | US 0.938 -> 0.940, India 0.783 -> 0.785 |
| 25 Sep | Rahul | claude/cross-source-agreement-j8jsse | same + stage 1's own 34 features in stage 2 (`train2`) | 80.5% | 0.8785 | ablation: stage 2 on stage-1 score only 0.8759, + in-S1 rank/gaps 0.8761, so the agreement features carry the gain. a second "only predict if the S1's best score >= t" threshold never helped |
| 25 Sep | Vaibhav | main b0be31c | blocker v2 candidates + LightGBM (34 features, before the idf features), 300k train S1 | 93.4% (val) | 0.956 | holdout 0.955 (US 0.973, India 0.929, no-match S1s 0.966), best possible 0.973. threshold 0.70. was 0.882 with blocker v1 |
| 25 Sep | Rahul (Claude) | claude/cross-encoder-feature-a7q03k | two-stage LightGBM + char-level cross-encoder (CPU, from scratch, 50k hard pairs) on the uncertain band | 81.0% (dev candidates, 40k val S1) | 0.8734 | stage 1 0.8733, stage 2 without CE 0.8729. CE AUC on band 0.59 vs stage 1 0.86: too weak, no lift. mDeBERTa run on GPU pending |
| 25 Sep | Rahul (Claude) | claude/cross-encoder-feature-a7q03k | two-stage LightGBM + mDeBERTa-v3-base cross-encoder (307k hard pairs, 1 epoch, RTX 5000 Ada, 18 min) scored on the uncertain band (2.7% of pairs) | 80.8% (dev candidates, all 220k val S1) | 0.8810 | stage 1 (main's v1 model, 34 features, blocker v1 stand-in candidates) 0.8745, stage 2 without CE 0.8742. India 0.7742 -> 0.7824, US 0.9419 -> 0.9472. CE AUC on band 0.924 vs stage 1 0.855 |
| 25 Sep | Rahul | claude/project-thread-e7id03 | leave one country out (100k train S1s, 30k val S1s per country) | - | India unseen 0.727 vs 0.782 seen; US unseen 0.924 vs 0.936 | unseen country = mostly false positives on decoys; its own threshold doesn't help. docs/UNSEEN_COUNTRY.md |
| 25 Sep | Rahul | claude/project-thread-e7id03 | synthetic decoy negatives (30% of positives) | - | -0.002 to -0.006 everywhere | more precision, less recall, dropped |
| 25 Sep | Rahul | claude/project-thread-e7id03 | main 134985c + 6 extra-word / extra-number features, 400k train S1s, full val | 80.5% | 0.8783 | main on the same machine and candidates: 0.8772. India 0.786, US 0.940 |
| 25 Sep | Vaibhav | main | v2 candidates + 46 features (Rahul's idf and extra-word features), 300k train S1 | 93.4% | 0.9586 | was 0.9559 with 34 features. India 0.934, US 0.976. expected-F decision 0.9584, not better than the threshold (0.75) |
| 25 Sep | Vaibhav | main | same + Rahul's stage 2 (train2, 270k other train S1) | 93.4% | 0.9614 | +0.0028 over stage 1, threshold 0.675 |
| 25 Sep | Rahul | claude/edge-case-eval-i193p1 | edge-case breakdown (docs/EDGE_CASES.md), then 5 features for the worst matcher cases: how many S1s / S2+S3 records share the candidate's core name (no-address matches) and sound-skeleton name similarity (transliteration) | 80.5% | 0.8783 -> 0.8797 | 400k train S1s, full val. matches with no address: match recall 0.372 -> 0.417. matcher-rejected true pairs 17,078 -> 14,798, false matches 2,832 -> 2,532 |
| 25 Sep | Rahul | claude/edge-case-eval-i193p1 | same + Tamil/Bengali/Odia/Malayalam/Punjabi spellings of Private/Limited (NORM_VERSION 3) | 80.5% | 0.8798 | India 0.7876, US 0.9417. +0.0001 is noise, kept as a cleaning fix |
| 25 Sep | Rahul | claude/edge-case-eval-i193p1 | stage 2 (`train2`) on top of the model above | 80.5% | 0.8815 | stage 1 0.8798. US 0.9434, India 0.7894. main's stage 2 was 0.8793 |
| 25 Sep | Rahul | claude/edge-case-eval-i193p1 | same matcher + stage 2 retrained on fused candidates (BM25 + blocker keys + India name skeleton, 20 per S1, er/paper_blocking/fuse.py) | 95.3% | 0.9716 | model pr11_s2 |
| 25 Sep | Rahul | claude/edge-case-eval-i193p1 | stage 1 retrained on fine-tuned multilingual-e5-small candidates (20 per S1) | 98.6% (all train S1s) | 0.9822 | model e5 (branch claude/pr11-models). SPLADE + e5 fusion reaches 99.2% @20 on a 20k val sample |
| 25 Sep | Vaibhav | main | blocker + indian-script word table (521 words learned from train pairs, e.g. phud -> food) | 93.6% (val) | - | India 88.5 -> 89.1%, small gain |
| 25 Sep | Vaibhav | main | + combined keys: name word + rare address word, name start (7 letters, no spaces) | 95.1% (val) | - | India 91.3%, US 97.6%, 42.8 cands per S1 |
| 25 Sep | Vaibhav | main a40959a | + address number + name word | 96.4% (val) | - | India 94.0%, US 98.0%, 45.3 cands per S1, top 30 already 95.9% |
| 25 Sep | Vaibhav | local | new blocker (96.4%) + 3 new features (made-up name words, initials, translated name) + stage 2, 200k train S1 (dev sets) | 96.4% | 0.9753 | same dev val S1s as before: +0.0142 (95%: +0.0134..+0.0150), India 0.937 -> 0.964, US 0.977 -> 0.983. was 0.9611 |
| 25 Sep | Vaibhav | local | ablation: e1 stage 1 without the 3 new features | 96.4% | 0.9717 | the 3 features add +0.0010 (95%: +0.0006..+0.0013), India +0.0020 |
| 25 Sep | Vaibhav | local | blocker top 75 instead of 50 | 96.8% (val) | - | +0.3% recall, 64.3 cands per S1 (+42% pairs). use for the final run |
| 25 Sep | Vaibhav | main 982390e | + name uniqueness features (S1s / S2+S3 records sharing the core name), stage 2, dev sets | 96.4% | 0.9765 | +0.0012 over e1 (95%: +0.0008..+0.0016). full run adds top-75 candidates and more train S1s, expect ~0.980 |
| 26 Sep | Vaibhav | local | + 25 style features of the candidate record (decoys are written differently: record-only AUC 0.78), stage 1 | 96.4% | 0.9758 | +0.0023 over e2 stage 1 (95%: +0.0019..+0.0026), India +0.0032 |
| 26 Sep | Vaibhav | main 2cb2dd1 | e4: style + Rahul's 5 new features + norm v3, stage 2 | 96.4% | 0.9778 | +0.0014 over e2 (95%: +0.0010..+0.0017). Rahul's 5 features alone ~0 |
| 26 Sep | Vaibhav | local | S1-level any-match gate on top of e4 (tuned on half of val, scored on the other half) | 96.4% | 0.9778 | -0.00003, no gain, dropped |
| 26 Sep | Vaibhav | local | e5: e4 + 7 competition features (how well the candidate fits the other S1s that also have it: best name/address similarity, same house number / identical name elsewhere, gap to own S1), stage 2 | 96.4% | 0.9785 | +0.0006 over e4 (95%: +0.0003..+0.0009), stage 1 +0.0011, India +0.0011. Not in the pipeline yet (needs test competitor summaries) |
| 26 Sep | Vaibhav | local | fusing Rahul's SPLADE+e5 top 20 with our key blocker (RRF, weights 1 / 0.5) | 99.35% @40 (val) | - | spladee5 alone 99.18% @20 (US 99.49, India 98.71), keys3 96.45% @45. @20 99.18, @30 99.32, @50 99.36. Same recall and score distribution on train and val buckets, so no leak from the retriever training |
| 26 Sep | Vaibhav | local | local Qwen3-4B (Apache, zero-shot yes/no probability) on 1000 uncertain val pairs (0.05 < p < 0.95) | - | - | AUC 0.574 vs LightGBM 0.802, averaging the two 0.741. Dropped |
| 26 Sep | Vaibhav | local | e7: e6 + cross-encoder (mDeBERTa-v3-base fine-tuned on 1.48M train pairs, Kaggle T4 x2) as stage-2 features (logit, rank and gap to the best inside the S1), only for pairs with stage-1 p in 0.01-0.99 | 99.35% | 0.9883 | +0.0038 over e6 (95%: +0.0035..+0.0042), US +0.0031, India +0.0050. Cross-encoder alone beats stage-1 LightGBM on the uncertain pairs (AUC 0.941 vs 0.929). threshold 0.725 |
| 27 Sep | Vaibhav | local | e9: e8 + 5 address-uniqueness counts (S1s sharing the S1's address / house number + street, S1s and S2+S3 records sharing the candidate's address) | 99.35% | 0.9894 | +0.00026 over e8 (95%: +0.00007..+0.00044), India +0.0005. Not used: on test it predicts 0.990 of the true match rate for US vs 0.972 on val (the counts shift with pool size, test US is half of train US) |
| 27 Sep | Vaibhav | local | unseen-country tests for France (fresh/loco2.py): threshold chosen by matching the seen country's matches per S1 (label-free) | - | - | US->India: unseen F 0.8957 at the US threshold, 0.8972 rate-matched, 0.8982 best. India->US (not under-matched): no gain. Competition features: -0.005 US->India, +0.004 India->US |
| 27 Sep | Vaibhav | local | e8: e7ns + 7 competition features (how well the candidate fits the best OTHER S1 whose key-blocker list has it: name / address / both similarity, same house number or identical name elsewhere, gap to own S1), summaries built the same way on train and test (scratch/fresh/comp2.py) | 99.35% | 0.9891 | +0.00085 over e7ns (95%: +0.0006..+0.0011), US +0.0008, India +0.0009. Targets records that could belong to another S1 (French S1s share addresses 2-3x more often) |
| 26 Sep | Vaibhav | local | e7ns: e7 without the 25 style features | 99.35% | 0.9883 | same as e7 (-0.00003, 95%: -0.00025..+0.00019), +0.0051 over e6ns. With the cross-encoder the style features add nothing, and they hurt an unseen country, so e7ns is the final model for every country. threshold 0.75 |
| 26 Sep | Vaibhav | local | e6ns: e6 without the 25 style features (for France: leave-one-country-out US->India 0.886 -> 0.900 without them, India->US 0.968 -> 0.969) | 99.35% | 0.9831 | -0.0013 vs e6 on US/India, used for France only |
| 26 Sep | Vaibhav | local | e6: e4 recipe on fused candidates (Rahul's SPLADE+e5 top 20 + our key blocker, RRF weights 1 / 0.5, top 40), stage 2 | 99.35% | 0.9845 | +0.0066 over e4 (95%: +0.0060..+0.0072). US +0.0005, India +0.0158. stage 1 0.9825, threshold 0.70 |
| 26 Sep | Rahul | claude/matcher-e5 | pr11 recipe retrained on SPLADE + e5 candidates, 1.45M train S1s, stage 2 (se5_full) | 99.2% | 0.9855 (holdout) | same as 1M train S1s: more LightGBM data adds nothing |
| 26 Sep | Rahul | claude/matcher-e5 | + `--rescore` stage 2 features and mDeBERTa-v3 cross-encoder on the uncertain band (ce_se5_rs, scripts/jobs/ce_run.sh) | 99.2% | 0.9883 (holdout) | LB 0.982 (submission 6) |
| 26 Sep | Rahul | claude/matcher-e5 | synthetic S2/S3 pairs for an unseen country (scripts/synth_country.py), tested with US left out: stage 1 on India only vs India + 100k synthetic US | - | real US 0.9713 -> 0.9531 | hurts (precision 0.990 -> 0.971), dropped. An unseen country loses ~0.012 |

## Test vs train (26 Sep, Vaibhav)

- Test has ~25% more S2/S3 records per S1 than train in every country (S2 2.71-2.86 vs 2.28 per S1), but our
  predicted true matches per S1 on test are the same as train's truth, so the extra records are decoys: about 1.9x
  the decoys per S1. Decoys are one-off records (2% share name + house number with another decoy, 52% of true
  copies do with a copy of the same S1).
- More decoys push true matches down the candidate list. Counting every val decoy 2x: recall@20 95.3 -> 94.2%,
  @50 96.4 -> 95.8% (key blocker). So on test keep more candidates per S1 than val suggests.
- France probe (sub4 with France empty, docs/SUBMISSIONS.md): France F0.5 ~0.94 (0.90-0.97), US+India ~0.978.
  France is most of the usual val -> LB gap. sub4 and sub6 disagree on 29% of French S1s vs 9% of US ones.
- A candidate with exactly the S1's name and an empty address is true 97% of the time when only one S1 has that
  name, and about 1/k when k S1s share it (it's a copy of one of them). French S1s share an address 2-3x more often
  than US/India ones (15% vs 5-7%).

## Blocking results (Shubham)

Full scale: 110,341 validation S1s against all 10.3M train S2+S3. Macro recall = recall per S1 then averaged,
micro recall = share of all true pairs found (what `er.metrics.blocking_recall` gives, the one we used above),
full-recall rate = share of S1s where every true match was found.

| # | Method | Variant | Macro recall | Micro recall | Full-recall rate | Avg cands per S1 |
|---|---|---|---|---|---|---|
| 1 | Exact | union of all exact keys | 0.621 | 0.623 | 0.248 | 49.2 |
| 2 | Blocking keys | name_prefix3 (best recall) | 0.849 | 0.850 | 0.636 | 17,873 |
| 2 | Blocking keys | country+name_prefix5 (main) | 0.825 | 0.825 | 0.586 | 5,932 |
| 3 | Multi-pass | union of name passes (A, C, E) | 0.863 | 0.864 | 0.677 | 18,075 |
| 3 | Multi-pass | union of address passes (B, D) | 0.703 | 0.703 | 0.443 | 5,977 |
| 3 | Multi-pass | union of all passes (A-E) | 0.966 | 0.966 | 0.907 | 24,030 |
| 4 | Sorted neighborhood | name_sorted + address, window 50 (main) | 0.763 | 0.764 | 0.498 | 99.1 |
| 4 | Sorted neighborhood | name_sorted + address, window 200 (best) | 0.808 | 0.809 | 0.552 | 398.9 |
| 5 | Q-gram | char-2 Jaccard, K=50 | 0.892 | 0.894 | 0.744 | 50 |
| 5 | Q-gram | char-3 Jaccard, K=50 | 0.929 | 0.930 | 0.815 | 50 |
| 5 | Q-gram | char-4 Jaccard, K=50 | 0.929 | 0.930 | 0.814 | 50 |
| 6 | Canopy | loose 0.7 / tight 0.9 | 0.692 | 0.693 | 0.350 | 3.2 |
| 6 | Canopy | loose 0.6 / tight 0.9 | 0.812 | 0.813 | 0.534 | 4.8 |
| 6 | Canopy | loose 0.5 / tight 0.8 (main) | 0.893 | 0.894 | 0.705 | 11.4 |
| 6 | Canopy | loose 0.4 / tight 0.8 | 0.945 | 0.946 | 0.839 | 55.0 |
| 7 | TF-IDF | word, name + address, K=50 | 0.960 | 0.961 | 0.884 | 50 |
| 7 | TF-IDF | word, name only, K=50 | 0.663 | 0.663 | 0.365 | 50 |
| 7 | TF-IDF | char-3, name + address, K=50 | 0.942 | 0.943 | 0.851 | 50 |
| 8 | BM25 (general) | Lucene k1=1.2, b=0.75, K=50 | 0.954 | 0.954 | 0.865 | 50 |
| 9 | Dense ANN | multilingual-e5-small (zero-shot), K=50 | 0.961 | 0.961 | 0.888 | 50 |
| 10 | Hybrid | exact + BM25 + dense, K=50 each | 0.981 | 0.981 | 0.942 | 131.4 |
| 10 | Hybrid | exact + char-3 TF-IDF + dense, K=50 each | 0.976 | 0.976 | 0.930 | 130.5 |
| 10 | Hybrid | **exact + BM25 + char-3 TF-IDF + dense, K=50 each** | **0.983** | **0.983** | **0.947** | 155.4 |

For comparison, Vaibhav's blocker v2 (rare-word keys, top 50) is 0.935 micro recall at 36.8 cands per S1 on the
full val split, and Rahul's BM25 (paper) 0.942 at 50 on 20k val S1s.

26 Sep update (Shubham, as reported; files not merged yet):

| Option | Avg cands per S1 | Recall | Missed pairs |
|---|---|---|---|
| e5 v2 @50 | 50 | 0.9907 | ~3,540 |
| e5 v2 @100 + hop | 110 | 0.9951 | ~1,860 |
| e5 v2 @50 + char-3gram x3 | 166 | 0.9981 | ~720 |
| full pool (@100 + hop + char-3gram x3) | 224 | 0.9989 | ~420 |

Paper methods, smoke test only: 500 val S1s against a ~100K record subsample (about 1% of the real corpus), K=50.
Recall looks much higher than it will be at full scale, so don't compare these with the table above.

| Method | Macro recall | Micro recall | Full-recall rate |
|---|---|---|---|
| SPLADE (fine-tuned) | 0.988 | 0.989 | 0.964 |
| BM25-paper | 0.982 | 0.985 | 0.956 |
| Contriever (fine-tuned) | 0.980 | 0.978 | 0.930 |
| ColBERT (fine-tuned) | 0.970 | 0.973 | 0.915 |
| Contriever (zero-shot) | 0.939 | 0.938 | 0.820 |
| Sparkly Auto | 0.931 | 0.932 | 0.799 |
| Sudowoodo | 0.904 | 0.905 | 0.753 |
| DeepBlocker | 0.637 | 0.636 | 0.374 |
