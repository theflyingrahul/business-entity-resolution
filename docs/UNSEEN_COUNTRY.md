# France (a country we never train on)

France is about 15% of the test S1s and has no training data. Our val score only covers US and India,
so it says nothing about how the matcher does on France.

Wang & Zhang, "Pre-trained Language Models for Entity Blocking: A Generalization Study" (NAACL 2024)
shows the same problem for blocking: methods tuned on one dataset (Sparkly, TF-IDF with tuned settings)
drop a lot on another one, while models trained with noise augmentation and hard negatives (Sudowoodo,
Contriever) hold up best. The same thing can happen to our matcher and its threshold.

## Measuring it: leave one country out

We have two labelled countries, so we can pretend one of them is France.

```bash
cd code/business_entity_resolution/src
python -m er.pipeline train --name v1                            # normal model (US + India)
python -m er.pipeline train --name loco_us --train-countries US  # India is "unseen"
python -m er.pipeline train --name loco_in --train-countries India
```

Training with `--train-countries` only fits on those countries, and early stopping and threshold tuning
only look at their val S1s, so the left-out country stays unseen. Each run prints F0.5 per country (each
with its own best threshold). **Unseen-country drop** = India's F0.5 in `loco_us` minus India's F0.5 in `v1`.
It estimates what France costs us. Same for US with `loco_in`.

## Results (25 Sep, real data)

Setup: shared `candidates_temp` candidates, 100k train S1s per run, the same 30k val S1s per country
(hash split, seed 0 sample). Trained on both countries = in-distribution; trained on the other one = unseen.

| val country | trained on both | trained on the other only | drop |
|---|---|---|---|
| India | 0.782 | 0.727 (US only) | **-5.5 pts** |
| US | 0.936 | 0.924 (India only) | -1.2 pts |

- The drop is almost all precision on decoys. The US-only model predicts something for 15.6% of India's
  no-match S1s, against 3.1% for the model that saw India (precision 0.945 vs 0.990).
- A different threshold for the unseen country barely helps (+0.0002 India, +0.001 US), and the best one
  moves up for US and not for India. **So France keeps the global threshold / decision.**
- The India decoys that fool the US-only model are near copies of the true match with one extra name word
  ("nav hotels" -> "nav hotels holdings", "... ventures", "... infratech") and/or a house number the S1
  doesn't have ("no 53 ...", "h no 72 ..."). token_set_ratio and the core name (which drops "holdings",
  "group") don't see the extra word.
- Features for that (`n_extra_c`, `n_missing_c`, `num_extra_c`, `num_missing_c`, `hnum_c_only`,
  `hnum_s1_only`): India unseen 0.727 -> 0.730, US unseen 0.924 -> 0.925, both-countries model +0.001.
  Small but in every run, so they're kept. (Measured before main had the IDF features; full-val numbers on
  top of main are in docs/EXPERIMENTS.md.)
- Sudowoodo-style synthetic decoys (copy a true match, add a random name word and/or change or add a house
  number, add it as a negative, 30% of positives): worse everywhere, -0.2 to -0.6 pts. It raises precision
  on the unseen country (0.954 -> 0.972) but costs more recall (0.624 -> 0.603), because real matches
  also differ by a word or a number. Dropped.
- Takeaway: training on more varied countries is what transfers (India -> US loses little). For France we
  can't get labels, so expect it to score a few points below US/India.

## Next

- The multilingual cross-encoder thread: the paper's point is that pretrained models transfer better than
  tuned string similarity, so its score is worth checking with `--train-countries` too.
