# Overnight summary (27 Sep)

## Batch 1: unseen-country threshold calibration and competition-feature transfer (stage 1)

```
train unseen                   features  seen_F  seen_t  unseen_F_seen_t  rate_t  unseen_F_rate_t  best_t  unseen_F_best_t  matches_per_S1_seen  unseen_rate_at_seen_t
   US  India e8 feats (no style + comp) 0.98409   0.725          0.89570   0.325          0.89718   0.450          0.89824                3.326                  3.035
   US  India          no style, no comp 0.98176   0.775          0.90031   0.350          0.90143   0.550          0.90427                3.308                  3.018
India     US e8 feats (no style + comp) 0.98138   0.800          0.97265   0.725          0.97194   0.825          0.97279                3.321                  3.290
India     US          no style, no comp 0.97876   0.775          0.96865   0.625          0.96716   0.775          0.96865                3.319                  3.255
```

## Batch 2: address-uniqueness counts (e9 = e8 + 5 address count features)

train S1 addr shared: 0.0691 hkey shared: 0.3618
test S1 addr shared: 0.073 hkey shared: 0.4352
  "val_f05": 0.98346,
  "threshold": 0.725,
  "val_f05": 0.98936,
  "threshold": 0.75,
```
all    e9 - e8 = +0.00026  (95%: +0.00007 .. +0.00044, n=65,957)
US     e9 - e8 = +0.00012  (95%: -0.00011 .. +0.00035, n=39,548)
India  e9 - e8 = +0.00047  (95%: +0.00015 .. +0.00079, n=26,409)
```

## Conclusions (05:50)
- Rate-matching the unseen country's threshold (label-free) helps when that country is under-matched: US->India
  predicted 3.04 matches/S1 vs 3.33 seen, rate-matched threshold +0.0015 (oracle +0.0025, optimum between the two).
  When not under-matched (India->US 3.29 vs 3.32) it changes little (-0.0007). France is under-matched (0.939 of
  the rate vs ~0.97 for US/India) -> lower France threshold supported; sub17 (France 0.5) safer than sub18 (0.3).
- Competition features and an unseen country: -0.005 for US->India (different script), +0.004 for India->US
  (Latin, closer to France). Keep them (e8/e9) for France.
- e9 = e8 + address counts: val 0.98936, +0.00026 (95%: +0.00007..+0.00044). Test files sub19_e9_t085 and
  sub20_e9_fr050 (France 0.5).
- Suggested upload order: sub19_e9_t085 -> sub20_e9_fr050 (France-only difference) -> depending on the result,
  sub18-style France 0.3 on e9 or back to 0.75 -> final pick.

## Rate sanity check on e9 (06:25) -> e9 REJECTED for test
Predicted matches per S1 on test / 3.46: e8 t0.85 US 0.973 (= val 0.972), e9 t0.85 US 0.990. The address counts are
raw per-country counts and the test US pool is half of train US, so addresses look rarer on test and e9 over-accepts
(likely decoys). Val (same pool as train) can't see this. Use e8 files. (A pool-size-normalized version could be tried.)

## Final recommendation for 27 Sep uploads
1. sub16_e8_t085.tsv   2. sub17_e8_fr050.tsv (France-only change)   3. sub18_e8_fr030.tsv or sub15_e8.tsv   4-5. final pick.
