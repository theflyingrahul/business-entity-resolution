# Submissions

Max 5 per day for the whole team (25-27 Sep). Add a row every time someone submits on the portal.
Put the commit hash so we know which code made it (they asked us to keep version history).

| # | Date | Who | Commit | What changed | Val F0.5 | Leaderboard score | Notes |
|---|------|-----|--------|--------------|----------|-------------------|-------|
| 1 | 25 Sep | Vaibhav | b0be31c | blocker v2 (rare-word keys, 93.5% recall) + LightGBM, threshold 0.70 | 0.956 | 0.946 | holdout 0.955. first upload (v1, val 0.882) failed on the portal so this is the first one scored |
| 2 | 25 Sep | Vaibhav | f009ed9 | blocker with combined keys + indian-script word table (96.4% recall), 52 features, stage 1 only (no time for stage 2 before midnight), 200k train S1 | 0.9736 | 0.967 | model models/sub3, file sub3_e2_stage1.tsv |
| 3 | 25 Sep | Rahul | 3e62fc1 | edge-case matcher, stage 1 + stage 2 (pr11_s2, trained on fused 95.3% candidates) run on fine-tuned e5 test candidates (20 per S1) without retraining | 0.9716 | 0.972 | file sub4_rahul_e5.tsv, models on branch claude/pr11-models |
| 4 | 26 Sep | Rahul | ? | fine-tuned e5 candidates (20 per S1) + matcher retrained on them + stage 2 | holdout 0.9847 | 0.968 | holdout much higher than LB (gap 0.017 vs ~0.007 before): likely leak, e5 fine-tuned on S1s the matcher/holdout also use. file sub5_rahul_retrained_on_e5matcher.tsv |
| 5 | 26 Sep | Vaibhav | - | probe: sub4 with every France row empty, to measure France alone | - | 0.84 | France F0.5 ~0.94 (0.90-0.97, LB shows 2 decimals), US+India ~0.978. France is most of the val->LB gap |
| 6 | 26 Sep | Rahul | claude/matcher-e5 | SPLADE + e5 candidates (20 per S1), LightGBM stage 1 + stage 2 with the rescore features (in-S1 competition, cross-source agreement, cross-encoder rank) + mDeBERTa-v3 cross-encoder on the uncertain band (model ce_se5_rs) | holdout 0.9883 | 0.982 | LB about 0.006 under holdout, likely France. file sub9_rahul.tsv |
| 7 | 26 Sep | Vaibhav | 2548ed1 | e7ns: fused candidates (SPLADE+e5 top 20 + key blocker, RRF, top 40) + two-stage LightGBM without style features + cross-encoder (mDeBERTa) in stage 2, one model for all countries, threshold 0.75 | 0.9883 | **0.984624** | best so far. file sub10_e7ns.tsv. same val level as sub9 (0.9883), +0.0025 on LB. 62k fewer matched pairs than sub9, 40k of them in France: the stricter model (no style features, fused candidates) paid off |
| 8 | 26 Sep | Shubham | ? | Shubham's pipeline v1 (details to add) | ? | 0.978 | file sub11_shubham_v1.tsv. 4.6 candidates per S1 in his candidate file. pair Jaccard 0.96 with sub10 and sub9 (France 0.89) |
| 9 | 27 Sep | Vaibhav | - | probe A: first submission's US/India rows + e8 France (threshold 0.85) | - | 0.9522 | France-only probe, stays below our best |
| 10 | 27 Sep | Vaibhav | - | probe B: same US/India rows + e8 France (threshold 0.5) | - | ~0.952 (very close to A) | lowering the France threshold 0.85 -> 0.5 changes France by ~0 |
| 11 | 27 Sep | Vaibhav + Shubham | branch shubham-entity-resolution | sub22: Shubham's v10c rows for US/India (e5 top-50 + two XGBoost matchers on 1M S1) + our e8 rows for France (threshold 0.85) | holdout 0.98904 (US/India) | **0.984853** | best so far. file sub22_v10c_usin_sub16_fr.tsv. v10c as is (France 3.45 matches per S1) not uploaded |
| 12 | 27 Sep | Vaibhav | c51a629 | sub16: e8 (e7ns + 7 competition features: how well the candidate fits the best other S1 that also has it) everywhere, threshold 0.85 | 0.9889 | **0.98507** | best so far. Same France rows as #11, so our US/India is +0.00026 better than Shubham's |
| 13 | 27 Sep | Rahul | ? | Rahul's Qwen reranker pipeline (details to add) | ? | 0.983 | file sub25_rahul_qwen.tsv. looser than sub16 everywhere: rate US 0.978 / India 0.974 / France 0.967 of train's 3.46 matches per S1 |
