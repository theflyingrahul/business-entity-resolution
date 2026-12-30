"""Unseen-country tests for the France decisions (fused40 dev caches, stage 1, e8 feature set = no style + comp).
Train on one country, score the other. For the unseen country compare thresholds:
  seen_t  = threshold tuned on the seen country (what France gets by default)
  rate_t  = threshold that makes the unseen country's predicted matches per S1 equal the seen country's (label-free,
            what sub17/sub18 do for France; true copies per S1 are the same in every train country)
  best_t  = the unseen country's own best threshold (oracle)
Also: with and without the competition features. Appends a markdown table to fresh/overnight_summary.md."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/business_entity_resolution/src")); sys.path.insert(0, str(ROOT / "scratch")); sys.path.insert(0, str(ROOT / "scratch/fresh"))
import numpy as np, pandas as pd
from er import model as M
from er.config import CACHE_DIR
from er.features import FEATURES, STYLE_COLS
from er.pipeline import load_train_side
import exp as E
from test_stage2 import add_comp

_, _, country, n_true, _ = load_train_side()
cs = pd.read_parquet(CACHE_DIR / "exp" / "compsum_candidates_fused40.parquet").set_index("cand_key")
tr, s2, va = (add_comp(E.load_feats("candidates_fused40", n), cs) for n in ["dev_train", "dev_s2", "dev_val"])
for d in (tr, s2, va):
    d["country"] = country.reindex(d.s1_key.values).values
nt_all = n_true.loc[E.set_keys()["dev_val"]]
COMP = ["comp_ctsr", "comp_atsr", "comp_both", "comp_n", "comp_both_gap", "comp_hsame_any", "comp_csame_any"]
base = [f for f in FEATURES if f not in STYLE_COLS]
rows = []


def f_at(v, p, nt, t):
    pred = M.one_s1_per_cand(v.s1_key.values, v.cand_key.values, p) & (p >= t)
    return float(E.per_s1_f(v.s1_key.values, pred, v.label.values, nt).mean()), pred.sum() / len(nt)


for train_c, test_c in [("US", "India"), ("India", "US")]:
    for name, feats in [("e8 feats (no style + comp)", base + COMP), ("no style, no comp", base)]:
        a, b = tr[tr.country == train_c], s2[s2.country == train_c]
        stop = b.s1_key.isin(set(b.s1_key.unique()[::10])).values
        m = M.train(a[feats], a.label.values, b.loc[stop, feats], b.label.values[stop], rounds=1000)
        vs, vu = va[va.country == train_c], va[va.country == test_c]
        nts, ntu = nt_all[country.loc[nt_all.index] == train_c], nt_all[country.loc[nt_all.index] == test_c]
        ps, pu = m.predict(vs[feats], num_iteration=m.best_iteration), m.predict(vu[feats], num_iteration=m.best_iteration)
        ts, fs, _ = M.tune_threshold(vs.s1_key.values, vs.cand_key.values, ps, vs.label.values, nts)
        _, rate_seen = f_at(vs, ps, nts, ts)
        grid = np.round(np.arange(0.05, 0.96, 0.025), 3)
        res = {t: f_at(vu, pu, ntu, t) for t in grid}
        t_rate = min(grid, key=lambda t: abs(res[t][1] - rate_seen))
        t_best = max(grid, key=lambda t: res[t][0])
        f_seen_t, _ = f_at(vu, pu, ntu, ts)
        rows.append(dict(train=train_c, unseen=test_c, features=name, seen_F=round(fs, 5), seen_t=ts,
                         unseen_F_seen_t=round(f_seen_t, 5), rate_t=float(t_rate), unseen_F_rate_t=round(res[t_rate][0], 5),
                         best_t=float(t_best), unseen_F_best_t=round(res[t_best][0], 5),
                         matches_per_S1_seen=round(rate_seen, 3), unseen_rate_at_seen_t=round(f_at(vu, pu, ntu, ts)[1], 3)))
        print(json.dumps(rows[-1]), flush=True)
t = pd.DataFrame(rows)
with open(ROOT / "scratch/fresh/overnight_summary.md", "a", encoding="utf-8") as f:
    f.write("\n## Batch 1: unseen-country threshold calibration and competition-feature transfer (stage 1)\n\n")
    f.write("```\n" + t.to_string(index=False) + "\n```\n")
print(t.to_string())
