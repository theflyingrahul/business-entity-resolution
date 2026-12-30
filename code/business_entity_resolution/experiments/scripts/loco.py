"""Unseen-country test on the fused40 dev caches: stage 1 trained on one country, scored on the other (and on its
own country), with feature groups removed. The group whose removal helps the unseen country most is what hurts
transfer to France."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/business_entity_resolution/src")); sys.path.insert(0, str(ROOT / "scratch"))
import numpy as np, pandas as pd
from er import model as M
from er.features import FEATURES, STYLE_COLS
from er.pipeline import load_train_side
import exp as E

GROUPS = {
    "none": [],
    "style": list(STYLE_COLS),
    "counts": ["s1_name_n", "c_name_in_s1_n", "c_name_n", "cn_s1_freq", "cn_cand_freq", "s1n_cand_freq"],
    "ranks": ["block_score", "block_rank", "n_cands", "cand_n_s1", "block_vs_cand_best", "both_rank",
              "n_tsr_gap", "a_tsr_gap", "both_gap"],
    "vocab": ["c_unknown", "c_tsr_tr", "initials"],
    "style+tr": list(STYLE_COLS) + ["c_tsr_tr"],
}
_, _, country, n_true, _ = load_train_side()
tr, s2, va = (E.load_feats("candidates_fused40", n) for n in ["dev_train", "dev_s2", "dev_val"])
for d in (tr, s2, va):
    d["country"] = country.reindex(d.s1_key.values).values
nt_all = n_true.loc[E.set_keys()["dev_val"]]
rows = []
for train_c, test_c in [("US", "India"), ("India", "US")]:
    for g in sys.argv[1:] or GROUPS:
        feats = [f for f in FEATURES if f not in GROUPS[g]]
        a, b = tr[tr.country == train_c], s2[s2.country == train_c]
        stop = b.s1_key.isin(set(b.s1_key.unique()[::10])).values
        m = M.train(a[feats], a.label.values, b.loc[stop, feats], b.label.values[stop], rounds=1000)
        res = {"train": train_c, "drop": g, "n_feats": len(feats)}
        for c in [train_c, test_c]:
            v = va[va.country == c]
            nt = nt_all[country.loc[nt_all.index] == c]
            p = m.predict(v[feats], num_iteration=m.best_iteration)
            t, _, _ = M.tune_threshold(v.s1_key.values, v.cand_key.values, p, v.label.values, nt)
            # F at the threshold tuned on the training country (what France gets) and at its own best threshold
            res[f"{c}_own_t"] = t
            for tt, tag in [(t, "best_t")]:
                pred = M.one_s1_per_cand(v.s1_key.values, v.cand_key.values, p) & (p >= tt)
                res[f"{'seen' if c == train_c else 'unseen'}_{tag}"] = round(float(E.per_s1_f(v.s1_key.values, pred, v.label.values, nt).mean()), 5)
            res[f"_p_{c}"] = p
        # unseen country at the seen country's threshold (France can't tune its own)
        v = va[va.country == test_c]; nt = nt_all[country.loc[nt_all.index] == test_c]; p = res.pop(f"_p_{test_c}"); res.pop(f"_p_{train_c}")
        pred = M.one_s1_per_cand(v.s1_key.values, v.cand_key.values, p) & (p >= res[f"{train_c}_own_t"])
        res["unseen_seen_t"] = round(float(E.per_s1_f(v.s1_key.values, pred, v.label.values, nt).mean()), 5)
        print(json.dumps({k: v for k, v in res.items()}), flush=True)
        rows.append(res)
print(pd.DataFrame(rows).to_string())
