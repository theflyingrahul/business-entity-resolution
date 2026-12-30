"""Stage 2: rescore the stage-1 matcher's pairs using how the candidates of one S1 agree with each other.

A true S2 match and a true S3 match of the same S1 describe the same business, so they usually look
like each other too. Stage 1 scores every (S1, candidate) pair on its own and can't see that. Stage 2
takes the stage-1 probability of every pair plus:

- agreement: how similar this candidate is to the best candidates of the *other* source (and to the
  next best of its own source), weighted by how sure stage 1 is about those
- competition inside the S1: rank, gap to the best candidate overall / in the same / in the other source

Everything is computed inside one S1, so it works on chunks from chunks_by_s1. (Competition between S1s
for the same candidate would need stage-1 scores for every S1 at once; one_s1_per_cand still handles it.)

and trains a second LightGBM (on these plus stage 1's own features) on S1s that stage 1 was not trained on (so the stage-1 scores look like
they will on test).
"""

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

N_OTHER = 2  # partners from the other source
N_SAME = 2   # partners from the same source (excluding the candidate itself)

PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "num_threads": 0,
}


def _sim(scorer, x, y):
    return process.cpdist(x, y, scorer=scorer, workers=-1, dtype=np.float32)


def _partners(s1, src, prob, n, same):
    """For every pair, the row index of its n best (by prob) partners in the same S1 that come from the
    other source (same=False) or from the same source excluding itself (same=True). -1 when missing.
    Rows must be sorted by s1."""
    rows = np.arange(len(s1))
    out = np.full((len(s1), n), -1, dtype=np.int64)
    for s in (2, 3):
        # partners come from source s; they are used by rows of source s (same) or the other source
        cand_rows = rows[src == s]
        # rank source-s rows inside their S1 by prob
        order = cand_rows[np.lexsort((-prob[cand_rows], s1[cand_rows]))]
        grp = s1[order]
        starts = np.r_[0, np.flatnonzero(grp[1:] != grp[:-1]) + 1]
        rank = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
        k = n + 1 if same else n
        top = pd.DataFrame({"s1": grp, "rank": rank, "row": order})
        top = top[top["rank"] < k].pivot(index="s1", columns="rank", values="row")
        top = top.reindex(columns=range(k))
        users = rows[src == s] if same else rows[src != s]
        t = top.reindex(s1[users]).to_numpy(dtype=float)
        t = np.where(np.isnan(t), -1, t).astype(np.int64)
        if same:
            # drop the candidate itself from its own list, keep the first n of the rest
            t = np.where(t == users[:, None], -1, t)
            t = np.take_along_axis(t, np.argsort(t < 0, axis=1, kind="stable"), axis=1)
        out[users] = t[:, :n]
    return out


def stage2_features(pairs, prob, cand_recs):
    """pairs: DataFrame with s1_key, cand_key (sorted by s1_key, every S1 complete, as for pair_features).
    prob: stage-1 probabilities. Returns float32 DataFrame of stage-2 features."""
    s1 = pairs.s1_key.values
    cand = pairs.cand_key.values
    src = (cand // 10**9).astype(np.int8)
    prob = np.asarray(prob, dtype=np.float32)
    f = {"p1": prob, "logit1": np.log(np.clip(prob, 1e-6, 1 - 1e-6) / np.clip(1 - prob, 1e-6, 1))}

    df = pd.DataFrame({"s1": s1, "src": src, "p": prob})
    g = df.groupby("s1").p
    f["rank_s1"] = g.rank(ascending=False, method="min").values
    f["gap_best"] = prob - g.transform("max").values
    f["n_above_05"] = (df.p >= 0.5).groupby(df.s1).transform("sum").values
    gs = df.groupby(["s1", "src"]).p
    f["rank_src"] = gs.rank(ascending=False, method="min").values
    f["gap_best_src"] = prob - gs.transform("max").values
    best_by_src = df.groupby(["s1", "src"]).p.max().unstack().reindex(columns=[2, 3])
    other = np.where(src == 2, 3, 2)
    bo = best_by_src.reindex(s1).to_numpy()
    f["best_other_src"] = np.where(other == 2, bo[:, 0], bo[:, 1])  # nan when the S1 has no such candidates

    # agreement with partners
    recs = cand_recs.take(cand)
    name, addr, hnum = recs.name_core.tolist(), recs.addr_norm.tolist(), recs.hnum.tolist()
    agree_other = np.zeros(len(s1), dtype=np.float32)
    for kind, n, same in (("o", N_OTHER, False), ("s", N_SAME, True)):
        part = _partners(s1, src, prob, n, same)
        for j in range(n):
            pr = part[:, j]
            has = pr >= 0
            idx = np.flatnonzero(has)
            ns = np.full(len(s1), np.nan, dtype=np.float32)
            asim = np.full(len(s1), np.nan, dtype=np.float32)
            heq = np.full(len(s1), np.nan, dtype=np.float32)
            pp = np.full(len(s1), np.nan, dtype=np.float32)
            if len(idx):
                ns[idx] = _sim(fuzz.token_set_ratio, [name[i] for i in idx], [name[i] for i in pr[idx]])
                asim[idx] = _sim(fuzz.token_set_ratio, [addr[i] for i in idx], [addr[i] for i in pr[idx]])
                heq[idx] = [float(bool(hnum[i]) and hnum[i] == hnum[k]) for i, k in zip(idx, pr[idx])]
                pp[idx] = prob[pr[idx]]
            f[f"{kind}{j}_p"] = pp
            f[f"{kind}{j}_name"] = ns
            f[f"{kind}{j}_addr"] = asim
            f[f"{kind}{j}_hnum_eq"] = heq
            if kind == "o":
                both = np.nan_to_num((ns + asim) / 200 * pp, nan=0.0)
                agree_other = np.maximum(agree_other, both)
    f["agree_other"] = agree_other
    return pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in f.items()})


def stage2_matrix(pairs, X1, prob, cand_recs):
    """What stage 2 is trained on: the stage-2 features plus stage 1's own features (prefixed f1_)."""
    X2 = stage2_features(pairs, prob, cand_recs)
    return pd.concat([X2, X1.add_prefix("f1_").reset_index(drop=True)], axis=1)


def train(X, y, X_val, y_val, rounds=2000):
    import lightgbm as lgb

    dtrain = lgb.Dataset(X, y, free_raw_data=True)
    dval = lgb.Dataset(X_val, y_val, reference=dtrain)
    return lgb.train(PARAMS, dtrain, rounds, valid_sets=[dval],
                     callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)])
