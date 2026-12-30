"""Matching model (LightGBM, MIT license) and the decision step that turns scores into matches."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import BETA

PARAMS = {
    "objective": "binary",
    "learning_rate": 0.08,
    "num_leaves": 127,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "num_threads": 0,
}


def train(X, y, X_val, y_val, rounds=1000):
    dtrain = lgb.Dataset(X, y, categorical_feature=["hnum_rel"], free_raw_data=True)
    dval = lgb.Dataset(X_val, y_val, reference=dtrain)
    return lgb.train(PARAMS, dtrain, rounds, valid_sets=[dval],
                     callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)])


def save(model, threshold, folder, **extra):
    """extra goes into meta.json too (e.g. decision="expected_f", floor=0.2)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.save_model(str(folder / "model.txt"))
    meta = {"threshold": threshold, "features": model.feature_name(), **extra}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))


def predict(model, X, **kw):
    """Predict with only the features the model was trained on, so older models keep working
    when new features get added."""
    return model.predict(X[model.feature_name()], **kw)


def load(folder):
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    return lgb.Booster(model_file=str(folder / "model.txt")), meta["threshold"]


# ---------------------------------------------------------------- decision

def one_s1_per_cand(s1_key, cand_key, prob):
    """Every S2/S3 record belongs to at most one S1, so keep only its best-scoring S1.
    Returns a bool mask of the pairs that survive."""
    cand_key = np.asarray(cand_key)
    order = np.lexsort((-np.asarray(prob), cand_key))  # by candidate, best score first
    first = np.ones(len(order), dtype=bool)
    first[1:] = cand_key[order][1:] != cand_key[order][:-1]
    keep = np.zeros(len(order), dtype=bool)
    keep[order[first]] = True
    return keep


def macro_f_beta_arrays(s1_key, pred, label, n_true, beta=BETA):
    """Fast macro F_beta from pair arrays. n_true: Series {s1_key: number of true matches} for EVERY S1 being
    scored (S1s without any candidate count too)."""
    df = pd.DataFrame({"s1": s1_key, "pred": pred, "tp": pred & label})
    g = df.groupby("s1")[["pred", "tp"]].sum()
    g = g.reindex(n_true.index, fill_value=0)
    t, p, tp = n_true.values, g.pred.values, g.tp.values
    b2 = beta * beta
    with np.errstate(divide="ignore", invalid="ignore"):
        prec, rec = tp / p, tp / t
        f = (1 + b2) * prec * rec / (b2 * prec + rec)
    f = np.where(tp == 0, 0.0, f)
    f = np.where(t == 0, (p == 0).astype(float), f)
    return float(f.mean())


def tune_threshold(s1_key, cand_key, prob, label, n_true, grid=None):
    """Try thresholds on validation pairs, return (best_threshold, best_score, table)."""
    grid = grid if grid is not None else np.round(np.arange(0.2, 0.96, 0.025), 3)
    keep = one_s1_per_cand(s1_key, cand_key, prob)
    rows = [(t, macro_f_beta_arrays(s1_key, keep & (prob >= t), label, n_true)) for t in grid]
    table = pd.DataFrame(rows, columns=["threshold", "f05"])
    best = table.loc[table.f05.idxmax()]
    return float(best.threshold), float(best.f05), table


def expected_f_keep(s1_key, cand_key, prob, floor=0.0, beta=BETA):
    """Per S1, keeps the top-k candidates that maximize expected F-beta, instead of one global threshold.

    With an S1's candidates sorted by p, keeping the top k scores about
    (1 + b^2) * (p_1 + .. + p_k) / (k + b^2 * sum of all p), and keeping nothing scores prod(1 - p)
    (the chance it has no match). So a lone candidate needs about p > 0.5 but an extra one next to a sure
    match needs more. Needs calibrated probabilities. Candidates under `floor` and ones that lose their
    record to another S1 (one_s1_per_cand) are dropped first. Returns a bool mask over the pairs.
    """
    b2 = beta * beta
    p = np.asarray(prob, dtype=np.float64)
    q = np.where(one_s1_per_cand(s1_key, cand_key, p) & (p >= floor), p, 0.0)
    s1 = np.asarray(s1_key)
    order = np.lexsort((-q, s1))
    s1_o, q_o = s1[order], q[order]
    g = pd.Series(q_o).groupby(s1_o)
    k = g.cumcount().to_numpy() + 1
    ef = (1 + b2) * g.cumsum().to_numpy() / (k + b2 * g.transform("sum").to_numpy())
    ef[q_o <= 0] = -1.0
    none = np.exp(pd.Series(np.log1p(-np.minimum(q_o, 1 - 1e-9))).groupby(s1_o).transform("sum").to_numpy())
    best = pd.Series(ef).groupby(s1_o).transform("max").to_numpy()
    kstar = pd.Series(np.where((ef == best) & (best > none), k, 0)).groupby(s1_o).transform("max").to_numpy()
    keep = np.zeros(len(p), dtype=bool)
    keep[order] = k <= kstar
    return keep


def tune_expected_f(s1_key, cand_key, prob, label, n_true, floors=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5)):
    """Tries floors for expected_f_keep on validation pairs, returns (best_floor, best_score, table)."""
    rows = [(fl, macro_f_beta_arrays(s1_key, expected_f_keep(s1_key, cand_key, prob, fl), label, n_true))
            for fl in floors]
    table = pd.DataFrame(rows, columns=["floor", "f05"])
    best = table.loc[table.f05.idxmax()]
    return float(best.floor), float(best.f05), table


def tune_by_country(s1_key, cand_key, prob, label, n_true, country, grid=None):
    """Best threshold and F0.5 per country of the scored S1s. country: Series {s1_key: country} covering n_true.
    Returns DataFrame country, s1, threshold, f05."""
    rows = []
    for c in sorted(country.loc[n_true.index].unique()):
        ks = n_true.index[(country.loc[n_true.index] == c).values]
        sel = np.isin(s1_key, ks)
        t, f, _ = tune_threshold(s1_key[sel], cand_key[sel], prob[sel], label[sel], n_true.loc[ks], grid)
        rows.append({"country": c, "s1": len(ks), "threshold": t, "f05": f})
    return pd.DataFrame(rows)


def decide(s1_key, cand_key, prob, meta):
    """Mask of kept pairs using what meta.json says: decision "expected_f" (with floor) or a threshold."""
    if meta.get("decision") == "expected_f":
        return expected_f_keep(s1_key, cand_key, prob, meta.get("floor", 0.0))
    return one_s1_per_cand(s1_key, cand_key, prob) & (np.asarray(prob) >= meta["threshold"])


def load_meta(folder):
    return json.loads((Path(folder) / "meta.json").read_text())
