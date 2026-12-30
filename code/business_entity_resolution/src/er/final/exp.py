"""
Local experiment harness (not in the repo). Small fixed samples + cached features, so trying an idea takes minutes.

Sets (hash buckets of the S1 id, same hash as er.split, so they never overlap with each other):
  dev_train  train buckets 0-8    ~200k S1   fit stage 1
  dev_s2     train buckets 9-13   ~110k S1   fit stage 2 (90%) and early stopping (10%)
  dev_val    val buckets 80-82    ~66k S1    compare experiments (threshold tuned here, same for every experiment)

  python -m er.final.exp feats   --cands candidates_v2          build the feature caches (once per candidate set / feature version)
  python -m er.final.exp run     --cands candidates_v2 --name e1 [--drop a,b] [--stage2] [--rounds 1000]
  python -m er.final.exp compare e1 e2                             paired difference on dev_val with a 95% interval
"""
import argparse, hashlib, json, sys, time, zlib
from pathlib import Path
from types import SimpleNamespace

from er.config import REPO_ROOT as ROOT
import numpy as np
import pandas as pd

from er import model as M
from er import rescore as R
from er.config import CACHE_DIR
from er.features import FEATURES, Records, chunks_by_s1, id_to_key, pair_features, pair_features_parallel
from er.normalize import NORM_VERSION, load_normalized
from er.pipeline import labelled_candidates, load_train_side
from er.split import SALT

EXP_DIR = ROOT / "work" / "exp"
FEAT_DIR = CACHE_DIR / "exp"
SETS = {"dev_train": range(0, 9), "dev_s2": range(9, 14), "dev_val": range(80, 83), "dev_gate": range(14, 19)}
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)


def bucket(s1_id):
    return zlib.crc32(f"{SALT}:{s1_id}".encode()) % 100


def feat_version():
    return hashlib.md5((",".join(FEATURES) + f"|norm{NORM_VERSION}").encode()).hexdigest()[:8]


def feat_path(cands, name):
    import os
    return FEAT_DIR / f"{cands}_{name}_{os.environ.get('EXP_FVER') or feat_version()}.parquet"


def set_keys():
    ids = load_normalized("train", "s1", columns=["entity_id"]).entity_id
    b = np.array([bucket(i) for i in ids])
    keys = id_to_key(ids)
    return {name: keys[np.isin(b, list(r))] for name, r in SETS.items()}


# ---------------------------------------------------------------- features

def cmd_feats(args):
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    todo = [n for n in SETS if not feat_path(args.cands, n).exists()]
    if not todo:
        log("all feature caches exist")
        return
    keys = set_keys()
    s1_keys, split, country, n_true, true_pairs = load_train_side()
    ns = SimpleNamespace(cands=args.cands)
    cands = labelled_candidates(ns, np.concatenate([keys[n] for n in todo]), true_pairs)
    s1_recs, cand_recs = Records("train", ["s1"]), Records("train", ["s2", "s3"])
    log("loaded records")
    for n in todo:
        pairs = cands[cands.s1_key.isin(keys[n])]
        X = pair_features_parallel(pairs, s1_recs, cand_recs)
        X.insert(0, "label", pairs.label.values)
        X.insert(0, "cand_key", pairs.cand_key.values)
        X.insert(0, "s1_key", pairs.s1_key.values)
        for c in ["block_score", "cand_n_s1", "cand_best_block"]:
            X[f"_{c}"] = pairs[c].values  # needed again by stage 2
        X.to_parquet(feat_path(args.cands, n), index=False)
        log(f"{n}: {len(keys[n]):,} S1s, {len(X):,} pairs saved")


def load_feats(cands, name):
    p = feat_path(cands, name)
    if not p.exists():
        sys.exit(f"missing {p.name}, run: python -m er.final.exp feats --cands {cands}")
    return pd.read_parquet(p)


# ---------------------------------------------------------------- scoring helpers

def per_s1_f(s1_key, pred, label, n_true, beta=0.5):
    df = pd.DataFrame({"s1": s1_key, "pred": pred, "tp": pred & label})
    g = df.groupby("s1")[["pred", "tp"]].sum().reindex(n_true.index, fill_value=0)
    t, p, tp = n_true.values, g.pred.values, g.tp.values
    b2 = beta * beta
    with np.errstate(divide="ignore", invalid="ignore"):
        f = (1 + b2) * (tp / p) * (tp / t) / (b2 * (tp / p) + tp / t)
    f = np.where(tp == 0, 0.0, f)
    f = np.where(t == 0, (p == 0).astype(float), f)
    return pd.Series(f, index=n_true.index)


def report(name, va, prob, n_true, country, extra):
    sk, ck, y = va.s1_key.values, va.cand_key.values, va.label.values
    t, f, _ = M.tune_threshold(sk, ck, prob, y, n_true)
    pred = M.one_s1_per_cand(sk, ck, prob) & (prob >= t)
    fs = per_s1_f(sk, pred, y, n_true)
    out = EXP_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"s1_key": fs.index, "f": fs.values, "country": country.loc[fs.index].values}).to_parquet(out / "val_f.parquet")
    pd.DataFrame({"s1_key": sk, "cand_key": ck, "prob": prob.astype(np.float32), "pred": pred, "label": y}).to_parquet(
        out / "val_pairs.parquet")
    res = {"name": name, "val_f05": round(float(fs.mean()), 5), "threshold": t,
           "per_country": {c: round(float(fs[(country.loc[fs.index] == c).values].mean()), 5) for c in country.unique()},
           "blocking_recall": round(float(y.sum() / n_true.sum()), 4), **extra}
    (out / "result.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return t


# ---------------------------------------------------------------- run

STYLE_PATH = CACHE_DIR / "exp" / "style_train.parquet"
ADDR_COLS = ["s1_addr_n", "s1_hkey_n", "c_addr_s1n", "c_addr_cn", "c_hkey_s1n"]


def style_table():
    """Candidate-side style features from the raw S2/S3 records (no S1 involved): the generator writes decoys
    differently from true copies (record-only decoy AUC 0.78)."""
    if STYLE_PATH.exists():
        return pd.read_parquet(STYLE_PATH)
    import re
    from er.config import source_paths
    from er.io import read_source
    indic = re.compile("[ऀ-ൿ]")
    parts = []
    for src in ["s2", "s3"]:
        df = read_source(source_paths("train")[src])
        n, a = df.business_name, df.business_address
        parts.append(pd.DataFrame({
            "cand_key": id_to_key(df.entity_id),
            "st_n_len": n.str.len(), "st_a_len": a.str.len(), "st_n_words": n.str.count(" ") + 1,
            "st_a_commas": a.str.count(","), "st_n_digits": n.str.count(r"\d"), "st_a_digits": a.str.count(r"\d"),
            "st_n_upper": n.str.count(r"[A-Z]") / n.str.len().clip(lower=1),
            "st_a_upper": a.str.count(r"[A-Z]") / a.str.len().clip(lower=1),
            "st_a_empty": (a.str.strip() == ""), "st_a_null": a.str.contains(r"null|NULL|N/A", regex=True),
            "st_a_indic": a.str.contains(indic), "st_n_accent": n.str.contains(r"[À-ɏ]"),
            "st_n_bracket": n.str.contains(r"[\[\]()]"), "st_n_junk": n.str.match(r"^\s*(?:>>|--|#|\*|\[)"),
            "st_n_legal": n.str.contains(r"(?:inc|llc|ltd|limited|pvt|private|corp|llp)", case=False),
            "st_n_dba": n.str.contains(r"(?:dba|aka|fka|d\.b\.a)", case=False),
            "st_n_hon": n.str.contains(r"(?:m/s|shri|sri|dr|mr|smt)", case=False),
            "st_a_hash": a.str.contains("#"), "st_a_lead0": a.str.contains(r"(?:^|[\s#])0\d"),
            "st_a_range": a.str.contains(r"\d+-\d+"), "st_dspace": n.str.contains("  ") | a.str.contains("  "),
            "st_n_title": n.str.istitle(), "st_n_lower": n.str.islower(), "st_n_allcaps": n.str.isupper(),
            "st_a_statecode": a.str.contains(r",\s*[A-Z]{2}\s*$"),
        }))
    t = pd.concat(parts, ignore_index=True)
    t = pd.concat([t[["cand_key"]], t.drop(columns="cand_key").astype(np.float32)], axis=1)
    t.to_parquet(STYLE_PATH, index=False)
    return t


def cmd_run(args):
    s1_keys, split, country, n_true, _ = load_train_side()
    tr, s2, va = (load_feats(args.cands, n) for n in ["dev_train", "dev_s2", "dev_val"])
    if args.s2gate:  # stage 2 also on dev_gate (stage 1 never sees either)
        s2 = pd.concat([s2, load_feats(args.cands, "dev_gate")], ignore_index=True)
        log(f"stage 2 on dev_s2 + dev_gate: {s2.s1_key.nunique():,} S1s")
    drop = [d for d in (args.drop.split(",") if args.drop else []) if d]
    feats = [f for f in FEATURES if f not in drop]
    if args.comp:
        cs = pd.read_parquet(CACHE_DIR / "exp" / f"compsum_{args.cands}.parquet").set_index("cand_key")

        def add_comp(df):
            m = cs.reindex(df.cand_key.values)
            own = {"ctsr": df.c_tsr.values, "atsr": df.a_tsr.values, "both": df.c_tsr.values + df.a_tsr.values}
            for col in ["ctsr", "atsr", "both"]:
                t1, t2 = m[f"{col}_1"].values, m[f"{col}_2"].values
                df[f"comp_{col}"] = np.where(own[col] >= t1 - 1e-4, t2, t1)
            df["comp_n"] = m["n"].values - 1
            df.loc[df.comp_n <= 0, ["comp_ctsr", "comp_atsr", "comp_both"]] = np.nan
            df["comp_both_gap"] = own["both"] - df.comp_both.values
            own_h = (df.hnum_rel.values == 1).astype(np.float32)
            own_c = (df.c_ratio.values >= 100).astype(np.float32)
            df["comp_hsame_any"] = (m["hsame_n"].values - own_h > 0).astype(np.float32)
            df["comp_csame_any"] = (m["csame_n"].values - own_c > 0).astype(np.float32)
            return df

        tr, s2, va = (add_comp(df) for df in (tr, s2, va))
        feats += ["comp_ctsr", "comp_atsr", "comp_both", "comp_n", "comp_both_gap", "comp_hsame_any", "comp_csame_any"]
        log("competition features added: 7")
    if args.addr:  # address-uniqueness counts (experiments/addr_counts.py)
        a1 = pd.read_parquet(CACHE_DIR / "exp" / "addr_train_s1.parquet")
        ac = pd.read_parquet(CACHE_DIR / "exp" / "addr_train_c.parquet")

        def add_addr(df):
            df = df.merge(a1, on="s1_key", how="left").merge(ac, on="cand_key", how="left")
            for c in ADDR_COLS:
                df[c] = np.log1p(df[c].astype(np.float32))
            return df

        tr, s2, va = (add_addr(df) for df in (tr, s2, va))
        feats += ADDR_COLS
        log(f"address count features added: {len(ADDR_COLS)}")
    if args.style:
        st = style_table()
        tr, s2, va = (df.merge(st, on="cand_key", how="left") for df in (tr, s2, va))
        feats += [c for c in st.columns if c != "cand_key"]
        log(f"style features added: {len(st.columns) - 1}")
    rng = np.random.default_rng(0)
    s2_keys = s2.s1_key.unique()
    stop_keys = set(rng.choice(s2_keys, len(s2_keys) // 10, replace=False).tolist())
    stop = s2.s1_key.isin(stop_keys).values

    M.PARAMS.update(json.loads(args.params) if args.params else {})
    m1 = M.train(tr[feats], tr.label.values, s2.loc[stop, feats], s2.label.values[stop], rounds=args.rounds)
    log(f"stage 1 trained, best iteration {m1.best_iteration}")
    nt = n_true.loc[set_keys()["dev_val"]]  # every dev_val S1, also the ones blocking found nothing for
    p1 = m1.predict(va[feats], num_iteration=m1.best_iteration)
    extra = {"stage": 1, "features": len(feats), "dropped": drop, "iterations": m1.best_iteration}
    if not args.stage2:
        t1 = report(args.name, va, p1, nt, country, extra)
        if args.save:
            M.save(m1, t1, ROOT / "models" / args.name, decision="threshold")
            log(f"saved models/{args.name}")
        return

    # stage 2 needs the records (similarity between an S1's candidates)
    cand_recs = Records("train", ["s2", "s3"], style=False)
    log("loaded records for stage 2")

    def matrix(df):
        pairs = df[["s1_key", "cand_key"]].copy()
        for c in ["block_score", "cand_n_s1", "cand_best_block"]:
            pairs[c] = df[f"_{c}"].values
        X1 = df[[f for f in FEATURES if f in feats]].reset_index(drop=True)  # only the kept stage-1 features
        prob = m1.predict(df[feats], num_iteration=m1.best_iteration)
        parts, start = [], 0
        for ch in chunks_by_s1(pairs.reset_index(drop=True)):
            idx = np.arange(start, start + len(ch))
            parts.append(R.stage2_matrix(ch.reset_index(drop=True), X1.iloc[idx].reset_index(drop=True), prob[idx], cand_recs))
            start += len(ch)
        return pd.concat(parts, ignore_index=True)

    X2, X2v = matrix(s2), matrix(va)
    if args.ce:
        X2, X2v = add_ce(X2, s2, "dev_s2+dev_gate" if args.s2gate else "dev_s2", args.ce), add_ce(X2v, va, "dev_val", args.ce)
        log("cross-encoder features added: ce, ce_rank, ce_gap")
    m2 = R.train(X2[~stop], s2.label.values[~stop], X2[stop], s2.label.values[stop])
    log(f"stage 2 trained, best iteration {m2.best_iteration}")
    p2 = m2.predict(X2v, num_iteration=m2.best_iteration)
    t1 = report(args.name + "_s1", va, p1, nt, country, extra)
    t2 = report(args.name, va, p2, nt, country, {**extra, "stage": 2, "iterations_s2": m2.best_iteration})
    if args.gate:
        gate_df = load_feats(args.cands, "dev_gate")
        pg = m2.predict(matrix(gate_df), num_iteration=m2.best_iteration)
        run_gate(args.name, gate_df, pg, va, p2, t2, n_true, nt, country)
    if args.save:  # same layout as er.pipeline train / train2, so er.pipeline predict --name <name>_s2 works
        M.save(m1, t1, ROOT / "models" / args.name, decision="threshold")
        M.save(m2, t2, ROOT / "models" / f"{args.name}_s2", decision="threshold", stage1=args.name)
        log(f"saved models/{args.name} and models/{args.name}_s2")


def add_ce(X2, df, name, folder):
    """Cross-encoder logit (er/final/ce_train.py + ce_score.py) for the pairs it scored, NaN elsewhere, plus its
    rank and gap to the best scored candidate inside the S1."""
    from er.features import id_to_key
    files = [Path(folder) / f"ce_scores_{n}.parquet" for n in name.split("+")] + sorted(Path(folder).glob("ce_scores_extra_train_*.parquet"))
    ce = pd.concat([pd.read_parquet(f) for f in files if f.exists()]).drop_duplicates(["s1_id", "cand_id"])
    ce = pd.Series(ce.ce.values, index=pd.MultiIndex.from_arrays([id_to_key(ce.s1_id), id_to_key(ce.cand_id)]))
    v = ce.reindex(pd.MultiIndex.from_arrays([df.s1_key.values, df.cand_key.values])).values.astype(np.float32)
    band = (X2.p1.values >= 0.01) & (X2.p1.values <= 0.99)  # test only gets scores in this band, so train the same way
    v = np.where(band, v, np.nan).astype(np.float32)
    s = pd.Series(v).groupby(df.s1_key.values)
    X2 = X2.copy()
    X2["ce"] = v
    X2["ce_rank"] = s.rank(ascending=False, method="min").values
    X2["ce_gap"] = v - s.transform("max").values
    return X2


# ---------------------------------------------------------------- S1-level "any match" gate

def s1_level(df, prob, t):
    """One row per S1: how its candidates scored. Used to decide "this S1 has no match, predict nothing"."""
    sk, ck = df.s1_key.values, df.cand_key.values
    keep = M.one_s1_per_cand(sk, ck, prob)
    d = pd.DataFrame({"s1": sk, "p": prob, "q": np.where(keep, prob, 0.0), "lost": (~keep) & (prob >= t),
                      "s3": ck // 10**9 == 3, "aempty": df["a_empty_c"].values > 0})
    d = d.sort_values(["s1", "p"], ascending=[True, False])
    rank = d.groupby("s1", sort=False).cumcount().values
    g = d.groupby("s1", sort=False)
    out = pd.DataFrame({"n": g.size(), "p1": g.p.max(), "sum_p": g.p.sum(), "q1": g.q.max(), "sum_q": g.q.sum(),
                        "n_over": d.assign(o=d.q >= t).groupby("s1").o.sum(), "n_lost": g.lost.sum()})
    out["p2"] = d[rank == 1].set_index("s1").p
    out["p3"] = d[rank == 2].set_index("s1").p
    out["p1_s2"] = d[~d.s3].groupby("s1").p.max()
    out["p1_s3"] = d[d.s3].groupby("s1").p.max()
    out["top_empty"] = d[rank == 0].set_index("s1")["aempty"].astype(float)
    out["gap12"] = out.p1 - out.p2.fillna(0)
    return out.astype(np.float32)


def run_gate(name, gate_df, pg, va, pv, t, n_true, nt, country):
    import lightgbm as lgb
    Xg = s1_level(gate_df, pg, t)
    yg = (n_true.loc[Xg.index] > 0).values
    gate = lgb.train({"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 100,
                      "verbose": -1}, lgb.Dataset(Xg, yg), 400)
    Xv = s1_level(va, pv, t)
    q_any = pd.Series(gate.predict(Xv), index=Xv.index)
    sk, ck, y = va.s1_key.values, va.cand_key.values, va.label.values
    base = M.one_s1_per_cand(sk, ck, pv) & (pv >= t)
    f_base = per_s1_f(sk, base, y, nt)
    halves = pd.Series(np.array([hash(int(k)) % 2 for k in nt.index]), index=nt.index)
    grid = np.round(np.arange(0.02, 0.62, 0.02), 2)

    def f_with(g, mask_s1):
        empty = set(q_any.index[q_any.values < g])
        pred = base & ~pd.Series(sk).isin(empty).values
        f = per_s1_f(sk, pred, y, nt)
        return f[mask_s1].mean()

    # tune the cut on one half of dev_val, score it on the other half (and the other way round)
    total = []
    for h in (0, 1):
        tune, test = (halves == h).values, (halves != h).values
        best = max(grid, key=lambda g: f_with(g, tune))
        empty = set(q_any.index[q_any.values < best])
        pred = base & ~pd.Series(sk).isin(empty).values
        f = per_s1_f(sk, pred, y, nt)
        total.append(f[test])
        print(f"half {h}: best cut {best}, held-out half {f[test].mean():.5f} vs no gate {f_base[test].mean():.5f}")
    fg = pd.concat(total).reindex(nt.index)
    d = fg - f_base
    se = d.std(ddof=1) / np.sqrt(len(d))
    print(f"gate: {fg.mean():.5f} vs {f_base.mean():.5f}  diff {d.mean():+.5f} (95%: {d.mean()-1.96*se:+.5f} .. {d.mean()+1.96*se:+.5f})")
    out = EXP_DIR / f"{name}_gate"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"s1_key": fg.index, "f": fg.values, "country": country.loc[fg.index].values}).to_parquet(out / "val_f.parquet")


# ---------------------------------------------------------------- compare

def cmd_compare(args):
    a = pd.read_parquet(EXP_DIR / args.a / "val_f.parquet").set_index("s1_key")
    b = pd.read_parquet(EXP_DIR / args.b / "val_f.parquet").set_index("s1_key")
    d = (b.f - a.f.reindex(b.index)).dropna()
    rows = [("all", d)] + [(c, d[b.country.loc[d.index] == c]) for c in b.country.unique()]
    for name, x in rows:
        se = x.std(ddof=1) / np.sqrt(len(x))
        print(f"{name:6s} {args.b} - {args.a} = {x.mean():+.5f}  (95%: {x.mean() - 1.96 * se:+.5f} .. {x.mean() + 1.96 * se:+.5f}, n={len(x):,})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("feats"); p.add_argument("--cands", default="candidates_v2")
    p = sub.add_parser("run"); p.add_argument("--cands", default="candidates_v2"); p.add_argument("--name", required=True)
    p.add_argument("--drop", default=""); p.add_argument("--stage2", action="store_true")
    p.add_argument("--save", action="store_true", help="save the models for er.pipeline predict");
    p.add_argument("--style", action="store_true", help="add candidate-side style features");
    p.add_argument("--comp", action="store_true", help="add competition features (er/final/comp2.py)");
    p.add_argument("--gate", action="store_true", help="also fit and score the S1-level any-match gate (needs --stage2)");
    p.add_argument("--s2gate", action="store_true", help="stage 2 on dev_s2 + dev_gate");
    p.add_argument("--addr", action="store_true", help="add address-uniqueness counts (fresh/addr_counts.py)");
    p.add_argument("--ce", default="", help="folder with ce_scores_dev_{s2,val}.parquet: cross-encoder features in stage 2");
    p.add_argument("--rounds", type=int, default=1000); p.add_argument("--params", default="", help='json, e.g. {"num_leaves": 255}')
    p = sub.add_parser("compare"); p.add_argument("a"); p.add_argument("b")
    args = ap.parse_args()
    {"feats": cmd_feats, "run": cmd_run, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
