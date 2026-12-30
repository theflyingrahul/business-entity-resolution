"""Two-stage matcher with a cross-encoder score as an extra feature. Run from code/business_entity_resolution/src:

    python -m er.cascade train    [--cands candidates_temp] [--backend hf|char] [--name ce1]
    python -m er.cascade evaluate [--split holdout] [--name ce1]
    python -m er.cascade predict  [--cands candidates_temp] [--name ce1]

How it works:
1. Stage 1 is the normal LightGBM (er.model) on the normal features. It is trained on 2 folds of the train S1s,
   so every train pair gets an out-of-fold probability p1 (val/test get the average of the 2 fold models).
2. The train S1s are split in two: part A trains the cross-encoder, part B trains stage 2. The cross-encoder
   never sees the pairs stage 2 learns from, so its scores there look like its scores on val/test.
3. The cross-encoder trains on A's hard pairs (p1 between --hard-lo and --hard-hi) plus a sample of easy ones.
4. It is run only on pairs with p1 in the uncertain band [--band-lo, --band-hi]; other pairs get NaN,
   which LightGBM treats as missing. That keeps test inference affordable.
5. Stage 2 is LightGBM on the normal features + p1 + ce_logit, trained on B. The threshold is tuned on val.

train also fits a stage 2 without ce_logit, so the table shows how much of the gain is the cross-encoder
and how much is just stacking.
"""

import argparse
import json
import sys
import time
import zlib

import numpy as np
import pandas as pd

from . import cross_encoder as CE
from . import model as M
from .config import CACHE_DIR, CANDIDATE_FILE, MATCHING_FILE, OUTPUT_DIR, REPO_ROOT, check_data
from .features import FEATURES, Records, chunks_by_s1, key_to_id, load_candidates, pair_features
from .io import write_id_lists
from .normalize import load_normalized
from .pipeline import build_features, labelled_candidates, load_train_side, log


def _fold(keys, n, salt):
    return np.array([zlib.crc32(f"{salt}:{k}".encode()) % n for k in np.asarray(keys).tolist()])


class Texts:
    """'name | address' text of records, looked up by int key."""

    def __init__(self, split, srcs):
        from .features import id_to_key
        df = pd.concat([load_normalized(split, s, columns=["entity_id"] + CE.TEXT_COLS) for s in srcs],
                       ignore_index=True)
        self.keys = id_to_key(df.entity_id)
        order = np.argsort(self.keys)
        self.keys = self.keys[order]
        self.text = np.array(CE.record_text(df), dtype=object)[order]

    def take(self, keys):
        idx = np.searchsorted(self.keys, keys)
        return self.text[idx].tolist()


def ce_scores(ce, pairs, p1, lo, hi, s1_text, cand_text):
    """ce_logit for pairs with lo <= p1 <= hi, NaN for the rest."""
    out = np.full(len(pairs), np.nan, dtype=np.float32)
    band = (p1 >= lo) & (p1 <= hi)
    if band.any():
        sel = pairs[band]
        out[band] = ce.score(s1_text.take(sel.s1_key.values), cand_text.take(sel.cand_key.values))
    return out, band


def stage1_predict(models, X):
    return np.mean([m.predict(X, num_iteration=m.best_iteration or None) for m in models], axis=0)


def _stack(X, p1, ce_logit=None, pairs=None, cand_recs=None):
    """Stage-2 input: stage-1 features + p1 (+ ce_logit). With pairs and cand_recs (--rescore) it also adds
    rescore.py's in-S1 competition and cross-source agreement features, and where the cross-encoder score
    stands within the S1 (pairs: s1_key, cand_key, every S1 complete)."""
    X = X.copy().reset_index(drop=True)
    X["p1"] = p1.astype(np.float32)
    if ce_logit is not None:
        X["ce_logit"] = ce_logit
    if pairs is not None:
        from .rescore import stage2_features
        X2 = stage2_features(pairs, p1, cand_recs).drop(columns=["p1"]).add_prefix("r_")
        X = pd.concat([X, X2], axis=1)
        if ce_logit is not None:
            ce = pd.Series(np.asarray(ce_logit, dtype=np.float32))
            g = ce.groupby(pairs.s1_key.values)
            X["ce_rank_s1"] = g.rank(ascending=False, method="min").values.astype(np.float32)
            X["ce_gap_best"] = (ce - g.transform("max")).values.astype(np.float32)
    return X


def _cached(path, make):
    """Loads path if it exists (resuming an earlier run), else makes it and saves it."""
    if path.exists():
        log(f"resuming: using {path.name} from an earlier run")
        return pd.read_parquet(path)
    df = make()
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return df


def _env():
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)"
    except ImportError:
        gpu = "no torch"
    return gpu


def cmd_train(args):
    """Every slow step saves its result in models/<name>/, so running the same command again after a crash or
    Ctrl-C picks up where it stopped (features, stage 1, cross-encoder checkpoints, cross-encoder scores)."""
    check_data(("train",))
    t_start = time.time()
    folder = REPO_ROOT / "models" / args.name
    work = folder / "work"
    work.mkdir(parents=True, exist_ok=True)
    (work / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    rng = np.random.default_rng(0)
    s1_keys, split, country, n_true, true_pairs = load_train_side()
    if args.s1_sample:
        from .features import id_to_key
        sample = id_to_key(pd.read_parquet(CACHE_DIR / f"{args.s1_sample}_train.parquet").s1_id)
        split = np.where(np.isin(s1_keys, sample), split, "unused")
    train_keys = s1_keys[split == "train"]
    train_keys = rng.choice(train_keys, min(args.train_s1, len(train_keys)), replace=False)
    val_keys = s1_keys[split == "val"]
    if args.val_s1:
        val_keys = rng.choice(val_keys, min(args.val_s1, len(val_keys)), replace=False)
    nt = n_true.loc[val_keys]

    # features (cached). If the feature list changed since the cache was made, everything built on it is redone
    # (a trained cross-encoder is kept: it only reads text)
    stamp = work / "features.json"
    old_cols = None
    if (work / "train_pairs.parquet").exists():
        import pyarrow.parquet as pq
        old_cols = set(pq.read_schema(work / "train_pairs.parquet").names)
    if (stamp.exists() and json.loads(stamp.read_text()) != FEATURES) or (old_cols and not set(FEATURES) <= old_cols):
        log("the feature list changed since the last run: recomputing features, stage 1 and cross-encoder scores")
        for f in ["train_pairs.parquet", "val_pairs.parquet", "p1.npz", "ce_scores.npz"]:
            (work / f).unlink(missing_ok=True)
    recs = {}

    def feats(keys):
        if not recs:
            recs["s1"], recs["c"] = Records("train", ["s1"]), Records("train", ["s2", "s3"])
        p = labelled_candidates(args, keys, true_pairs).reset_index(drop=True)
        return pd.concat([p[["s1_key", "cand_key", "label"]], build_features(p, recs["s1"], recs["c"])], axis=1)

    tr = _cached(work / "train_pairs.parquet", lambda: feats(train_keys))
    va = _cached(work / "val_pairs.parquet", lambda: feats(val_keys))
    stamp.write_text(json.dumps(FEATURES))
    del recs
    X, y = tr[FEATURES], tr.label.values
    Xv, yv = va[FEATURES], va.label.values
    log(f"features: train {X.shape}, val {Xv.shape}")

    # 1. stage 1, out of fold on train (cached)
    fold = _fold(tr.s1_key.values, 2, "stage1")
    import lightgbm as lgb
    if (work / "p1.npz").exists():
        stage1 = [lgb.Booster(model_file=str(folder / f"stage1_{k}.txt")) for k in range(2)]
        z = np.load(work / "p1.npz")
        p1, p1v = z["p1"], z["p1v"]
        log("resuming: stage 1 from an earlier run")
    else:
        p1 = np.zeros(len(tr), dtype=np.float32)
        stage1 = []
        for k in range(2):
            m = M.train(X[fold != k], y[fold != k], Xv, yv)
            p1[fold == k] = m.predict(X[fold == k], num_iteration=m.best_iteration)
            m.save_model(str(folder / f"stage1_{k}.txt"), num_iteration=m.best_iteration)
            stage1.append(m)
        p1v = stage1_predict(stage1, Xv).astype(np.float32)
        np.savez(work / "p1.npz", p1=p1, p1v=p1v)
    t1, f1, _ = M.tune_threshold(va.s1_key.values, va.cand_key.values, p1v, yv, nt)
    log(f"stage 1: val F0.5 {f1:.4f} at threshold {t1}")

    # 2. split train S1s: A for the cross-encoder, B for stage 2
    part_a = _fold(tr.s1_key.values, 100, "ce") < args.ce_share * 100
    part_b = ~part_a
    band_tr = (p1 >= args.band_lo) & (p1 <= args.band_hi)
    band_va = (p1v >= args.band_lo) & (p1v <= args.band_hi)
    log(f"uncertain band [{args.band_lo}, {args.band_hi}]: {band_tr.mean():.1%} of train pairs, "
        f"{band_va.mean():.1%} of val pairs")

    # 3. cross-encoder on A's hard pairs + some easy ones (checkpointed)
    s1_text, cand_text = Texts("train", ["s1"]), Texts("train", ["s2", "s3"])
    hard = part_a & (p1 >= args.hard_lo) & (p1 <= args.hard_hi)
    r1 = np.random.default_rng(1)
    easy = part_a & ~hard & (r1.random(len(tr)) < args.easy_share)
    idx = np.flatnonzero(hard | easy)
    if len(idx) > args.ce_max_pairs:
        idx = np.sort(r1.choice(idx, args.ce_max_pairs, replace=False))
    n_ce_pairs = len(idx)
    ce_dir = folder / "ce"
    val_auc = None
    ce = None
    if (ce_dir / "ce.json").exists():
        try:
            ce = CE.load(ce_dir)
            CE._check_finite(ce.model, "saved cross-encoder")
            log("resuming: cross-encoder already trained")
        except RuntimeError as e:
            # e.g. a model saved by a run whose loss went NaN: throw it and its scores away and train again
            log(f"{e}; training it again")
            import shutil
            shutil.rmtree(ce_dir)
            for f in ("ce_ckpt.pt", "ce_scores.npz"):
                (work / f).unlink(missing_ok=True)
            ce = None
    if ce is None:
        log(f"cross-encoder training pairs: {len(idx):,} ({hard[idx].mean():.0%} hard, {y[idx].mean():.0%} positive)")
        chk = np.random.default_rng(2).choice(np.flatnonzero(band_va), min(20_000, band_va.sum()), replace=False)
        kw = {"name": args.hf_model, "max_len": args.max_len} if args.backend == "hf" else {}
        ce = CE.make(args.backend, **kw)
        ce.fit(s1_text.take(tr.s1_key.values[idx]), cand_text.take(tr.cand_key.values[idx]), y[idx],
               epochs=args.epochs, batch=args.batch, lr=args.lr,
               a_val=s1_text.take(va.s1_key.values[chk]), b_val=cand_text.take(va.cand_key.values[chk]),
               y_val=yv[chk], ckpt=work / "ce_ckpt.pt", ckpt_every=args.ckpt_every)
        val_auc = getattr(ce, "val_auc", None)
        ce.save(ce_dir)
    t_ce = time.time()

    # 4. cross-encoder scores on B and val, band only (cached)
    if (work / "ce_scores.npz").exists():
        z = np.load(work / "ce_scores.npz")
        ce_b, ce_v = z["ce_b"], z["ce_v"]
        log("resuming: cross-encoder scores from an earlier run")
    else:
        trb = tr[part_b].reset_index(drop=True)
        ce_b, _ = ce_scores(ce, trb, p1[part_b], args.band_lo, args.band_hi, s1_text, cand_text)
        ce_v, _ = ce_scores(ce, va, p1v, args.band_lo, args.band_hi, s1_text, cand_text)
        np.savez(work / "ce_scores.npz", ce_b=ce_b, ce_v=ce_v)
        log("scored band pairs with the cross-encoder")
    auc_band = CE._auc(yv[band_va], ce_v[band_va]) if band_va.any() else float("nan")
    auc_p1_band = CE._auc(yv[band_va], p1v[band_va]) if band_va.any() else float("nan")

    # 5. stage 2, with and without the cross-encoder
    Xb, yb = X[part_b].reset_index(drop=True), y[part_b]
    rs_b = rs_v = {}
    if args.rescore:
        crecs = Records("train", ["s2", "s3"])
        rs_b = {"pairs": tr.loc[part_b, ["s1_key", "cand_key"]].reset_index(drop=True), "cand_recs": crecs}
        rs_v = {"pairs": va[["s1_key", "cand_key"]], "cand_recs": crecs}
        log("stage 2 also gets the in-S1 competition / cross-source agreement features (--rescore)")
    rows = [("stage 1 only (all train S1s)", f1, t1)]
    results = {}
    for label, use_ce in [("stage 2, no cross-encoder (B only)", False), ("stage 2 + cross-encoder (B only)", True)]:
        Sb = _stack(Xb, p1[part_b], ce_b if use_ce else None, **rs_b)
        Sv = _stack(Xv, p1v, ce_v if use_ce else None, **rs_v)
        m = M.train(Sb, yb, Sv, yv)
        pv = m.predict(Sv, num_iteration=m.best_iteration)
        t, f, _ = M.tune_threshold(va.s1_key.values, va.cand_key.values, pv, yv, nt)
        rows.append((label, f, t))
        results[use_ce] = (m, t, pv)
    table = pd.DataFrame(rows, columns=["model", "val_f05", "threshold"])

    per = []
    for c in sorted(country.loc[val_keys].unique()):
        ks = val_keys[(country.loc[val_keys] == c).values]
        sel = va.s1_key.isin(ks).values
        row = {"country": c, "s1": len(ks)}
        for name, (p, t) in [("stage1", (p1v, t1)), ("stage2_no_ce", (results[False][2], results[False][1])),
                             ("stage2_ce", (results[True][2], results[True][1]))]:
            pred = M.one_s1_per_cand(va.s1_key.values, va.cand_key.values, p) & (p >= t)
            row[name] = M.macro_f_beta_arrays(va.s1_key.values[sel], pred[sel], yv[sel], nt.loc[ks])
        per.append(row)

    m2 = results[True][0]
    imp = pd.Series(m2.feature_importance("gain"), index=m2.feature_name()).sort_values(ascending=False)
    imp = (imp / imp.sum() * 100).round(1)
    m2.save_model(str(folder / "stage2.txt"), num_iteration=m2.best_iteration)
    meta = {"threshold": results[True][1], "band": [args.band_lo, args.band_hi], "backend": args.backend,
            "rescore": bool(args.rescore),
            "val": {r[0]: round(r[1], 4) for r in rows}}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))

    lines = [
        "=== cross-encoder results (paste this back) ===",
        f"model {args.name}: backend {args.backend}" + (f" ({args.hf_model}, max_len {args.max_len})"
                                                        if args.backend == "hf" else "")
        + f", epochs {args.epochs}, batch {args.batch}, lr {args.lr}, GPU: {_env()}",
        f"candidates {args.cands}{' / ' + args.s1_sample if args.s1_sample else ''}: train S1s {len(train_keys):,}, "
        f"val S1s {len(val_keys):,}, blocking recall on val {yv.sum() / nt.sum():.4f}",
        f"band [{args.band_lo}, {args.band_hi}]: {band_tr.mean():.1%} of train pairs, {band_va.mean():.1%} of val "
        f"pairs; cross-encoder trained on {n_ce_pairs:,} pairs",
        f"AUC on val band pairs: cross-encoder {auc_band:.4f}, stage 1 {auc_p1_band:.4f}"
        + (f" (check-set AUC at end of training {val_auc:.4f})" if val_auc else ""),
        "",
        table.round(4).to_string(index=False),
        "",
        pd.DataFrame(per).round(4).to_string(index=False),
        "",
        "stage 2 top features (gain %): " + ", ".join(f"{k} {v}" for k, v in imp.head(6).items()),
        f"time: total {(time.time() - t_start) / 60:.0f} min this run (cross-encoder done at "
        f"{(t_ce - t_start) / 60:.0f} min)",
        "stage 1 is main's LightGBM on these same candidates, so stage 1 -> stage 2 + cross-encoder is the fair "
        "comparison",
        "=== end ===",
    ]
    text = "\n".join(lines)
    (folder / "results.txt").write_text(text + "\n")
    print("\n" + text)
    log(f"saved models/{args.name} (results also in models/{args.name}/results.txt)")


def _load(name):
    import lightgbm as lgb
    folder = REPO_ROOT / "models" / name
    meta = json.loads((folder / "meta.json").read_text())
    stage1 = [lgb.Booster(model_file=str(p)) for p in sorted(folder.glob("stage1_*.txt"))]
    return stage1, lgb.Booster(model_file=str(folder / "stage2.txt")), CE.load(folder / "ce"), meta


def _score(pairs, stage1, stage2, ce, meta, s1_recs, cand_recs, s1_text, cand_text):
    probs = np.empty(len(pairs), dtype=np.float32)
    done = 0
    for ch in chunks_by_s1(pairs, 500_000):
        X = pair_features(ch, s1_recs, cand_recs)
        p1 = stage1_predict(stage1, X)
        ce_logit, _ = ce_scores(ce, ch, p1, *meta["band"], s1_text, cand_text)
        rs = {"pairs": ch[["s1_key", "cand_key"]].reset_index(drop=True), "cand_recs": cand_recs} \
            if meta.get("rescore") else {}
        probs[done:done + len(ch)] = stage2.predict(_stack(X, p1, ce_logit, **rs))
        done += len(ch)
        log(f"scored {done:,} / {len(pairs):,}")
    return probs


def cmd_evaluate(args):
    check_data(("train",))
    stage1, stage2, ce, meta = _load(args.name)
    s1_keys, split, country, n_true, true_pairs = load_train_side()
    keys = s1_keys[split == args.split]
    pairs = labelled_candidates(args, keys, true_pairs).reset_index(drop=True)
    prob = _score(pairs, stage1, stage2, ce, meta, Records("train", ["s1"]), Records("train", ["s2", "s3"]),
                  Texts("train", ["s1"]), Texts("train", ["s2", "s3"]))
    pred = M.one_s1_per_cand(pairs.s1_key.values, pairs.cand_key.values, prob) & (prob >= meta["threshold"])
    f = M.macro_f_beta_arrays(pairs.s1_key.values, pred, pairs.label.values, n_true.loc[keys])
    print(f"{args.split} F0.5 = {f:.4f}  (model {args.name}, threshold {meta['threshold']})")


def cmd_predict(args):
    check_data(("test",))
    stage1, stage2, ce, meta = _load(args.name)
    s1_ids = load_normalized("test", "s1", columns=["entity_id"]).entity_id.tolist()
    cands = load_candidates(CACHE_DIR / f"{args.cands}_test.parquet")
    prob = _score(cands, stage1, stage2, ce, meta, Records("test", ["s1"]), Records("test", ["s2", "s3"]),
                  Texts("test", ["s1"]), Texts("test", ["s2", "s3"]))
    keep = M.one_s1_per_cand(cands.s1_key.values, cands.cand_key.values, prob) & (prob >= meta["threshold"])
    matches, candidates = {}, {}
    for s1, c, k in zip(key_to_id(cands.s1_key.values), key_to_id(cands.cand_key.values), keep):
        candidates.setdefault(s1, []).append(c)
        if k:
            matches.setdefault(s1, []).append(c)
    write_id_lists(matches, s1_ids, OUTPUT_DIR / MATCHING_FILE, kind="matching")
    write_id_lists(candidates, s1_ids, OUTPUT_DIR / CANDIDATE_FILE, kind="candidate")
    log(f"wrote outputs: {sum(len(v) for v in matches.values()):,} matches")


def main():
    ap = argparse.ArgumentParser(description="two-stage matcher with a cross-encoder feature")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, func in [("train", cmd_train), ("evaluate", cmd_evaluate), ("predict", cmd_predict)]:
        p = sub.add_parser(name)
        p.add_argument("--cands", default="candidates_temp", help="data/cache/<cands>_<split>.parquet")
        p.add_argument("--name", default="ce1", help="model folder under models/")
        if name == "train":
            p.add_argument("--train-s1", type=int, default=400_000)
            p.add_argument("--val-s1", type=int, default=0, help="limit val S1s (0 = all)")
            p.add_argument("--s1-sample", default="",
                           help="data/cache/<s1_sample>_train.parquet: only use these S1s (dev candidates on a sample)")
            p.add_argument("--backend", default="hf", choices=["hf", "char"])
            p.add_argument("--hf-model", default="microsoft/mdeberta-v3-base")
            p.add_argument("--max-len", type=int, default=128, help="hf: max tokens per pair")
            p.add_argument("--ce-share", type=float, default=0.5, help="share of train S1s for the cross-encoder")
            p.add_argument("--band-lo", type=float, default=0.05)
            p.add_argument("--band-hi", type=float, default=0.95)
            p.add_argument("--hard-lo", type=float, default=0.01)
            p.add_argument("--hard-hi", type=float, default=0.99)
            p.add_argument("--easy-share", type=float, default=0.05, help="share of easy pairs kept for training")
            p.add_argument("--ce-max-pairs", type=int, default=3_000_000)
            p.add_argument("--epochs", type=int, default=1)
            p.add_argument("--batch", type=int, default=64)
            p.add_argument("--lr", type=float, default=2e-5)
            p.add_argument("--rescore", action="store_true",
                           help="stage 2 also gets rescore.py's in-S1 competition / agreement features")
            p.add_argument("--ckpt-every", type=int, default=2000, help="cross-encoder checkpoint every N steps")
        if name == "evaluate":
            p.add_argument("--split", default="holdout", choices=["val", "holdout"])
        p.set_defaults(func=func)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
