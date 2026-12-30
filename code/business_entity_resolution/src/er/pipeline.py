"""Main script. Run from code/business_entity_resolution/src:

    python -m er.pipeline train   [--cands candidates_temp] [--train-s1 400000] [--name v1] [--train-countries US]
    python -m er.pipeline evaluate [--split holdout] [--name v1]
    python -m er.pipeline predict [--cands candidates_temp] [--name v1]
    python -m er.pipeline train2  [--name v1] [--train-s1 300000]   (stage 2 on top of models/v1 -> models/v1_s2)
    python -m er.pipeline evaluate --split val --name v1 --edge-cases   (+ blocking / matcher per edge case)
    python -m er.pipeline blocking --cands candidates_temp [--rescue-cands other]   (edge cases, no model)

evaluate / predict with --name v1_s2 run stage 1 then stage 2.

France is only in test. To see what a country the model never saw costs, leave one out of training
(`train --train-countries US --name loco_us`) and compare India in the per-country table with a normal
model. See docs/UNSEEN_COUNTRY.md.

Candidates are read from data/cache/<cands>_<split>.parquet (columns s1_id, cand_id, block_score).
Models are saved in models/<name>/ (gitignored).
"""

import argparse
import sys
import time

import numpy as np
import pandas as pd

from . import model as M
from . import rescore as R
from .config import CACHE_DIR, CANDIDATE_FILE, MATCHING_FILE, OUTPUT_DIR, REPO_ROOT, TEST_DIR, check_data, ground_truth_path
from .features import FEATURES, Records, chunks_by_s1, id_to_key, key_to_id, load_candidates, pair_features, pair_features_parallel
from .io import read_ground_truth, write_rows
from .normalize import load_normalized
from .split import split_of

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def build_features(pairs, s1_recs, cand_recs):
    """Features for all pairs, on several processes (ER_WORKERS sets how many, default up to 8)."""
    return pair_features_parallel(pairs, s1_recs, cand_recs)


def load_train_side():
    """S1 keys, their split, country and number of true matches, plus the true pairs."""
    s1_ids = load_normalized("train", "s1", columns=["entity_id", "country"])
    s1_keys = id_to_key(s1_ids.entity_id)
    split = np.array([split_of(i) for i in s1_ids.entity_id])
    country = pd.Series(s1_ids.country.values, index=s1_keys)
    gt = read_ground_truth(ground_truth_path())
    n_true = pd.Series([len(gt[i]) for i in s1_ids.entity_id], index=s1_keys)
    true_pairs = pd.DataFrame([(s1, m) for s1, ms in gt.items() for m in ms], columns=["s1", "c"])
    true_pairs = pd.DataFrame({"s1_key": id_to_key(true_pairs.s1), "cand_key": id_to_key(true_pairs.c), "label": True})
    log("loaded ground truth and split")
    return s1_keys, split, country, n_true, true_pairs


def labelled_candidates(args, keys, true_pairs):
    """Train candidates of the given S1 keys only, with labels. The per-candidate stats (how many S1s a
    candidate is shared with) are computed on all pairs first, like on test."""
    cands = load_candidates(CACHE_DIR / f"{args.cands}_train.parquet")
    cands = cands[cands.s1_key.isin(keys)]
    cands = cands.merge(true_pairs, on=["s1_key", "cand_key"], how="left")
    cands["label"] = cands.label.notna()
    cands = cands.sort_values(["s1_key", "cand_key"], ignore_index=True)
    log(f"candidates for {len(keys):,} S1s: {len(cands):,}")
    return cands


def stage1_train_keys(s1_keys, split, n, rng, country=None, countries=None):
    """The train S1s stage 1 is fit on (same draw as before stage 2 existed, so old models stay valid).
    countries: only S1s of these countries (train --train-countries)."""
    train_keys = s1_keys[split == "train"]
    if countries:
        train_keys = train_keys[country.loc[train_keys].isin(countries).values]
    return rng.choice(train_keys, min(n, len(train_keys)), replace=False)


def cmd_train(args):
    check_data(("train",))
    rng = np.random.default_rng(0)
    s1_keys, split, country, n_true, true_pairs = load_train_side()

    countries = args.train_countries.split(",") if args.train_countries else None
    train_keys = stage1_train_keys(s1_keys, split, args.train_s1, rng, country, countries)
    if countries:
        log(f"training on {countries} only, the other countries count as unseen")
    val_keys = s1_keys[split == "val"]
    if args.val_s1:
        val_keys = rng.choice(val_keys, min(args.val_s1, len(val_keys)), replace=False)
    cands = labelled_candidates(args, np.concatenate([train_keys, val_keys]), true_pairs)
    del true_pairs

    s1_recs = Records("train", ["s1"])
    cand_recs = Records("train", ["s2", "s3"])
    log("loaded records")

    tr = cands[cands.s1_key.isin(train_keys)]
    va = cands[cands.s1_key.isin(val_keys)]
    del cands
    X, y = build_features(tr, s1_recs, cand_recs), tr.label.values
    log(f"train features: {X.shape}, positives {y.mean():.3f}")
    Xv, yv = build_features(va, s1_recs, cand_recs), va.label.values
    log(f"val features: {Xv.shape}")
    del s1_recs, cand_recs

    # early stopping and tuning only use val S1s of the training countries, so a left-out country stays unseen
    # (nothing changes when training on every country)
    all_val = val_keys
    if countries:
        val_keys = val_keys[country.loc[val_keys].isin(countries).values]
    seen = va.s1_key.isin(val_keys).values
    model = M.train(X, y, Xv[seen], yv[seen])
    log(f"trained, best iteration {model.best_iteration}")
    pv_all = model.predict(Xv, num_iteration=model.best_iteration)
    by_c = M.tune_by_country(va.s1_key.values, va.cand_key.values, pv_all, yv, n_true.loc[all_val], country)
    va, pv, yv = va[seen], pv_all[seen], yv[seen]

    nt = n_true.loc[val_keys]
    t, f, table = M.tune_threshold(va.s1_key.values, va.cand_key.values, pv, yv, nt)
    recall_ceiling = yv.sum() / nt.sum()
    print(table.to_string(index=False))
    print(f"\nval S1s: {len(val_keys):,}  blocking recall on val: {recall_ceiling:.4f}")
    print(f"best threshold {t}  ->  val F0.5 = {f:.4f}")
    by_c["seen"] = by_c.country.isin(countries or by_c.country)
    print("per country on val, each with its own best threshold:\n" + by_c.round(4).to_string(index=False))
    floor, f_ef, _ = M.tune_expected_f(va.s1_key.values, va.cand_key.values, pv, yv, nt)
    print(f"expected-F0.5 per S1, floor {floor}  ->  val F0.5 = {f_ef:.4f}")
    decision = "expected_f" if f_ef > f else "threshold"
    imp = pd.Series(model.feature_importance("gain"), index=model.feature_name()).sort_values(ascending=False)
    print("\ntop features (gain):\n" + (imp / imp.sum() * 100).round(1).head(15).to_string())

    M.save(model, t, REPO_ROOT / "models" / args.name, decision=decision, floor=floor, train_s1=int(args.train_s1),
           **({"train_countries": countries} if countries else {}))
    log(f"saved models/{args.name}")


# ---------------------------------------------------------------- stage 2

def load_scorer(name):
    """Returns (score(pairs, s1_recs, cand_recs) -> probs, threshold, meta). Handles stage-1 and stage-2 models;
    meta is the one of the model whose scores come out, so M.decide uses the right decision."""
    folder = REPO_ROOT / "models" / name
    meta = M.load_meta(folder)
    m1, t1 = M.load(REPO_ROOT / "models" / meta["stage1"]) if "stage1" in meta else M.load(folder)
    if "stage1" not in meta:
        return (lambda ch, a, b: M.predict(m1, pair_features_parallel(ch, a, b))), t1, meta
    m2, t2 = M.load(folder)

    def score(ch, a, b):
        X1 = pair_features_parallel(ch, a, b)
        return M.predict(m2, R.stage2_matrix(ch, X1, M.predict(m1, X1), b))
    return score, t2, meta


def score_pairs(score, pairs, s1_recs, cand_recs):
    parts = [score(ch, s1_recs, cand_recs) for ch in chunks_by_s1(pairs, size=6_000_000)]
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)


def cmd_train2(args):
    """Stage 2 on top of models/<name>: fit on train S1s stage 1 never saw, tune the threshold on val,
    and print stage 1 vs stage 2 on the same val S1s."""
    check_data(("train",))
    folder1 = REPO_ROOT / "models" / args.name
    meta1 = M.load_meta(folder1)
    m1, _ = M.load(folder1)
    s1_keys, split, country, n_true, true_pairs = load_train_side()

    rng = np.random.default_rng(0)
    used = set(stage1_train_keys(s1_keys, split, meta1.get("train_s1", 400_000), rng, country,
                                 meta1.get("train_countries")).tolist())
    rest = np.array([k for k in s1_keys[split == "train"] if k not in used])
    rng2 = np.random.default_rng(1)
    s2_keys = rng2.choice(rest, min(args.train_s1, len(rest)), replace=False)
    stop_keys, fit_keys = s2_keys[: len(s2_keys) // 10], s2_keys[len(s2_keys) // 10:]
    val_keys = s1_keys[split == "val"]
    if args.val_s1:
        val_keys = rng2.choice(val_keys, min(args.val_s1, len(val_keys)), replace=False)
    log(f"stage 2 S1s: fit {len(fit_keys):,}, early stop {len(stop_keys):,}, val {len(val_keys):,}")
    cands = labelled_candidates(args, np.concatenate([fit_keys, stop_keys, val_keys]), true_pairs)
    del true_pairs

    s1_recs = Records("train", ["s1"])
    cand_recs = Records("train", ["s2", "s3"])
    log("loaded records")

    def feats(keys, what):
        pairs = cands.loc[cands.s1_key.isin(keys)]
        p1, X2 = [], []
        for ch in chunks_by_s1(pairs):
            X1 = pair_features(ch, s1_recs, cand_recs)
            p = M.predict(m1, X1)
            p1.append(p)
            X2.append(R.stage2_matrix(ch, X1, p, cand_recs))
        log(f"{what}: {len(pairs):,} pairs")
        return pairs, np.concatenate(p1), pd.concat(X2, ignore_index=True)

    fit, _, X = feats(fit_keys, "fit")
    stop, _, Xs = feats(stop_keys, "early stop")
    va, pv1, Xv = feats(val_keys, "val")

    m2 = R.train(X, fit.label.values, Xs, stop.label.values)
    log(f"trained stage 2, best iteration {m2.best_iteration}")
    pv2 = m2.predict(Xv, num_iteration=m2.best_iteration)

    nt = n_true.loc[val_keys]
    yv = va.label.values
    sk, ck = va.s1_key.values, va.cand_key.values
    ta, fa, _ = M.tune_threshold(sk, ck, pv1, yv, nt)
    tb, fb, table = M.tune_threshold(sk, ck, pv2, yv, nt)
    print(table.to_string(index=False))
    print(f"\nval S1s: {len(val_keys):,}  blocking recall on val: {yv.sum() / nt.sum():.4f}")
    print(f"stage 1 ({args.name}): threshold {ta}  ->  val F0.5 = {fa:.4f}")
    print(f"stage 2:            threshold {tb}  ->  val F0.5 = {fb:.4f}   ({fb - fa:+.4f})")
    for c in country.unique():
        ks = val_keys[(country.loc[val_keys] == c).values]
        sel = va.s1_key.isin(ks).values
        f1 = M.macro_f_beta_arrays(sk[sel], (M.one_s1_per_cand(sk, ck, pv1) & (pv1 >= ta))[sel], yv[sel], nt.loc[ks])
        f2 = M.macro_f_beta_arrays(sk[sel], (M.one_s1_per_cand(sk, ck, pv2) & (pv2 >= tb))[sel], yv[sel], nt.loc[ks])
        print(f"  {c}: {len(ks):,} S1s  stage 1 {f1:.4f}  stage 2 {f2:.4f}")
    imp = pd.Series(m2.feature_importance("gain"), index=m2.feature_name()).sort_values(ascending=False)
    print("\ntop stage-2 features (gain):\n" + (imp / imp.sum() * 100).round(1).head(15).to_string())

    out = REPO_ROOT / "models" / f"{args.name}_s2"
    M.save(m2, tb, out, decision="threshold", stage1=args.name)
    log(f"saved models/{args.name}_s2")


def cmd_evaluate(args):
    """Score a trained model on val or holdout, with a breakdown by country and no-match S1s."""
    check_data(("train",))
    score, threshold, meta = load_scorer(args.name)
    s1_keys, split, country, n_true, true_pairs = load_train_side()
    keys = s1_keys[split == args.split]
    pairs = labelled_candidates(args, keys, true_pairs)
    del true_pairs
    prob = score_pairs(score, pairs, Records("train", ["s1"]), Records("train", ["s2", "s3"]))
    y = pairs.label.values
    pred = M.decide(pairs.s1_key.values, pairs.cand_key.values, prob, meta)
    nt = n_true.loc[keys]
    rows = []
    groups = [("all", np.ones(len(keys), bool))]
    groups += [(c, (country.loc[keys] == c).values) for c in country.unique()]
    groups += [("no-match S1s", (nt == 0).values), ("has matches", (nt > 0).values)]
    for name, mask in groups:
        ks = keys[mask]
        sel = pairs.s1_key.isin(ks).values
        rows.append({
            "group": name, "s1": len(ks),
            "f05": M.macro_f_beta_arrays(pairs.s1_key.values[sel], pred[sel], y[sel], nt.loc[ks]),
            "best_possible": M.macro_f_beta_arrays(pairs.s1_key.values[sel], y[sel], y[sel], nt.loc[ks]),
            "precision": (pred[sel] & y[sel]).sum() / max(pred[sel].sum(), 1),
            "recall": (pred[sel] & y[sel]).sum() / max(nt.loc[ks].sum(), 1),
        })
    print(f"\n{args.split}, model {args.name}, decision {meta.get('decision', 'threshold')}, "
          f"threshold {threshold}, floor {meta.get('floor')}")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("best_possible = score if the model were perfect on these candidates (blocking limit)")
    if args.edge_cases:
        edge_case_report(args, keys, pairs, pred, meta)


def edge_case_report(args, keys, pairs, pred=None, meta=None):
    """Rahul's 36-case checklist: blocking recall and matcher F0.5 / recall per edge case (er/edge_cases.py)."""
    from . import edge_cases as E
    s1_tags, pair_tags = E.tag_split(args.split)
    s1_tags = s1_tags.loc[keys]
    rescue = None
    if args.rescue_cands:
        rescue = load_candidates(CACHE_DIR / f"{args.rescue_cands}_train.parquet")
        rescue = rescue[rescue.s1_key.isin(keys)]
    E.report(s1_tags, pair_tags[pair_tags.s1_key.isin(keys)], pairs, pred=pred, rescue=rescue, model_meta=meta)


def cmd_blocking(args):
    """Edge-case breakdown of a candidate set alone (no model): blocking recall per case, recall@k, block sizes."""
    check_data(("train",))
    s1_keys, split, country, n_true, true_pairs = load_train_side()
    keys = s1_keys[split == args.split]
    pairs = load_candidates(CACHE_DIR / f"{args.cands}_train.parquet")
    pairs = pairs[pairs.s1_key.isin(keys)]
    log(f"{args.cands}: {len(pairs):,} candidates for {len(keys):,} {args.split} S1s")
    edge_case_report(args, keys, pairs)


def cmd_predict(args):
    check_data(("test",))
    score, threshold, meta = load_scorer(args.name)
    s1_df = load_normalized("test", "s1", columns=["entity_id", "country"])
    s1_ids = s1_df.entity_id.tolist()

    cands = load_candidates(CACHE_DIR / f"{args.cands}_test.parquet")
    log(f"candidates: {len(cands):,}")
    s1_recs = Records("test", ["s1"])
    cand_recs = Records("test", ["s2", "s3"])
    log("loaded records")

    probs = np.empty(len(cands), dtype=np.float32)
    done = 0
    for ch in chunks_by_s1(cands, size=6_000_000):  # big batches: the features inside run on several processes
        probs[done:done + len(ch)] = score(ch, s1_recs, cand_recs)
        done += len(ch)
        log(f"scored {done:,} / {len(cands):,}")

    keep = M.decide(cands.s1_key.values, cands.cand_key.values, probs, meta)

    # pairs are sorted by S1, so each S1's candidates are one slice. Write S1 by S1 to keep memory low.
    s1k, ck = cands.s1_key.values, cands.cand_key.values
    cut = np.flatnonzero(np.r_[True, s1k[1:] != s1k[:-1], True])
    where = dict(zip(s1k[cut[:-1]].tolist(), zip(cut[:-1].tolist(), cut[1:].tolist())))
    s1_keys = id_to_key(s1_ids)

    def rows(matched_only):
        for sid, k in zip(s1_ids, s1_keys.tolist()):
            if k not in where:
                yield sid, []
                continue
            a, b = where[k]
            sel = ck[a:b][keep[a:b]] if matched_only else ck[a:b]
            yield sid, key_to_id(sel)

    write_rows(rows(True), OUTPUT_DIR / MATCHING_FILE, kind="matching")
    write_rows(rows(False), OUTPUT_DIR / CANDIDATE_FILE, kind="candidate")
    n_s1_with = pd.Series(keep).groupby(s1k).any().sum()
    log(f"wrote outputs: {keep.sum():,} matches, {n_s1_with:,} of {len(s1_ids):,} S1s have at least one, "
        f"decision {meta.get('decision', 'threshold')}, threshold {threshold}, floor {meta.get('floor')}")
    # sanity check, France has no labels: in train 5.6% of S1s have no match
    matched = np.isin(s1_keys, np.unique(s1k[keep]))
    for c, r in pd.Series(~matched).groupby(s1_df.country.values).mean().items():
        log(f"  {c}: no match predicted for {r:.1%} of S1s")


def main():
    parser = argparse.ArgumentParser(description="train or predict")
    sub = parser.add_subparsers(dest="cmd", required=True)
    commands = [("train", cmd_train), ("train2", cmd_train2), ("evaluate", cmd_evaluate), ("predict", cmd_predict),
                ("blocking", cmd_blocking)]
    for name, func in commands:
        p = sub.add_parser(name)
        p.add_argument("--cands", default="candidates_temp", help="data/cache/<cands>_<split>.parquet")
        p.add_argument("--name", default="v1", help="model folder under models/")
        if name in ("train", "train2"):
            p.add_argument("--train-s1", type=int, default=400_000 if name == "train" else 300_000,
                           help="how many train S1s to fit on (train2: S1s not used by stage 1)")
            p.add_argument("--val-s1", type=int, default=0, help="limit val S1s (0 = all), for quick tests")
        if name == "train":
            p.add_argument("--train-countries", default="",
                           help="comma list, e.g. US: fit on these only, the others show up as unseen in the "
                                "per-country table (a stand-in for France)")
        if name in ("evaluate", "blocking"):
            p.add_argument("--split", default="holdout" if name == "evaluate" else "val", choices=["val", "holdout"])
            p.add_argument("--rescue-cands", default="",
                           help="a second candidate set: how many true pairs it finds that --cands misses (case 30)")
        if name == "evaluate":
            p.add_argument("--edge-cases", action="store_true",
                           help="add the per-edge-case tables (er/edge_cases.py; tagging takes ~3 min once, then cached)")
        p.set_defaults(func=func)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
