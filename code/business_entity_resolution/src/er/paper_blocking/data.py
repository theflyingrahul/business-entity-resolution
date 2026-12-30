"""Shared bits for the paper's blocking methods: which S1s to query, the S2/S3 corpus, the text each method
sees, and the recall@k evaluation.

Evaluation follows the paper: each S1 keeps its top k candidates and we report the share of true pairs
found, for several k. Queries are a fixed sample of *val* S1s (er/split.py), the corpus is every S2/S3
record of the same country, same as at test time.
"""

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import OUTPUT_DIR, ground_truth_path
from ..normalize import load_normalized, name_core
from ..split import split_of

KS = (1, 2, 5, 10, 16, 20, 30, 50)
COLS = ["entity_id", "country", "name_norm", "name_alt", "name_core", "addr_norm"]
RUNS_DIR = OUTPUT_DIR / "paper_blocking"


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


_DIGRAPHS = [("ph", "f"), ("sh", "s"), ("ch", "k"), ("th", "t"), ("dh", "d"), ("bh", "b"), ("kh", "k"),
             ("gh", "g"), ("ck", "k"), ("c", "k"), ("q", "k"), ("j", "g"), ("z", "s"), ("w", "v"), ("x", "ks")]
_VOWELS = re.compile("[aeiouyh]")
_REPEAT = re.compile(r"(.)\1+")


def skeleton(text):
    """Phonetic consonant skeleton of each word, so transliterated Indian names line up with the English
    ones S1 uses: 'shakti urban products' and 'skti arbn prodkts' both give 'skt rbn prdkts',
    'real modern food' / 'riyl modrn phud' give 'rl mdrn fd' / 'rl mdrn fd'. Digits are kept."""
    out = []
    for w in text.split():
        for a, b in _DIGRAPHS:
            w = w.replace(a, b)
        w = _REPEAT.sub(r"\1", _VOWELS.sub("", w))
        if w:
            out.append(w)
    return " ".join(out)


def add_text(df):
    """Adds the text fields every method picks from.

    name  = full normalized name, plus the dba/aka name if it isn't already in it
    core  = core name (legal/filler words removed) + core of the dba name
    addr  = normalized address
    full  = name + addr (what the paper's BM25 and PLMs see)
    skel  = consonant skeleton of core (see skeleton())
    """
    alt = df.name_alt.fillna("").astype(str).tolist()
    nn = df.name_norm.astype(str).tolist()
    nc = df.name_core.astype(str).tolist()
    name = [n if not a or a in n else f"{n} {a}" for n, a in zip(nn, alt)]
    core = [c if not a else f"{c} {name_core(a)}" for c, a in zip(nc, alt)]
    addr = df.addr_norm.astype(str).tolist()
    return pd.DataFrame({
        "entity_id": df.entity_id.astype(str).to_numpy(),
        "country": df.country.astype(str).to_numpy(),
        "name": name, "core": core, "addr": addr,
        "full": [f"{a} {b}".strip() for a, b in zip(name, addr)],
        "skel": [skeleton(c) for c in core],
    })


# how records are turned into text for PLMs; set_text_format("plain", "query: ") for e5-style models
TEXT_FORMAT = {"style": "cols", "prefix": ""}


def set_text_format(style="cols", prefix=""):
    TEXT_FORMAT.update(style=style, prefix=prefix)


def serialize(df):
    """The paper's input format for PLMs: [COL] attr [VAL] value ... (Ditto / Sudowoodo style), or
    "prefix name, address" (plain) for models pre-trained on natural text like multilingual-e5."""
    p = TEXT_FORMAT["prefix"]
    if TEXT_FORMAT["style"] == "plain":
        return [f"{p}{n}, {a}" if a else f"{p}{n}" for n, a in zip(df.name, df.addr)]
    return [f"{p}[COL] name [VAL] {n} [COL] address [VAL] {a}" for n, a in zip(df.name, df.addr)]


def load_corpus(split="train", countries=None):
    """All S2 + S3 records of a split as text fields."""
    parts = []
    for src in ("s2", "s3"):
        d = load_normalized(split, src, columns=COLS)
        if countries:
            d = d[d.country.isin(countries)]
        parts.append(add_text(d))
    return pd.concat(parts, ignore_index=True)


def load_queries(split="train", which="val", n=20000, seed=0, countries=None):
    """S1 records to query.

    split="train": which = "val" / "train" / "holdout" picks S1s by er/split.py; n samples that many
    (0 = all of them). split="test": every test S1 (which and n are ignored unless n > 0).
    """
    s1 = load_normalized(split, "s1", columns=COLS)
    if countries:
        s1 = s1[s1.country.isin(countries)]
    if split == "train" and which != "all":
        s1 = s1[[split_of(i) == which for i in s1.entity_id]]
    if n and len(s1) > n:
        s1 = s1.sample(n=n, random_state=seed)
    return add_text(s1.reset_index(drop=True))


def load_truth(s1_ids):
    """{s1_id: set of true S2/S3 ids} for the given train S1s (missing = no match)."""
    want = set(s1_ids)
    gt = pd.read_csv(ground_truth_path(), sep="\t", dtype=str, keep_default_na=False, quoting=3)
    gt = gt[gt.source1_entity_id.isin(want)]
    return {s: set(m.split(",")) if m else set() for s, m in zip(gt.source1_entity_id, gt.matched_entity_ids)}


def train_pairs(split="train", which="train", n_s1=200000, seed=0, countries=None):
    """(S1 row, matched S2/S3 row) text pairs from labelled train S1s, for the trainable methods."""
    q = load_queries(split, which, n_s1, seed, countries)
    truth = load_truth(q.entity_id)
    s1_idx, cand_ids = [], []
    for i, s in enumerate(q.entity_id):
        for c in truth.get(s, ()):
            s1_idx.append(i)
            cand_ids.append(c)
    return q, np.array(s1_idx), cand_ids


def recall_at_k(cands, queries, truth, ks=KS):
    """cands: DataFrame s1_id, cand_id, block_score (higher = better). Returns a DataFrame with one row per
    country + "all": recall@k columns, S1s evaluated and true pairs."""
    c = cands[cands.s1_id.isin(set(queries.entity_id))].copy()
    c = c.sort_values(["s1_id", "block_score"], ascending=[True, False], kind="stable")
    c["rank"] = c.groupby("s1_id").cumcount() + 1
    true_pairs = {(s, m) for s, ms in truth.items() for m in ms}
    c["hit"] = [(s, m) in true_pairs for s, m in zip(c.s1_id, c.cand_id)]
    country = dict(zip(queries.entity_id, queries.country))
    n_true = pd.Series({s: len(truth.get(s, ())) for s in queries.entity_id})
    c["country"] = c.s1_id.map(country)
    rows = []
    for name, ids in [("all", queries.entity_id)] + [(k, g.entity_id) for k, g in queries.groupby("country")]:
        ids = set(ids)
        sub = c[c.s1_id.isin(ids)]
        tot = int(n_true[list(ids)].sum())
        row = {"country": name, "s1": len(ids), "true_pairs": tot}
        for k in ks:
            row[f"R@{k}"] = round(100 * sub.hit[sub["rank"] <= k].sum() / max(tot, 1), 2)
        row["cands_per_s1"] = round(len(sub) / max(len(ids), 1), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def save_run(name, cands, table=None, info=None):
    """Writes output/paper_blocking/<name>/candidates.parquet (+ recall.csv / info.json)."""
    out = RUNS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    cands[["s1_id", "cand_id", "block_score"]].to_parquet(out / "candidates.parquet", index=False)
    if table is not None:
        table.to_csv(out / "recall.csv", index=False)
        log(f"{name}\n{table.to_string(index=False)}")
    if info:
        (out / "info.json").write_text(json.dumps(info, indent=2, default=str))
    return out


def topk_frame(q_ids, d_ids, idx, scores):
    """(n_q, k) index/score arrays -> long candidates DataFrame, dropping -1 / -inf padding."""
    ok = (idx >= 0) & np.isfinite(scores)
    rows = np.nonzero(ok)
    return pd.DataFrame({
        "s1_id": np.asarray(q_ids)[rows[0]],
        "cand_id": np.asarray(d_ids)[idx[ok]],
        "block_score": scores[ok].astype(np.float32),
    })


def common_args(ap):
    """CLI arguments every method shares."""
    ap.add_argument("--name", default=None, help="run name (folder under output/paper_blocking)")
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--queries", default="val", help="val / train / holdout / all (train split only)")
    ap.add_argument("--n-queries", type=int, default=20000, help="sample size, 0 = every S1")
    ap.add_argument("--countries", nargs="*", default=None, help="only these countries, e.g. US India")
    ap.add_argument("--k", type=int, default=50, help="candidates kept per S1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--corpus-sample", type=int, default=0,
                    help="debug only: corpus = the queries' true matches + this many random records per country")
    return ap


def load_inputs(args):
    """Queries and the same-country corpus for a run (see common_args)."""
    queries = load_queries(args.split, args.queries, args.n_queries, args.seed, args.countries)
    corpus = load_corpus(args.split, sorted(queries.country.unique()))
    if args.corpus_sample:
        want = {m for ms in load_truth(queries.entity_id).values() for m in ms} if args.split == "train" else set()
        keep = corpus.entity_id.isin(want).to_numpy()
        rng = np.random.default_rng(args.seed)
        for _, g in corpus.groupby("country"):
            keep[rng.choice(g.index.to_numpy(), min(args.corpus_sample, len(g)), replace=False)] = True
        corpus = corpus[keep].reset_index(drop=True)
        log(f"corpus sample: {len(corpus):,} records (debug run, recall is optimistic)")
    return queries, corpus


def evaluate_and_save(args, name, cands, queries, info=None):
    table = None
    if args.split == "train":
        table = recall_at_k(cands, queries, load_truth(queries.entity_id))
    return save_run(name, cands, table, info or vars(args))


def load_candidates_file(path, queries):
    """An existing candidates parquet (e.g. the temp blocker), restricted to our queries."""
    c = pd.read_parquet(path, columns=["s1_id", "cand_id", "block_score"])
    return c[c.s1_id.isin(set(queries.entity_id))]


if __name__ == "__main__":
    # score an existing candidates file on the same query sample, e.g. the temp blocker:
    #   python -m er.paper_blocking.data data/cache/candidates_temp_train.parquet temp_blocker
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("name")
    common_args(ap)
    a = ap.parse_args()
    qs = load_queries(a.split, a.queries, a.n_queries, a.seed, a.countries)
    cs = load_candidates_file(Path(a.path), qs)
    save_run(a.name, cs, recall_at_k(cs, qs, load_truth(qs.entity_id)), vars(a))
