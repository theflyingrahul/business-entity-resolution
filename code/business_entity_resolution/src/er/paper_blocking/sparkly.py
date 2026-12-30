"""Sparkly (Paulsen et al., VLDB 2023): BM25 top-k where each attribute is indexed with several analyzers
(words, character 3-grams) and "Sparkly Auto" picks which (attribute, analyzer) pairs to query with.
The paper uses Sparkly Auto and it was the best method on Abt-Buy.

Auto-selection here is a greedy forward search over the configs below. Two criteria:
  - unsup (Sparkly Auto, no labels): on sampled queries, how far the top-1 score stands out from the
    rest of the top k, (s1 - mean(s2..sk)) / s1, averaged. A good config makes the true match stand out.
  - labels: recall@k on labelled *train*-split S1s (we have labels, so this is the tuned variant)
Selection runs on a small corpus (the sample's true matches + random records of the same country) so it
is quick; the chosen configs are then run on the full corpus.

    python -m er.paper_blocking.sparkly                 # select (unsup) on train S1s, evaluate on val
    python -m er.paper_blocking.sparkly --select labels
    python -m er.paper_blocking.sparkly --configs name:3gram addr:word   # skip selection
"""

import argparse
import json

import numpy as np
import pandas as pd

from .bm25 import run
from .data import common_args, load_inputs, evaluate_and_save, load_corpus, load_queries, load_truth, log, recall_at_k

CANDIDATES = [(f, a) for f in ("name", "core", "addr") for a in ("word", "3gram")]


def unsup_score(cands, k):
    s = cands.sort_values(["s1_id", "block_score"], ascending=[True, False])
    s["r"] = s.groupby("s1_id").cumcount()
    top = s[s.r == 0].set_index("s1_id").block_score
    rest = s[(s.r > 0) & (s.r < k)].groupby("s1_id").block_score.mean()
    gap = ((top - rest.reindex(top.index).fillna(0)) / top.clip(lower=1e-9)).clip(0, 1)
    return float(gap.mean())


def selection_set(corpus, n_q, n_docs, seed):
    """Labelled train-split S1s + a small corpus (their matches + random records per country)."""
    q = load_queries("train", "train", n_q, seed)
    truth = load_truth(q.entity_id)
    want = {m for ms in truth.values() for m in ms}
    rng = np.random.default_rng(seed)
    parts = []
    for country, d in corpus.groupby("country"):
        extra = d.iloc[rng.choice(len(d), min(n_docs, len(d)), replace=False)]
        parts.append(pd.concat([d[d.entity_id.isin(want)], extra]).drop_duplicates("entity_id"))
    return q, truth, pd.concat(parts, ignore_index=True)


def select(q, truth, docs, how, k, max_configs, max_df, pool):
    chosen, best = [], -1.0
    history = []
    while len(chosen) < max_configs:
        scores = {}
        for cfg in CANDIDATES:
            if cfg in chosen:
                continue
            cands = run(q, docs, chosen + [cfg], k, max_df, pool)
            if how == "labels":
                scores[cfg] = float(recall_at_k(cands, q, truth, ks=(k,)).iloc[0][f"R@{k}"])
            else:
                scores[cfg] = unsup_score(cands, k)
            log(f"  {chosen + [cfg]}: {scores[cfg]:.4f}")
        cfg, s = max(scores.items(), key=lambda x: x[1])
        history.append({"configs": [":".join(c) for c in chosen + [cfg]], "score": s})
        if s <= best + 1e-4:
            break
        chosen.append(cfg)
        best = s
    return chosen, history


def main():
    ap = common_args(argparse.ArgumentParser())
    ap.add_argument("--select", default="unsup", choices=["unsup", "labels"])
    ap.add_argument("--configs", nargs="*", default=None, help="field:analyzer list, skips selection")
    ap.add_argument("--select-queries", type=int, default=2000)
    ap.add_argument("--select-docs", type=int, default=300000, help="random corpus records per country")
    ap.add_argument("--select-k", type=int, default=20)
    ap.add_argument("--max-configs", type=int, default=4)
    ap.add_argument("--max-df", type=int, default=20000)
    ap.add_argument("--pool", type=int, default=200)
    args = ap.parse_args()

    queries, corpus = load_inputs(args)
    info = vars(args).copy()
    if args.configs:
        configs = [tuple(c.split(":")) for c in args.configs]
    else:
        # selection always uses train-split S1s (never the val queries we report on)
        sel_corpus = corpus if args.split == "train" else load_corpus("train", sorted(queries.country.unique()))
        q, truth, docs = selection_set(sel_corpus, args.select_queries, args.select_docs, args.seed + 1)
        log(f"selecting configs ({args.select}) on {len(q):,} train S1s, {len(docs):,} records")
        configs, info["selection"] = select(q, truth, docs, args.select, args.select_k, args.max_configs,
                                            args.max_df, args.pool)
        del sel_corpus, docs
    info["configs"] = [":".join(c) for c in configs]
    log(f"configs: {info['configs']}")
    print(json.dumps(info.get("selection", []), indent=1))
    cands = run(queries, corpus, configs, args.k, args.max_df, args.pool)
    evaluate_and_save(args, args.name or f"sparkly_{args.select}", cands, queries, info)


if __name__ == "__main__":
    main()
