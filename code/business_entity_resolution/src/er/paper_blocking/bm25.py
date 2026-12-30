"""BM25 blocking, as in the paper (rank-bm25 on the whole record; here the same scoring with sparse
matrices so it scales to 6M records). Not trained, so no in/out-of-distribution difference.

    python -m er.paper_blocking.bm25                      # 20k val S1s, recall@k table
    python -m er.paper_blocking.bm25 --field core_addr    # core name instead of full name
    python -m er.paper_blocking.bm25 --split test --n-queries 0 --name bm25_test   # full test candidates
"""

import argparse

import pandas as pd

from .data import RUNS_DIR, common_args, evaluate_and_save, load_inputs, log, topk_frame
from .sparse import Index, search


def run(queries, corpus, configs, k, max_df, pool, weights=None, k1=1.2, b=0.75, parts_dir=None, group=200000):
    """Top-k per query, per country. With parts_dir, queries go in groups of `group` and each group's
    result is saved there, so a stopped run picks up where it was."""
    out = []
    for country, q in queries.groupby("country"):
        groups = [q.iloc[i:i + group] for i in range(0, len(q), group)] if parts_dir else [q]
        files = [parts_dir / f"{country}_{g:03d}.parquet" for g in range(len(groups))] if parts_dir else [None]
        if parts_dir and all(f.exists() for f in files):
            out += [pd.read_parquet(f) for f in files]
            continue
        docs = corpus[corpus.country == country]
        log(f"{country}: indexing {len(docs):,} records, {len(q):,} queries, configs {configs}")
        index = Index(docs, configs, k1=k1, b=b, weights=weights)
        for qg, f in zip(groups, files):
            if f is not None and f.exists():
                out.append(pd.read_parquet(f))
                continue
            idx, sc = search(index, index.query(qg), k=k, max_df=max_df, pool=pool)
            res = topk_frame(qg.entity_id.to_numpy(), index.ids, idx, sc)
            if f is not None:
                res.to_parquet(f, index=False)
                log(f"  {country}: {f.name} done")
            out.append(res)
        del index
    return pd.concat(out, ignore_index=True)


def main():
    ap = common_args(argparse.ArgumentParser())
    ap.add_argument("--field", default="full", help="full / core / name / addr, or core_addr = core + addr fields")
    ap.add_argument("--configs", nargs="*", default=None, help="field:analyzer list, overrides --field/--analyzer")
    ap.add_argument("--weights", nargs="*", type=float, default=None, help="one weight per config")
    ap.add_argument("--analyzer", default="word", choices=["word", "3gram"], help="3gram = character 3-grams")
    ap.add_argument("--max-df", type=int, default=20000, help="terms in more records than this only rescore (0 = exact)")
    ap.add_argument("--pool", type=int, default=200)
    ap.add_argument("--k1", type=float, default=1.2)
    ap.add_argument("--b", type=float, default=0.75)
    args = ap.parse_args()
    a = args.analyzer
    configs = [("core", a), ("addr", a)] if args.field == "core_addr" else [(args.field, a)]
    if args.configs:
        configs = [tuple(c.split(":")) for c in args.configs]
    queries, corpus = load_inputs(args)
    name = args.name or ("bm25_" + "+".join(args.configs) if args.configs else
                         f"bm25_{args.field}" + ("_3gram" if a == "3gram" else ""))
    parts = None
    if len(queries) > 100000:  # big runs save each group of queries, so they can resume
        parts = RUNS_DIR / name / "parts"
        parts.mkdir(parents=True, exist_ok=True)
    cands = run(queries, corpus, configs, args.k, args.max_df or None, args.pool, weights=args.weights, k1=args.k1, b=args.b,
                parts_dir=parts)
    evaluate_and_save(args, name, cands, queries)


if __name__ == "__main__":
    main()
