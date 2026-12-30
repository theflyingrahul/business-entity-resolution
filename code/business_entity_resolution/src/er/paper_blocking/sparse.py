"""BM25 top-k search with scipy sparse matrices (no Lucene / Java needed).

A "config" is one (field, analyzer) pair, e.g. ("name", "3gram"). Several configs are scored like a
Lucene boolean query over several indexed fields: the BM25 score of each config is added up. Each
config has its own vocabulary, document lengths and idf.

Exact BM25 over 6M records is slow because of very common terms (state codes, "st", "rd"): their
posting lists are millions long. So search runs in two steps:
  1. score only with terms that appear in <= `max_df` records, keep the best `pool` records per query
  2. add the common terms' part of the score to those records and keep the top k
A record that shares no rare term with the query can be missed in step 1; for queries with fewer than
`pool` hits in step 1 we fall back to exact scoring. max_df=None gives exact search everywhere.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

ANALYZERS = {
    "word": dict(analyzer=str.split),
    "3gram": dict(analyzer="char_wb", ngram_range=(3, 3), lowercase=False),
}


def lucene_idf(df, n):
    return np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)


class Config:
    """BM25 index of one (field, analyzer) over the corpus."""

    def __init__(self, field, analyzer, docs, k1=1.2, b=0.75):
        self.field, self.analyzer, self.k1, self.b = field, analyzer, k1, b
        self.vec = CountVectorizer(dtype=np.float32, **ANALYZERS[analyzer])
        tf = self.vec.fit_transform(docs).tocsr()
        n = tf.shape[0]
        self.df = np.bincount(tf.indices, minlength=tf.shape[1]).astype(np.int64)
        self.idf = lucene_idf(self.df, n)
        dl = np.asarray(tf.sum(1)).ravel()
        norm = k1 * (1 - b + b * dl / max(dl.mean(), 1e-9))
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        tf.data = tf.data * (k1 + 1) / (tf.data + norm[rows]) * self.idf[tf.indices]
        self.W = tf

    def query(self, texts):
        """Binary query vectors (Lucene adds one clause per distinct term)."""
        q = self.vec.transform(texts).tocsr()
        q.data[:] = 1
        return q


class Index:
    """Several configs side by side = one wide BM25 matrix."""

    def __init__(self, corpus, configs, k1=1.2, b=0.75, weights=None):
        self.configs = [Config(f, a, corpus[f].tolist(), k1, b) for f, a in configs]
        w = weights or [1.0] * len(configs)
        self.W = sp.hstack([c.W * wi for c, wi in zip(self.configs, w)], format="csr", dtype=np.float32)
        self.df = np.concatenate([c.df for c in self.configs])
        self.ids = corpus.entity_id.to_numpy()

    def query(self, queries):
        return sp.hstack([c.query(queries[c.field].tolist()) for c in self.configs], format="csr",
                         dtype=np.float32)


# worker globals (fork start method shares these with the pool without copying)
_G = {}


def _search_chunk(bounds):
    lo, hi = bounds
    Q, Wr_T, Wc, Wc_T, k, pool = (_G[x] for x in ("Q", "Wr_T", "Wc", "Wc_T", "k", "pool"))
    q = Q[lo:hi]
    part = (q[:, _G["rare"]] @ Wr_T).tocsr()
    qc = q[:, _G["common"]].tocsr()
    idx = np.full((hi - lo, k), -1, np.int64)
    sc = np.full((hi - lo, k), -np.inf, np.float32)
    for i in range(hi - lo):
        s, e = part.indptr[i], part.indptr[i + 1]
        cols, vals = part.indices[s:e], part.data[s:e]
        if e - s < pool and qc[i].nnz:
            # too few rare-term hits: exact score over every record with any query term
            full = np.asarray((Wc_T[qc[i].indices].T @ np.ones(qc[i].nnz, np.float32))).ravel()
            if len(cols):
                full[cols] += vals
            cols = np.nonzero(full)[0]
            vals = full[cols]
        else:
            if len(cols) > pool:
                top = np.argpartition(-vals, pool)[:pool]
                cols, vals = cols[top], vals[top]
            if qc[i].nnz and len(cols):
                vals = vals + np.asarray(Wc[cols][:, qc[i].indices].sum(1)).ravel()
        if len(cols) > k:
            top = np.argpartition(-vals, k)[:k]
            cols, vals = cols[top], vals[top]
        o = np.argsort(-vals, kind="stable")
        idx[i, :len(o)] = cols[o]
        sc[i, :len(o)] = vals[o]
    return lo, idx, sc


def search(index, Q, k=50, max_df=20000, pool=200, workers=None, chunk=256):
    """Top-k records per query row. Returns (idx, scores), both (n_queries, k), -1 / -inf padded."""
    rare = index.df <= (max_df if max_df else np.inf)
    _G.update(Q=Q, k=k, pool=pool if max_df else np.iinfo(np.int64).max, rare=np.nonzero(rare)[0], common=np.nonzero(~rare)[0])
    _G["Wr_T"] = index.W[:, _G["rare"]].T.tocsr()
    _G["Wc"] = index.W[:, _G["common"]].tocsr()
    _G["Wc_T"] = _G["Wc"].T.tocsr()
    idx = np.full((Q.shape[0], k), -1, np.int64)
    sc = np.full((Q.shape[0], k), -np.inf, np.float32)
    bounds = [(i, min(i + chunk, Q.shape[0])) for i in range(0, Q.shape[0], chunk)]
    workers = workers or os.cpu_count() or 1
    if workers == 1 or len(bounds) == 1:
        results = map(_search_chunk, bounds)
    else:
        import multiprocessing as mp
        ex = ProcessPoolExecutor(workers, mp_context=mp.get_context("fork"))
        results = ex.map(_search_chunk, bounds)
    for lo, i, s in results:
        idx[lo:lo + len(i)] = i
        sc[lo:lo + len(s)] = s
    _G.clear()
    return idx, sc
