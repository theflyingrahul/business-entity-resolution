import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "business_entity_resolution" / "src"))

from er.paper_blocking.data import recall_at_k  # noqa: E402
from er.paper_blocking.sparse import Index, search  # noqa: E402


def _corpus(n=400, seed=0):
    rng = np.random.default_rng(seed)
    words = [f"w{i}" for i in range(60)] + ["st", "rd", "nc"]
    full = [" ".join(rng.choice(words, rng.integers(2, 7))) + " st nc" for _ in range(n)]
    return pd.DataFrame({"entity_id": [f"S2-{i}" for i in range(n)], "full": full})


def _brute(corpus, queries, k1=1.2, b=0.75):
    docs = [d.split() for d in corpus.full]
    n = len(docs)
    avg = np.mean([len(d) for d in docs])
    df = {}
    for d in docs:
        for t in set(d):
            df[t] = df.get(t, 0) + 1
    out = np.zeros((len(queries), n))
    for qi, q in enumerate(queries.full):
        for t in set(q.split()):
            if t not in df:
                continue
            idf = np.log1p((n - df[t] + 0.5) / (df[t] + 0.5))
            for di, d in enumerate(docs):
                tf = d.count(t)
                if tf:
                    out[qi, di] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg))
    return out


def test_bm25_matches_brute_force():
    corpus = _corpus()
    queries = _corpus(30, seed=1)
    index = Index(corpus, [("full", "word")])
    ref = _brute(corpus, queries)
    idx, sc = search(index, index.query(queries), k=5, max_df=None, workers=1)
    for qi in range(len(queries)):
        assert np.allclose(sc[qi], np.sort(ref[qi])[::-1][:5], atol=1e-4)
        assert np.allclose(ref[qi, idx[qi]], sc[qi], atol=1e-4)

    # rare-terms-first search is approximate: scores are exact, the top 5 mostly the same
    idx2, sc2 = search(index, index.query(queries), k=5, max_df=40, pool=40, workers=1)
    same = [len(set(a) & set(b)) for a, b in zip(idx, idx2)]
    assert np.mean(same) >= 4.5
    for qi in range(len(queries)):
        assert np.allclose(ref[qi, idx2[qi]], sc2[qi], atol=1e-4)


def test_recall_at_k():
    q = pd.DataFrame({"entity_id": ["S1-1", "S1-2", "S1-3"], "country": ["US", "US", "India"]})
    truth = {"S1-1": {"S2-1", "S3-1"}, "S1-2": {"S2-2"}, "S1-3": set()}
    cands = pd.DataFrame({"s1_id": ["S1-1", "S1-1", "S1-2", "S1-2", "S1-3"],
                          "cand_id": ["S2-9", "S2-1", "S2-2", "S2-8", "S2-7"],
                          "block_score": [3.0, 2.0, 1.0, 0.5, 1.0]})
    t = recall_at_k(cands, q, truth, ks=(1, 2)).set_index("country")
    assert t.loc["all", "R@1"] == round(100 / 3, 2)   # only S2-2 at rank 1
    assert t.loc["all", "R@2"] == round(200 / 3, 2)
    assert t.loc["US", "true_pairs"] == 3


def test_encode_sharded_keeps_row_order(tmp_path):
    pytest.importorskip("torch")
    from er.paper_blocking.torch_common import encode_sharded
    texts = [str(i) for i in range(23)]
    enc = lambda batch: np.array([[float(t)] for t in batch])
    out = encode_sharded(texts, enc, tmp_path, "c", shard=10, batch=4)  # 10 isn't a multiple of 4
    assert out[:, 0].tolist() == list(range(23))
    # a shard with the wrong number of rows (old bug) is encoded again
    np.save(tmp_path / "c_00001.npy", np.zeros((12, 1), np.float16))
    out = encode_sharded(texts, enc, tmp_path, "c", shard=10, batch=4)
    assert out[:, 0].tolist() == list(range(23))
