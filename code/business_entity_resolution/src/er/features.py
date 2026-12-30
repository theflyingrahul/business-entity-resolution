"""Features for (S1, candidate) pairs.

Pairs come from a candidates parquet (s1_id, cand_id, block_score). Both records' normalized fields
are looked up, and ~30 similarity features are computed in chunks (rapidfuzz uses all cores).

No country feature on purpose: France isn't in train, so the model shouldn't learn anything country specific.
"""

import math
import re
from collections import Counter

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler

from .normalize import HONORIFIC, LEGAL, load_normalized, name_core

REC_COLS = ["entity_id", "name_norm", "name_core", "name_alt", "is_domain", "is_indic", "addr_norm", "hnum", "addr_nums"]


# ---------------------------------------------------------------- ids as ints (saves a lot of memory)

def id_to_key(ids):
    """"S2-681193310" -> 2_681193310 (numbers are at most 9 digits, no leading zeros)."""
    ids = pd.Series(ids)
    return ids.str[1].astype(np.int64).values * 10**9 + ids.str[3:].astype(np.int64).values


def key_to_id(keys):
    keys = np.asarray(keys)
    return [f"S{k // 10**9}-{k % 10**9}" for k in keys.tolist()]


# ---------------------------------------------------------------- records

STYLE_COLS = [
    "st_n_len", "st_a_len", "st_n_words", "st_a_commas", "st_n_digits", "st_a_digits", "st_n_upper", "st_a_upper",
    "st_a_empty", "st_a_null", "st_a_indic", "st_n_accent", "st_n_bracket", "st_n_junk", "st_n_legal", "st_n_dba",
    "st_n_hon", "st_a_hash", "st_a_lead0", "st_a_range", "st_dspace", "st_n_title", "st_n_lower", "st_n_allcaps",
    "st_a_statecode",
]


def style_columns(names, addrs):
    """How the raw record is written (length, case, digits, null tokens, junk, ...). The data generator writes
    decoys differently from true copies: from the record alone, decoy vs true copy has AUC 0.78 on train
    (e.g. only 2% of records with an empty address are decoys, vs 27% overall)."""
    n, a = pd.Series(names).astype(str), pd.Series(addrs).astype(str)
    st = {
        "st_n_len": n.str.len(), "st_a_len": a.str.len(), "st_n_words": n.str.count(" ") + 1,
        "st_a_commas": a.str.count(","), "st_n_digits": n.str.count(r"\d"), "st_a_digits": a.str.count(r"\d"),
        "st_n_upper": n.str.count(r"[A-Z]") / n.str.len().clip(lower=1),
        "st_a_upper": a.str.count(r"[A-Z]") / a.str.len().clip(lower=1),
        "st_a_empty": a.str.strip() == "", "st_a_null": a.str.contains(r"null|NULL|N/A", regex=True),
        "st_a_indic": a.str.contains("[ऀ-ൿ]"), "st_n_accent": n.str.contains("[À-ɏ]"),
        "st_n_bracket": n.str.contains(r"[\[\]()]"), "st_n_junk": n.str.match(r"^\s*(?:>>|--|#|\*|\[)"),
        "st_n_legal": n.str.contains(r"(?:inc|llc|ltd|limited|pvt|private|corp|llp)", case=False),
        "st_n_dba": n.str.contains(r"(?:dba|aka|fka|d\.b\.a)", case=False),
        "st_n_hon": n.str.contains(r"(?:m/s|shri|sri|dr|mr|smt)", case=False),
        "st_a_hash": a.str.contains("#", regex=False), "st_a_lead0": a.str.contains(r"(?:^|[\s#])0\d"),
        "st_a_range": a.str.contains(r"\d+-\d+"), "st_dspace": n.str.contains("  ") | a.str.contains("  "),
        "st_n_title": n.str.istitle(), "st_n_lower": n.str.islower(), "st_n_allcaps": n.str.isupper(),
        "st_a_statecode": a.str.contains(r",\s*[A-Z]{2}\s*$"),
    }
    return pd.DataFrame({c: np.asarray(st[c], dtype=np.float32) for c in STYLE_COLS})


class Records:
    """Normalized records of some sources, looked up by int key. Candidate sources (S2/S3) also get the style
    columns of their raw text."""

    def __init__(self, split, srcs, style=None):
        # pyarrow strings take a lot less memory than python strings (12M records)
        # style=False skips the style columns (stage 2 doesn't use them, and they need ~10 GB for all S2+S3)
        style = any(s != "s1" for s in srcs) if style is None else style
        cols = REC_COLS + (["business_name", "business_address"] if style else [])
        df = pd.concat([load_normalized(split, s, columns=cols, dtype_backend="pyarrow") for s in srcs],
                       ignore_index=True)
        if style:
            st = style_columns(df.business_name, df.business_address)
            df = pd.concat([df.drop(columns=["business_name", "business_address"]), st], axis=1)
        df["alt_core"] = pd.array([name_core(a) if a else "" for a in df.name_alt], dtype="string[pyarrow]")
        df["concat"] = df.name_core.str.replace(" ", "", regex=False)
        df["key"] = id_to_key(df.entity_id.astype(str))
        for c in ["is_domain", "is_indic"]:
            df[c] = df[c].to_numpy(dtype=bool)
        df = df.drop(columns=["entity_id", "name_alt"]).sort_values("key", ignore_index=True)
        self.keys = df.key.values
        self.df = df

    @property
    def idf(self):
        """{word: idf} over the name_core and addr_norm of these records (each field is one document).
        Use the S1 records' idf: same thing on train and test, no labels involved."""
        if not hasattr(self, "_idf"):
            self._idf = token_idf(self.df.name_core, self.df.addr_norm)
        return self._idf

    @property
    def name_vocab(self):
        """Every word that appears in some S1 core name. Made-up names ("nyladelta") aren't in it."""
        if not hasattr(self, "_name_vocab"):
            self._name_vocab = {t for x in self.df.name_core for t in str(x).split()}
        return self._name_vocab

    @property
    def core_counts(self):
        """How many of these records have each core name (words sorted). A candidate that copies a name shared by
        several S1s is a guess, one that copies a unique name almost surely belongs to that S1."""
        if not hasattr(self, "_core_counts"):
            from collections import Counter
            self._core_counts = Counter(" ".join(sorted(str(x).split())) for x in self.df.name_core)
        return self._core_counts

    def take(self, keys):
        idx = np.searchsorted(self.keys, keys)
        assert (self.keys[idx] == keys).all(), "some ids are not in the records"
        return self.df.iloc[idx]


# ---------------------------------------------------------------- small helpers

def token_idf(*columns):
    df, n = Counter(), 0
    for col in columns:
        for text in col:
            n += 1
            df.update(set(str(text).split()))
    return {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}


def _idf_overlap(a, b, idf, skip_numbers=False):
    """Word overlap weighted by how rare the words are (a shared "zanderblue" counts, a shared "st" barely).
    Returns (weighted jaccard, share of a's weight found in b, idf of the rarest word of a missing in b).
    Words never seen get the highest idf."""
    unseen = max(idf.values()) if idf else 1.0
    w = lambda t: idf.get(t, unseen)
    jac = np.full(len(a), np.nan, dtype=np.float32)
    cov = np.full(len(a), np.nan, dtype=np.float32)
    miss = np.full(len(a), np.nan, dtype=np.float32)
    for i, (x, y) in enumerate(zip(a, b)):
        sx, sy = set(x.split()), set(y.split())
        if skip_numbers:
            sx = {t for t in sx if not t[0].isdigit()}
            sy = {t for t in sy if not t[0].isdigit()}
        if not sx or not sy:
            continue
        shared = sum(w(t) for t in sx & sy)
        wa = sum(w(t) for t in sx)
        jac[i] = shared / (wa + sum(w(t) for t in sy - sx))
        cov[i] = shared / wa
        miss[i] = max((w(t) for t in sx - sy), default=0.0)
    return jac, cov, miss


_DROP = LEGAL | HONORIFIC


def _tok_diff(a, b, drop=frozenset()):
    """Tokens only in b ("extra") and only in a ("missing"), ignoring `drop` words.
    A typo gives one of each, a decoy that adds a word ("... hotels holdings", "no 53 ...") gives only extra."""
    extra = np.zeros(len(a), dtype=np.int8)
    missing = np.zeros(len(a), dtype=np.int8)
    for i, (x, y) in enumerate(zip(a, b)):
        sx, sy = set(x.split()) - drop, set(y.split()) - drop
        extra[i] = min(len(sy - sx), 127)
        missing[i] = min(len(sx - sy), 127)
    return extra, missing


_TABLE = None


def _translit_table():
    global _TABLE
    if _TABLE is None:
        from .translit import load
        _TABLE = load()
    return _TABLE


def _unknown_share(names, vocab):
    """Share of the name's words that no S1 name uses (the noise swaps some names for made-up words)."""
    out = np.full(len(names), np.nan, dtype=np.float32)
    for i, x in enumerate(names):
        t = x.split()
        if t:
            out[i] = sum(w not in vocab for w in t) / len(t)
    return out


def _initials_match(a_core, b_concat, b_core):
    """1 if the candidate is built from the S1's initials: "meprivate" for "modern energy", "zb" for "zander blue"."""
    out = np.zeros(len(a_core), dtype=np.int8)
    for i, (x, cj, bc) in enumerate(zip(a_core, b_concat, b_core)):
        t = x.split()
        if len(t) < 2:
            continue
        ini = "".join(w[0] for w in t)
        if cj.startswith(ini) or ini in bc.split():
            out[i] = 1
    return out


_RF_WORKERS = -1  # rapidfuzz threads, set to 1 inside the parallel feature workers


SKELETON_RULES = [("kp", "p"), ("ph", "p"), ("bh", "b"), ("kh", "k"), ("gh", "g"), ("th", "t"), ("dh", "d"), ("sh", "s"),
                  ("ch", "c"), ("x", "ks"), ("q", "k"), ("f", "p"), ("w", "v"), ("z", "j"), ("g", "k"), ("d", "t"),
                  ("b", "p"), ("j", "c"), ("c", "k"), ("m", "n"), ("y", "i"), ("h", "")]
_VOWELS = re.compile(r"[aeiou]")
_REPEAT = re.compile(r"(.)\1+")


def skeleton(name):
    """Sound skeleton of a (core) name, the same for most Latin and transliterated spellings:
    "krishna technologies" and "krsna teknolojij" (anyascii of Devanagari) both give "krsn tknlk".
    Voiced / unvoiced and aspirated consonants are merged (Tamil script doesn't tell them apart), vowels
    after the first letter dropped, doubled letters collapsed."""
    out = []
    for w in name.split():
        for a, b in SKELETON_RULES:
            w = w.replace(a, b)
        if w:
            w = ("a" if w[0] in "aeiou" else w[0]) + _VOWELS.sub("", w[1:])
            out.append(_REPEAT.sub(r"\1", w).replace("nk", "n"))
    return " ".join(out)


def _sim(scorer, x, y):
    return process.cpdist(x, y, scorer=scorer, workers=_RF_WORKERS, dtype=np.float32)


def _hnum_rel(a, b):
    """0 missing on a side, 1 same, 2 one is cut/extended version of other, 3 close (diff <= 20), 4 different."""
    out = np.zeros(len(a), dtype=np.int8)
    diff = np.full(len(a), -1, dtype=np.float32)
    for i, (x, y) in enumerate(zip(a, b)):
        if not x or not y:
            continue
        if x == y:
            out[i] = 1
            diff[i] = 0
            continue
        d = abs(int(x[:9]) - int(y[:9]))
        diff[i] = d
        if x.startswith(y) or y.startswith(x) or x.endswith(y) or y.endswith(x):
            out[i] = 2
        elif d <= 20:
            out[i] = 3
        else:
            out[i] = 4
    return out, np.log1p(np.where(diff < 0, np.nan, diff))


def _num_overlap(a, b):
    """Jaccard of the number sets in the two addresses, and count of shared numbers."""
    jac = np.full(len(a), np.nan, dtype=np.float32)
    common = np.zeros(len(a), dtype=np.int8)
    for i, (x, y) in enumerate(zip(a, b)):
        if not x or not y:
            continue
        sx, sy = set(x.split()), set(y.split())
        c = len(sx & sy)
        common[i] = min(c, 127)
        jac[i] = c / len(sx | sy)
    return jac, common


# ---------------------------------------------------------------- main

FEATURES = [
    "n_tsr", "n_tsort", "n_ratio", "n_partial", "c_tsr", "c_ratio", "c_jw", "j_ratio", "j_partial", "alt_best",
    "n_tok_s1", "n_tok_c", "first_tok_eq", "c_is_domain", "c_is_indic",
    "a_tsr", "a_tsort", "a_ratio", "a_empty_c", "a_len_ratio", "hnum_rel", "hnum_logdiff", "num_jac", "num_common",
    "is_s3", "block_score", "block_rank", "n_cands", "cand_n_s1", "block_vs_cand_best",
    "n_tsr_gap", "a_tsr_gap", "both_gap", "both_rank",
    "c_idf_jac", "c_idf_cov", "c_idf_miss", "a_idf_jac", "a_idf_cov", "a_idf_miss",
    # words / numbers only one side has: decoys add them and the token_set scores and name_core don't see it
    "n_extra_c", "n_missing_c", "num_extra_c", "num_missing_c", "hnum_c_only", "hnum_s1_only",
    # made-up candidate names, initials / short forms, Indian-script names through the learned word table
    "c_unknown", "initials", "c_tsr_tr",
    # how unique the names are: S1s sharing the S1's name / the candidate's name, S2+S3 records sharing the candidate's
    "s1_name_n", "c_name_in_s1_n", "c_name_n",
    # how the candidate record itself is written (decoys are written differently from true copies)
    *STYLE_COLS,
    # transliterated names (edge case 17): compare sound skeletons
    "sk_ratio", "sk_tsr",
    # candidates with no address (edge case 8): how many S1s / S2+S3 records share the candidate's core name
    "cn_s1_freq", "cn_cand_freq", "s1n_cand_freq",
]


def pair_features(pairs, s1_recs, cand_recs):
    """pairs: DataFrame with s1_key, cand_key, block_score, cand_n_s1, cand_best_block, sorted by s1_key.
    All pairs of one S1 must be in the same call (for the per-S1 features). Returns float32 DataFrame."""
    add_name_counts(s1_recs, cand_recs)
    a = s1_recs.take(pairs.s1_key.values)
    b = cand_recs.take(pairs.cand_key.values)
    return rows_features(pairs, a, b, s1_recs.idf, s1_recs.name_vocab)


def add_name_counts(s1_recs, cand_recs):
    """Adds n_in_s1 (S1s with the same core name) to both record sets and n_in_c (S2+S3 records with the same core
    name) to the candidates, plus the n_exact_* versions (word order kept), as columns, so the counts travel with the rows (no big lookup tables in workers)."""
    if "n_in_s1" in cand_recs.df:
        return
    s1c, cc = s1_recs.core_counts, cand_recs.core_counts
    key = lambda x: " ".join(sorted(str(x).split()))
    s1_recs.df["n_in_s1"] = np.array([s1c.get(key(x), 0) for x in s1_recs.df.name_core], dtype=np.int32)
    ck = [key(x) for x in cand_recs.df.name_core]
    cand_recs.df["n_in_s1"] = np.array([s1c.get(k, 0) for k in ck], dtype=np.int32)
    cand_recs.df["n_in_c"] = np.array([cc.get(k, 0) for k in ck], dtype=np.int32)
    # same counts on the exact core name (word order kept), for the edge-case features cn_* / s1n_*
    s1x, cx = s1_recs.df.name_core.value_counts(), cand_recs.df.name_core.value_counts()
    exact = lambda counts, names: names.map(counts).fillna(0).to_numpy(dtype=np.int32)
    s1_recs.df["n_exact_in_c"] = exact(cx, s1_recs.df.name_core)
    cand_recs.df["n_exact_in_s1"] = exact(s1x, cand_recs.df.name_core)
    cand_recs.df["n_exact_in_c"] = exact(cx, cand_recs.df.name_core)


def rows_features(pairs, a, b, idf, name_vocab):
    """pair_features on already looked-up rows (a = S1 side, b = candidate side, same order as pairs)."""
    L = lambda df, c: df[c].tolist()
    f = {}

    an, bn = L(a, "name_norm"), L(b, "name_norm")
    f["n_tsr"] = _sim(fuzz.token_set_ratio, an, bn)
    f["n_tsort"] = _sim(fuzz.token_sort_ratio, an, bn)
    f["n_ratio"] = _sim(fuzz.ratio, an, bn)
    f["n_partial"] = _sim(fuzz.partial_ratio, an, bn)

    ac, bc = L(a, "name_core"), L(b, "name_core")
    f["c_tsr"] = _sim(fuzz.token_set_ratio, ac, bc)
    f["c_ratio"] = _sim(fuzz.ratio, ac, bc)
    f["c_jw"] = _sim(JaroWinkler.normalized_similarity, ac, bc) * 100
    aj, bj = L(a, "concat"), L(b, "concat")
    f["j_ratio"] = _sim(fuzz.ratio, aj, bj)
    f["j_partial"] = _sim(fuzz.partial_ratio, aj, bj)

    # dba / aka names on either side: best of the combinations
    alt = np.maximum(_sim(fuzz.token_set_ratio, ac, L(b, "alt_core")), _sim(fuzz.token_set_ratio, L(a, "alt_core"), bc))
    f["alt_best"] = np.maximum(alt, f["c_tsr"])

    f["n_tok_s1"] = [x.count(" ") + 1 for x in ac]
    f["n_tok_c"] = [x.count(" ") + 1 for x in bc]
    f["first_tok_eq"] = [x.split(" ", 1)[0] == y.split(" ", 1)[0] for x, y in zip(ac, bc)]
    f["c_is_domain"] = b.is_domain.values
    f["c_is_indic"] = b.is_indic.values

    aa, ba = L(a, "addr_norm"), L(b, "addr_norm")
    f["a_tsr"] = _sim(fuzz.token_set_ratio, aa, ba)
    f["a_tsort"] = _sim(fuzz.token_sort_ratio, aa, ba)
    f["a_ratio"] = _sim(fuzz.ratio, aa, ba)
    alen = np.array([len(x) for x in aa], dtype=np.float32)
    blen = np.array([len(x) for x in ba], dtype=np.float32)
    f["a_empty_c"] = blen == 0
    f["a_len_ratio"] = np.minimum(alen, blen) / np.maximum(np.maximum(alen, blen), 1)
    f["hnum_rel"], f["hnum_logdiff"] = _hnum_rel(L(a, "hnum"), L(b, "hnum"))
    f["c_idf_jac"], f["c_idf_cov"], f["c_idf_miss"] = _idf_overlap(ac, bc, idf)
    f["a_idf_jac"], f["a_idf_cov"], f["a_idf_miss"] = _idf_overlap(aa, ba, idf, skip_numbers=True)
    f["num_jac"], f["num_common"] = _num_overlap(L(a, "addr_nums"), L(b, "addr_nums"))
    f["n_extra_c"], f["n_missing_c"] = _tok_diff(an, bn, _DROP)
    f["num_extra_c"], f["num_missing_c"] = _tok_diff(L(a, "addr_nums"), L(b, "addr_nums"))
    ah, bh = np.array([bool(x) for x in L(a, "hnum")]), np.array([bool(x) for x in L(b, "hnum")])
    f["hnum_c_only"], f["hnum_s1_only"] = bh & ~ah, ah & ~bh

    table = _translit_table()
    btr = [" ".join(table.get(t, t) for t in x.split()) if ind else x for x, ind in zip(bc, b.is_indic.values)]
    f["c_unknown"] = _unknown_share(btr, name_vocab)
    f["initials"] = _initials_match(ac, L(b, "concat"), bc)
    f["c_tsr_tr"] = _sim(fuzz.token_set_ratio, ac, btr)
    f["s1_name_n"] = np.log1p(a.n_in_s1.to_numpy(dtype=np.float32))
    f["c_name_in_s1_n"] = np.log1p(b.n_in_s1.to_numpy(dtype=np.float32))
    f["c_name_n"] = np.log1p(b.n_in_c.to_numpy(dtype=np.float32))
    sa, sb = [skeleton(x) for x in ac], [skeleton(x) for x in bc]
    f["sk_ratio"] = _sim(fuzz.ratio, sa, sb)
    f["sk_tsr"] = _sim(fuzz.token_set_ratio, sa, sb)
    f["cn_s1_freq"] = np.log1p(b.n_exact_in_s1.to_numpy(dtype=np.float32))
    f["cn_cand_freq"] = np.log1p(b.n_exact_in_c.to_numpy(dtype=np.float32))
    f["s1n_cand_freq"] = np.log1p(a.n_exact_in_c.to_numpy(dtype=np.float32))

    for c in STYLE_COLS:
        f[c] = b[c].to_numpy(dtype=np.float32) if c in b else np.full(len(b), np.nan, dtype=np.float32)

    f["is_s3"] = pairs.cand_key.values // 10**9 == 3
    f["block_score"] = pairs.block_score.values
    f["cand_n_s1"] = pairs.cand_n_s1.values
    f["block_vs_cand_best"] = pairs.block_score.values - pairs.cand_best_block.values

    out = pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in f.items()})

    # how this pair compares to the other candidates of the same S1
    g = out.groupby(pairs.s1_key.values)
    out["block_rank"] = g.block_score.rank(ascending=False, method="min")
    out["n_cands"] = g.block_score.transform("size")
    out["n_tsr_gap"] = out.n_tsr - g.n_tsr.transform("max")
    out["a_tsr_gap"] = out.a_tsr - g.a_tsr.transform("max")
    both = out.alt_best + out.a_tsr
    out["both_gap"] = both - both.groupby(pairs.s1_key.values).transform("max")
    out["both_rank"] = both.groupby(pairs.s1_key.values).rank(ascending=False, method="min")
    return out[FEATURES].astype(np.float32)


# ---------------------------------------------------------------- parallel version

def _init_feature_worker(idf, name_vocab, table):
    global _RF_WORKERS, _TABLE, _W
    _RF_WORKERS, _TABLE, _W = 1, table, (idf, name_vocab)


def _feature_worker(args):
    pairs, a, b = args
    return rows_features(pairs, a, b, *_W)


def pair_features_parallel(pairs, s1_recs, cand_recs, workers=None, chunk=300_000):
    """Same result as pair_features, on several processes. Each worker only gets the rows of its own chunk, so
    memory stays low. Results come back in order."""
    import os
    from concurrent.futures import ProcessPoolExecutor

    # each worker holds the word tables plus its chunk (~0.5-1 GB): 8 is safe on 16 GB, raise ER_WORKERS on big machines
    workers = workers or int(os.environ.get("ER_WORKERS", min(8, max(1, (os.cpu_count() or 2) - 1))))
    add_name_counts(s1_recs, cand_recs)
    chunks = chunks_by_s1(pairs, size=chunk)
    out, pending = [], []
    with ProcessPoolExecutor(workers, initializer=_init_feature_worker,
                             initargs=(s1_recs.idf, s1_recs.name_vocab, _translit_table())) as ex:
        for ch in chunks:
            a = s1_recs.take(ch.s1_key.values).reset_index(drop=True)
            b = cand_recs.take(ch.cand_key.values).reset_index(drop=True)
            pending.append(ex.submit(_feature_worker, (ch.reset_index(drop=True), a, b)))
            if len(pending) >= 2 * workers:  # don't build every chunk's rows up front
                out.append(pending.pop(0).result())
        out += [f.result() for f in pending]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=FEATURES, dtype=np.float32)


def load_candidates(path):
    """Candidates parquet -> DataFrame with int keys + candidate-level block features, sorted by S1.
    The ids are turned into ints with arrow, never as python strings (100M+ rows)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["s1_id", "cand_id", "block_score"])

    def keys(col):
        src = pc.cast(pc.utf8_slice_codeunits(col, 1, 2), pa.int64()).to_numpy()
        num = pc.cast(pc.utf8_slice_codeunits(col, 3), pa.int64()).to_numpy()
        return src * 10**9 + num

    c = pd.DataFrame({
        "s1_key": keys(t.column("s1_id")),
        "cand_key": keys(t.column("cand_id")),
        "block_score": t.column("block_score").to_numpy().astype(np.float32),
    })
    del t
    g = c.groupby("cand_key").block_score
    c["cand_n_s1"] = g.transform("size").astype(np.float32)
    c["cand_best_block"] = g.transform("max")
    return c.sort_values(["s1_key", "cand_key"], ignore_index=True)


def chunks_by_s1(pairs, size=2_000_000):
    """Yields slices of pairs (sorted by s1_key) of about `size` rows, never splitting an S1."""
    s1 = pairs.s1_key.values
    start = 0
    while start < len(pairs):
        end = min(start + size, len(pairs))
        while end < len(pairs) and s1[end] == s1[end - 1]:
            end += 1
        yield pairs.iloc[start:end]
        start = end
