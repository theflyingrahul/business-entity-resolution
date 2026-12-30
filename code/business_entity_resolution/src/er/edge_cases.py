"""Edge-case breakdown of blocking and matching (Rahul's 36-case checklist).

Every train S1 of a split gets tagged with the cases the data can show, from the raw records of the S1 and
of its true matches. Tags don't depend on normalize.py (except the name / address block sizes, which use
the normalized columns blocking sees), so a cleaning change can't move S1s between cases.

    tags = tag_split("val")                 # cached in data/cache/edge_tags_<split>.parquet
    report(tags, cands)                     # blocking only: recall per case (paper_blocking uses this)
    report(tags, cands, pred=pred)          # + matcher F0.5 / recall per case (pipeline evaluate)

Two kinds of cases:
- S1 cases (zero matches, S2-only, Indic S1, very common name, ...): the S1 either has it or not.
- pair cases (name typo, legal suffix swap, address reordered, ...): a property of one (S1, true match)
  pair. An S1 counts as having it if any of its true pairs does; block_recall and match_recall are then
  measured on the tagged true pairs only, so they show exactly how many of those pairs get lost.

Cases that need more than one candidate set or the model itself are handled in report():
28 (rank of the true match), 29 (duplicate pairs), 30 (rescue by a second candidate set), 31 (block
size), 32 (S2 vs S3), 33 (per country), 34 (leakage check), 35 (blocking miss), 36 (matcher miss).
"""

import re
import unicodedata

import numpy as np
import pandas as pd
from anyascii import anyascii
from rapidfuzz.distance import Levenshtein

from .config import CACHE_DIR, ground_truth_path, source_paths
from .io import read_ground_truth, read_source
from .normalize import ADDR_CANON, IN_STATES, NULLS, US_STATES
from .split import split_of

# number: (column, what the checklist says). Column names are what shows up in the tables.
CASES = {
    1: ("zero_matches", "S1 has no S2/S3 match"),
    2: ("one_match", "exactly one true match"),
    3: ("multi_match", "two or more true matches"),
    4: ("s2_only", "true matches only in S2"),
    5: ("s3_only", "true matches only in S3"),
    6: ("s2_and_s3", "true matches in both S2 and S3"),
    7: ("missing_name", "name empty on the S1 or on a true match"),
    8: ("missing_address", "address empty on the S1 or on a true match"),
    9: ("missing_country", "country empty on the S1 or on a true match"),
    10: ("missing_multi", "two or more of name/address/country empty on one record"),
    11: ("name_typo", "a name word within 2 edits (or a third of its length) of a word on the other side"),
    12: ("name_abbrev", "Private Limited vs Pvt Ltd, Corporation vs Corp, ..."),
    13: ("legal_suffix", "legal words differ (Ltd vs none, Inc vs LLC)"),
    14: ("word_order", "same name words, different order"),
    15: ("punctuation", "names differ in punctuation (A.B.C. vs ABC, hyphens, brackets)"),
    16: ("whitespace", "names differ in spacing (extra / missing / double spaces)"),
    17: ("translit", "one name in Latin script, the other in another script"),
    18: ("unicode", "accented / non-ASCII Latin letters (Stúdio vs Studio)"),
    19: ("indic", "Devanagari or another Indic script in a name or address"),
    20: ("addr_part_missing", "true match lacks address parts or the house number the S1 has"),
    21: ("addr_abbrev", "Road vs Rd, Street vs St, state name vs code"),
    22: ("addr_reorder", "same address parts in a different order"),
    23: ("landmark", "near / opp / behind ... in the address"),
    24: ("unit", "unit / shop / flat / suite / 12A / 12-A in the address"),
    25: ("common_name", "20+ other S2/S3 records of the country share the S1's core name"),
    26: ("common_address", "20+ other S2/S3 records of the country share the S1's address"),
    27: ("rare_name", "no other S2/S3 record shares the S1's core name"),
    28: ("rank_gt_10", "a true match is a candidate but ranked > 10 by block score"),
    31: ("large_block", "S1 has 40+ candidates"),
    35: ("blocking_miss", "a true match is not in the candidates"),
    36: ("matcher_miss", "a true match is a candidate but not predicted"),
}
PAIR_CASES = {"missing_name", "missing_address", "missing_country", "missing_multi", "name_typo", "name_abbrev",
              "legal_suffix", "word_order", "punctuation", "whitespace", "translit", "unicode", "indic",
              "addr_part_missing", "addr_abbrev", "addr_reorder", "landmark", "unit"}
S1_TEXT_CASES = {"missing_name", "missing_address", "missing_country", "missing_multi", "indic", "landmark", "unit"}

KS = (1, 5, 10, 20, 50, 100, 200)
COMMON_N = 20
LARGE_BLOCK = 40

# ---------------------------------------------------------------- text helpers (raw strings)

INDIC = re.compile("[ऀ-෿]")
NON_LATIN = re.compile("[Ͱ-῿　-￿]")  # anything that's clearly not a Latin letter
PUNCT = re.compile(r"[^\w\s]")
LEGAL_LONG = {"private": "pvt", "limited": "ltd", "corporation": "corp", "incorporated": "inc",
              "company": "co", "liability": "l"}
LEGAL = {"pvt", "ltd", "corp", "inc", "co", "llc", "llp", "lp", "plc", "pc", "pllc", "gmbh", "sa", "sarl", "sas",
         "private", "limited", "corporation", "incorporated", "company"}
LANDMARK = re.compile(r"\b(?:near|nr|opp|opposite|behind|beside|besides|next to|in front of|adjacent|adj)\b")
UNIT = re.compile(r"\b(?:unit|shop|flat|apt|apartment|suite|ste|block|blk|wing|floor|flr|plot|pmb|room|rm|bldg|"
                  r"building|tower|gala|office)\b|#\s*\w|\b\d+\s*-?\s*[a-z]\b|\b[a-z]\s*-\s*\d+\b|\b\d+\s*[-/]\s*\d+\b")
# street types and directions only (ADDR_CANON also has typo fixes and city aliases)
ADDR_ABBR = {k: v for k, v in ADDR_CANON.items()
             if k in {"street", "road", "avenue", "drive", "lane", "boulevard", "court", "circle", "place",
                      "terrace", "trail", "highway", "parkway", "square", "suite", "apartment", "floor",
                      "building", "sector", "nagar", "north", "south", "east", "west"}}
STATE_ABBR = {**US_STATES, **{v: k for k, v in IN_STATES.items() if k.isascii() and len(k) == 2}}


def _empty(s):
    return not NULLS.sub(" ", s).strip(" ,.-*")


def _lat(s):
    return anyascii(s).lower() if not s.isascii() else s.lower()


def _words(s):
    return re.sub(r"[^a-z0-9]+", " ", _lat(s)).split()


def _core(words):
    return [LEGAL_LONG.get(w, w) for w in words if LEGAL_LONG.get(w, w) not in LEGAL]


def _legal(words):
    return {LEGAL_LONG.get(w, w) for w in words if LEGAL_LONG.get(w, w) in LEGAL}


def _has_latin_accent(s):
    return any(ord(ch) > 127 and "LATIN" in unicodedata.name(ch, "") for ch in s)


def _parts(addr):
    """Comma parts, with Road/Rd and state name/code forms made the same so only the order is compared."""
    return [p for p in (" ".join(ABBR.get(w, w) for w in _words(x)) for x in addr.split(",")) if p]


def _hnum(addr):
    m = re.search(r"\b\d+", addr)
    return m.group(0).lstrip("0") if m else ""


ABBR = {**ADDR_ABBR, **STATE_ABBR}


def _abbrev(la, lb):
    """la has a long form (road, west bengal) where lb has its short form (rd, wb)."""
    wa, wb = f" {' '.join(_words(la))} ", f" {' '.join(_words(lb))} "
    return any(f" {lng} " in wa and f" {srt} " in wb and f" {lng} " not in wb for lng, srt in ABBR.items())


def pair_tags(a, b):
    """a, b: (name, address, country) raw strings of the S1 and one true match. Returns {case: bool}."""
    an, aa, ac = a
    bn, ba, bc = b
    t = {}
    miss_a = [_empty(an), _empty(aa), _empty(ac)]
    miss_b = [_empty(bn), _empty(ba), _empty(bc)]
    t["missing_name"], t["missing_address"], t["missing_country"] = (x or y for x, y in zip(miss_a, miss_b))
    t["missing_multi"] = sum(miss_a) >= 2 or sum(miss_b) >= 2

    wa, wb = _words(an), _words(bn)
    ca, cb = _core(wa), _core(wb)
    t["legal_suffix"] = bool(wa and wb) and _legal(wa) != _legal(wb)
    t["name_abbrev"] = any(lng in wa and srt in wb or lng in wb and srt in wa for lng, srt in LEGAL_LONG.items())
    t["word_order"] = bool(ca) and ca != cb and sorted(ca) == sorted(cb)
    sa, sb = set(ca) - set(cb), set(cb) - set(ca)
    t["name_typo"] = any(len(x) >= 4 and any(Levenshtein.distance(x, y) <= max(2, len(x) // 3) for y in sb) for x in sa)
    la, lb = _lat(an), _lat(bn)
    t["punctuation"] = sorted(PUNCT.findall(la)) != sorted(PUNCT.findall(lb))
    joined_a, joined_b = "".join(wa), "".join(wb)
    t["whitespace"] = (joined_a == joined_b and wa != wb) or "  " in an.strip() or "  " in bn.strip()
    na, nb = bool(NON_LATIN.search(an)), bool(NON_LATIN.search(bn))
    t["translit"] = na != nb
    t["unicode"] = _has_latin_accent(an) or _has_latin_accent(bn) or \
        unicodedata.normalize("NFKC", an) != an or unicodedata.normalize("NFKC", bn) != bn
    if t["translit"]:  # spelling-level name cases mean nothing across scripts
        for c in ("legal_suffix", "name_abbrev", "word_order", "name_typo", "punctuation", "whitespace"):
            t[c] = False
    t["indic"] = bool(INDIC.search(an + aa) or INDIC.search(bn + ba))

    pa, pb = _parts(aa), _parts(ba)
    t["addr_part_missing"] = bool(pa) and bool(pb) and (len(pb) < len(pa) or bool(_hnum(aa)) != bool(_hnum(ba)))
    t["addr_abbrev"] = _abbrev(_lat(aa), _lat(ba)) or _abbrev(_lat(ba), _lat(aa))
    sa_, sb_ = set(pa), set(pb)
    order_a = [p for p in dict.fromkeys(pa) if p in sb_]
    order_b = [p for p in dict.fromkeys(pb) if p in sa_]
    t["addr_reorder"] = len(order_a) >= 2 and order_a != order_b
    t["landmark"] = bool(LANDMARK.search(_lat(aa)) or LANDMARK.search(_lat(ba)))
    t["unit"] = bool(UNIT.search(_lat(aa)) or UNIT.search(_lat(ba)))
    return t


def s1_text_tags(n, a, c):
    """Cases that can be read off the S1 alone (so they apply to S1s without matches too)."""
    miss = [_empty(n), _empty(a), _empty(c)]
    return {"missing_name": miss[0], "missing_address": miss[1], "missing_country": miss[2],
            "missing_multi": sum(miss) >= 2, "indic": bool(INDIC.search(n + a)),
            "landmark": bool(LANDMARK.search(_lat(a))), "unit": bool(UNIT.search(_lat(a)))}


# ---------------------------------------------------------------- tagging a split

def _key(ids):
    from .features import id_to_key
    return id_to_key(ids)


def tag_split(split="val", refresh=False):
    """Returns (s1_tags, pair_tags).

    s1_tags: one row per S1 of the split, index s1_key, columns country, n_true and a bool per S1-level case.
    pair_tags: one row per true (S1, match) pair, columns s1_key, cand_key, is_s3 and a bool per pair case.
    Cached in data/cache/edge_tags_<split>{,_pairs}.parquet.
    """
    p1, p2 = CACHE_DIR / f"edge_tags_{split}.parquet", CACHE_DIR / f"edge_tags_{split}_pairs.parquet"
    if not refresh and p1.exists() and p2.exists():
        return pd.read_parquet(p1), pd.read_parquet(p2)

    s1 = read_source(source_paths("train")["s1"])
    s1 = s1[[split_of(i) == split for i in s1.entity_id]].reset_index(drop=True)
    gt = read_ground_truth(ground_truth_path())
    matches = {i: gt[i] for i in s1.entity_id}
    need = {m for ms in matches.values() for m in ms}
    rec = {}
    for src in ("s2", "s3"):
        for ch in pd.read_csv(source_paths("train")[src], sep="\t", dtype=str, keep_default_na=False, quoting=3,
                              chunksize=1_000_000):
            ch = ch[ch.entity_id.isin(need)]
            rec.update(zip(ch.entity_id, zip(ch.business_name, ch.business_address, ch.country)))

    s1_rows, pair_rows = [], []
    for sid, n, a, c in zip(s1.entity_id, s1.business_name, s1.business_address, s1.country):
        ms = sorted(matches[sid])
        row = {"s1_id": sid, "country": c, "n_true": len(ms)}
        n2, n3 = sum(m.startswith("S2-") for m in ms), sum(m.startswith("S3-") for m in ms)
        row.update(zero_matches=not ms, one_match=len(ms) == 1, multi_match=len(ms) >= 2,
                   s2_only=n2 > 0 and n3 == 0, s3_only=n3 > 0 and n2 == 0, s2_and_s3=n2 > 0 and n3 > 0)
        row.update(s1_text_tags(n, a, c))
        s1_rows.append(row)
        for m in ms:
            pair_rows.append({"s1_id": sid, "cand_id": m, **pair_tags((n, a, c), rec[m])})
    s1_tags = pd.DataFrame(s1_rows)
    pairs = pd.DataFrame(pair_rows)
    s1_tags["s1_key"] = _key(s1_tags.s1_id)
    pairs["s1_key"], pairs["cand_key"] = _key(pairs.s1_id), _key(pairs.cand_id)
    pairs["is_s3"] = pairs.cand_key // 10**9 == 3
    s1_tags = s1_tags.drop(columns="s1_id").set_index("s1_key")
    pairs = pairs.drop(columns=["s1_id", "cand_id"])
    s1_tags = _add_block_sizes(s1_tags, pairs)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    s1_tags.to_parquet(p1)
    pairs.to_parquet(p2, index=False)
    return s1_tags, pairs


def _add_block_sizes(s1_tags, pairs):
    """Cases 25-27: how many *other* S2/S3 records of the same country share the S1's core name / address
    (normalized, what a name or address blocker keys on). The S1's own true matches don't count."""
    from .normalize import load_normalized
    cols = ["entity_id", "country", "name_core", "addr_norm"]
    corpus = pd.concat([load_normalized("train", s, columns=cols, dtype_backend="pyarrow") for s in ("s2", "s3")],
                       ignore_index=True)
    corpus["key"] = _key(corpus.entity_id)
    s1 = load_normalized("train", "s1", columns=cols)
    s1["key"] = _key(s1.entity_id)
    s1 = s1.set_index("key").loc[s1_tags.index]

    def others(col):
        counts = corpus.groupby(["country", col]).size()
        total = counts.reindex(pd.MultiIndex.from_arrays([s1.country, s1[col]])).fillna(0).to_numpy()
        m = corpus.set_index("key").loc[pairs.cand_key, ["country", col]].reset_index(drop=True)
        own = (m[col].to_numpy() == s1.loc[pairs.s1_key.values, col].to_numpy()) & \
              (m.country.to_numpy() == s1.loc[pairs.s1_key.values, "country"].to_numpy())
        own = pd.Series(own).groupby(pairs.s1_key.values).sum().reindex(s1.index, fill_value=0).to_numpy()
        return total - own

    name_n, addr_n = others("name_core"), others("addr_norm")
    s1_tags["name_block_n"] = name_n
    s1_tags["common_name"] = name_n >= COMMON_N
    s1_tags["rare_name"] = name_n == 0
    s1_tags["common_address"] = (addr_n >= COMMON_N) & (s1.addr_norm.str.len() > 0).to_numpy()
    return s1_tags


# ---------------------------------------------------------------- report

def _f05(s1_key, pred, label, n_true):
    from .model import macro_f_beta_arrays
    return macro_f_beta_arrays(s1_key, pred, label, n_true)


def report(s1_tags, pair_tags, cands, pred=None, prob=None, rescue=None, model_meta=None, out=print):
    """Prints the per-case tables and returns them as a dict of DataFrames.

    s1_tags, pair_tags: from tag_split. cands: DataFrame with s1_key, cand_key, block_score (every candidate
    of the tagged S1s; S1s without candidates count as blocking misses). pred: bool array aligned with cands
    (after the one-S1-per-candidate step), None for a blocking-only report. rescue: a second candidates
    DataFrame, to count true pairs it finds that `cands` misses (case 30). model_meta: meta.json of the
    model, for the leakage check (case 34) and unseen countries (case 33).
    """
    cands = cands[cands.s1_key.isin(s1_tags.index)]
    if pred is not None:
        pred = np.asarray(pred)
    keys = s1_tags.index.to_numpy()
    n_true = s1_tags.n_true
    true_set = pd.MultiIndex.from_arrays([pair_tags.s1_key, pair_tags.cand_key])
    cand_idx = pd.MultiIndex.from_arrays([cands.s1_key, cands.cand_key])
    label = cand_idx.isin(true_set)
    pt = pair_tags.copy()
    pt["in_cands"] = true_set.isin(cand_idx)
    rank = cands.groupby("s1_key").block_score.rank(ascending=False, method="first").to_numpy()
    pt["rank"] = pd.Series(rank[label], index=cand_idx[label]).reindex(true_set).to_numpy()
    if pred is not None:
        pt["predicted"] = true_set.isin(cand_idx[pred & label])

    # candidate- and model-dependent S1 cases
    tags = s1_tags.copy()
    by_s1 = pt.groupby("s1_key")
    tags["blocking_miss"] = (~by_s1.in_cands.all()).reindex(keys, fill_value=False).to_numpy()
    tags["rank_gt_10"] = (by_s1["rank"].max() > 10).reindex(keys, fill_value=False).to_numpy()
    n_c = cands.groupby("s1_key").size().reindex(keys, fill_value=0)
    tags["large_block"] = (n_c >= LARGE_BLOCK).to_numpy()
    if pred is not None:
        mm = (pt.in_cands & ~pt.predicted).groupby(pt.s1_key).any()
        tags["matcher_miss"] = mm.reindex(keys, fill_value=False).to_numpy()
    for c in PAIR_CASES - S1_TEXT_CASES:
        tags[c] = pt.groupby("s1_key")[c].any().reindex(keys, fill_value=False).to_numpy()
    for c in PAIR_CASES & S1_TEXT_CASES:  # S1 itself, or any true pair
        tags[c] = (tags[c].to_numpy() if c in tags else False) | pt.groupby("s1_key")[c].any().reindex(keys, fill_value=False).to_numpy()

    sk = cands.s1_key.to_numpy()

    def row(num, name, mask, pair_mask=None):
        ks = keys[mask]
        r = {"#": num, "case": name, "s1": int(mask.sum()), "share": mask.mean()}
        tp = pt[pair_mask] if pair_mask is not None else pt[pt.s1_key.isin(ks)]
        r["true_pairs"] = len(tp)
        r["block_recall"] = tp.in_cands.mean() if len(tp) else np.nan
        if pred is not None:
            r["match_recall"] = tp.predicted.mean() if len(tp) else np.nan
            sel = np.isin(sk, ks)
            r["f05"] = _f05(sk[sel], pred[sel], label[sel], n_true.loc[ks]) if len(ks) else np.nan
            r["best_possible"] = _f05(sk[sel], label[sel], label[sel], n_true.loc[ks]) if len(ks) else np.nan
            r["precision"] = (pred[sel] & label[sel]).sum() / max(pred[sel].sum(), 1)
            r["lost_f05"] = (r["best_possible"] - r["f05"]) * r["share"]  # what fixing it fully would add overall
        return r

    rows = [row(0, "all", np.ones(len(keys), bool))]
    for num, (name, _) in CASES.items():
        if name not in tags or (name == "matcher_miss" and pred is None):
            continue
        pm = pt[name].to_numpy() if name in PAIR_CASES else None
        rows.append(row(num, name, tags[name].to_numpy(), pm))
    table = pd.DataFrame(rows)
    out("\nedge cases (pair cases: block_recall / match_recall over the tagged true pairs only; "
        "lost_f05 = overall F0.5 a perfect fix of the case would add)")
    out(table.round(4).to_string(index=False))

    res = {"cases": table}
    # 28: recall@k by block score rank
    at_k = {f"R@{k}": (pt["rank"] <= k).mean() for k in KS}
    at_k["all cands"] = pt.in_cands.mean()
    res["recall_at_k"] = pd.Series(at_k)
    out("\n28) blocking recall@k (true pairs within the S1's top k candidates by block score): "
        + "  ".join(f"{k} {v:.4f}" for k, v in at_k.items()))

    # 29: duplicates
    dup = int(cand_idx.duplicated().sum())
    out(f"29) duplicate (S1, candidate) rows in the candidates: {dup:,}" + ("" if dup == 0 else "  <-- dedupe them"))

    # 30: rescue by another candidate set
    if rescue is not None:
        r_idx = pd.MultiIndex.from_arrays([rescue.s1_key, rescue.cand_key])
        found_b = true_set.isin(r_idx)
        out(f"30) second candidate set: finds {found_b.mean():.4f} of true pairs, rescues "
            f"{(found_b & ~pt.in_cands.to_numpy()).sum():,} the first one misses, union recall "
            f"{(found_b | pt.in_cands.to_numpy()).mean():.4f} with "
            f"{len(cand_idx.union(r_idx[r_idx.get_level_values(0).isin(keys)])):,} pairs vs {len(cand_idx):,}")
    else:
        out("30) multi-pass rescue: pass --rescue-cands <other> to compare two candidate sets")

    # 31: block size buckets
    bins = [0, 1, 5, 10, 20, 30, 40, 51, 10**9]
    b = pd.cut(n_c.reindex(pt.s1_key).to_numpy(), bins, right=False)
    size_tab = pt.assign(bucket=b).groupby("bucket", observed=True).agg(
        true_pairs=("in_cands", "size"), block_recall=("in_cands", "mean"))
    size_tab["s1"] = pd.cut(n_c.to_numpy(), bins, right=False).value_counts().reindex(size_tab.index).to_numpy()
    res["block_size"] = size_tab
    out("31) by number of candidates per S1 (recall vs candidate count):\n" + size_tab.round(4).to_string())

    # 32: S2 vs S3
    src_rows = []
    for name, m in [("S2", ~pt.is_s3.to_numpy()), ("S3", pt.is_s3.to_numpy())]:
        r = {"source": name, "true_pairs": int(m.sum()), "block_recall": pt.in_cands[m].mean()}
        if pred is not None:
            is3 = cands.cand_key.to_numpy() // 10**9 == 3
            ps = pred & (is3 if name == "S3" else ~is3)
            r["match_recall"] = pt.predicted[m].mean()
            r["precision"] = (ps & label).sum() / max(ps.sum(), 1)
        src_rows.append(r)
    res["source"] = pd.DataFrame(src_rows)
    out("32) by source of the true match:\n" + res["source"].round(4).to_string(index=False))

    # 33: countries
    unseen = set()
    if model_meta and model_meta.get("train_countries"):
        unseen = set(tags.country.unique()) - set(model_meta["train_countries"])
    c_rows = []
    for c in sorted(tags.country.unique()):
        r = row(33, c + (" (unseen by the model)" if c in unseen else ""), (tags.country == c).to_numpy())
        c_rows.append(r)
    res["country"] = pd.DataFrame(c_rows)
    out("33) by country (France is only in test; train --train-countries US shows what an unseen country costs):\n"
        + res["country"].drop(columns="#").round(4).to_string(index=False))

    # 34: leakage
    if model_meta is not None:
        out("34) " + leakage_check(keys, model_meta))

    # 35 / 36: where the true pairs get lost
    lost_block = (~pt.in_cands).sum()
    msg = f"35/36) true pairs {len(pt):,}: not in candidates {lost_block:,} ({lost_block / max(len(pt), 1):.1%})"
    if pred is not None:
        lost_m = (pt.in_cands & ~pt.predicted).sum()
        fp = (pred & ~label).sum()
        msg += (f", candidate but rejected by the matcher {lost_m:,} ({lost_m / max(len(pt), 1):.1%}), "
                f"false matches predicted {fp:,}")
    out(msg)
    res["tags"] = tags
    res["pairs"] = pt
    return res


def leakage_check(eval_keys, meta):
    """Case 34: the S1s being evaluated must not be ones the model (or its stage 1) was fit on. The split
    is a hash of the id so it can't drift, but a model trained with another split or a bug in the sampling
    would show up here."""
    from .features import key_to_id
    ids = key_to_id(eval_keys[: 50_000])
    bad = sum(split_of(i) == "train" for i in ids)
    notes = [f"leakage: {bad} of {len(ids):,} evaluated S1s are train-split S1s" + (" <-- LEAK" if bad else " (ok)")]
    notes.append("thresholds / early stopping of models/<name> are tuned on val, so val F0.5 is a bit optimistic; "
                 "use --split holdout for an untouched number")
    return "; ".join(notes)
