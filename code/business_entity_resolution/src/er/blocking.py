"""Key blocker: candidates are records that share rare keys with the S1, scored by how rare the keys are.

Keys (always inside the same country):
  c / p / j   core name with words sorted / first 2 core words / core name without spaces (websites as names)
  w           any single core name word
  a           house number + first real word after it
  nw          any address number (2+ digits) + one of the 2 rarest address words (order doesn't matter)
  ww          the 2 rarest address words together (addresses without numbers)
  wn          any core name word + one of the 2 rarest address words
  jp          first 7 letters of the core name without spaces
  nn          an address number (2+ digits) + one of the first 3 core name words
The same name keys are made for the dba / aka name. Rarity = how many S1 records have the key; keys shared by
more than CAPS[type] S1s are dropped. A pair's score is the sum of log(N / df) over the keys it shares, and the
top K per S1 are kept.

    python -m er.blocking train [--name keys] [--val]   (--val: only val S1s, quick, prints recall)
    python -m er.blocking test  [--name keys]

Writes data/cache/candidates_<name>_<split>.parquet (s1_id, cand_id, block_score), sorted by s1_id.
Val recall 0.964 (US 0.980, India 0.940) with 45.3 candidates per S1 (with the translit table).
"""

import argparse
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .config import CACHE_DIR, ground_truth_path
from .io import read_ground_truth
from .normalize import load_normalized, name_core
from .split import split_of

K = 50
CAPS = {"c": 30, "p": 30, "j": 30, "a": 30, "w": 100, "nw": 50, "ww": 50, "wn": 30, "jp": 30, "nn": 30}
COLS = ["entity_id", "country", "name_core", "name_alt", "addr_norm", "hnum", "addr_nums", "is_indic"]
# optional word table for names written in an Indian script ({"phud": "food", ...}), learned from train pairs.
# When set, those names also get keys from their translated form.
TRANSLIT = {}
STREET = set("st rd ave dr ln blvd ct cir pl ter trl hwy pkwy sq ste apt fl bldg sec ngr rue n s e w ne nw se sw "
             "po box".split())
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:5.0f}s] {msg}", flush=True)


def addr_words(addr):
    return {w for w in addr.split() if w.isalpha() and len(w) >= 3 and w not in STREET}


def first_word_after(addr, h):
    toks = addr.split()
    for i, t in enumerate(toks):
        if t.lstrip("0").rstrip("abcdefghijklmnopqrstuvwxyz") == h:
            for w in toks[i + 1:]:
                if w.isalpha() and len(w) > 2 and w not in STREET:
                    return f"{h} {w}"
            return h
    return h


def record_keys(df, word_df):
    """(row index, key) lists for every record of df. word_df: {(country, word): number of S1s with it}."""
    idx, keys = [], []
    indic = df.is_indic.values if "is_indic" in df else [False] * len(df)
    for i, (c, core, alt, addr, h, nums, ind) in enumerate(
            zip(df.country, df.name_core, df.name_alt, df.addr_norm, df.hnum, df.addr_nums, indic)):
        k = set()
        names = [core, name_core(alt) if alt else ""]
        if ind and TRANSLIT:
            names.append(" ".join(TRANSLIT.get(t, t) for t in core.split()))
        known = [w for w in addr_words(addr) if (c, w) in word_df]
        rare = sorted(known, key=lambda w: word_df[(c, w)])[:2]
        ns = [n for n in nums.split() if len(n) >= 2][:3]
        for name in names:
            toks = name.split()
            if not toks:
                continue
            # common words become rare when paired with a rare address word ("guru" + "ernakulam")
            k.update(f"wn|{t}|{w}" for t in toks if len(t) >= 3 for w in rare)
            k.update(f"nn|{n}|{t}" for t in toks[:3] if len(t) >= 3 for n in ns)  # address number + name word
            j = "".join(toks)
            if len(j) >= 7:
                k.add(f"jp|{j[:7]}")  # start of the name without spaces (guruinternational, abhapharmaceutica1)
            k.add(f"c|{' '.join(sorted(toks))}")
            if len(toks) >= 2:
                k.add(f"p|{toks[0]} {toks[1]}")
            j = "".join(toks)
            if len(j) >= 6:
                k.add(f"j|{j}")
            k.update(f"w|{t}" for t in toks if len(t) >= 2)
        if h:
            k.add(f"a|{first_word_after(addr, h)}")
        k.update(f"nw|{n}|{w}" for n in ns for w in rare)
        if len(rare) == 2:
            k.add(f"ww|{min(rare)}|{max(rare)}")
        for key in k:
            idx.append(i)
            keys.append(f"{c}|{key}")
    return np.array(idx, dtype=np.int32), keys


def hash_keys(keys):
    return pd.util.hash_array(np.array(keys, dtype=object))


# ---- the key building runs in parallel (it's a python loop over millions of records)
_WORKER = {}


def _init_worker(word_df, translit):
    _WORKER["word_df"] = word_df
    TRANSLIT.clear()
    TRANSLIT.update(translit)


def _chunk_keys(args):
    df, with_types = args
    i, k = record_keys(df, _WORKER["word_df"])
    types = np.array([x.split("|", 2)[1] for x in k]) if with_types else None
    return i, hash_keys(k), types


def keys_parallel(df, word_df, chunk=200_000, with_types=True):
    """Same as record_keys but on all cores, and returns (row index, key hash, key type) arrays."""
    chunks = [df.iloc[s:s + chunk] for s in range(0, len(df), chunk)]
    workers = max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(word_df, dict(TRANSLIT))) as ex:
        res = list(ex.map(_chunk_keys, [(c, with_types) for c in chunks]))
    idx = np.concatenate([r[0] + n * chunk for n, r in enumerate(res)]) if res else np.empty(0, np.int32)
    types = np.concatenate([r[2] for r in res]) if res and with_types else None
    return idx.astype(np.int32), np.concatenate([r[1] for r in res]) if res else np.empty(0, np.uint64), types


def s1_key_table(s1):
    """Kept S1 keys with their weight, plus the address word counts."""
    word_df = Counter((c, w) for c, a in zip(s1.country, s1.addr_norm) for w in addr_words(a))
    i1, h1, types = keys_parallel(s1, word_df)
    t1 = pd.DataFrame({"i": i1, "h": h1, "t": types})
    t1 = t1.join(t1.groupby("h").size().rename("df"), on="h")
    t1 = t1[t1.df.values <= t1.t.map(CAPS).values]
    t1["w"] = np.log(len(s1) / t1.df.values).astype(np.float32)
    return t1[["h", "i", "w"]], word_df


def candidate_keys(split, word_df, kept_h):
    """Keys of every S2/S3 record that some S1 also has. Returns (keys table, candidate ids)."""
    ids, parts, offset = [], [], 0
    for src in ["s2", "s3"]:
        c = load_normalized(split, src, columns=COLS)
        for start in range(0, len(c), 1_000_000):  # slices, filtered right away, so memory stays low
            ic, h, _ = keys_parallel(c.iloc[start:start + 1_000_000], word_df, with_types=False)
            ok = np.isin(h, kept_h)
            parts.append(pd.DataFrame({"j": (ic[ok] + start + offset).astype(np.int32), "h": h[ok]}))
            del ic, h, ok
        ids.append(c.entity_id.values)
        offset += len(c)
        log(f"{src} keys done")
        del c
    return pd.concat(parts, ignore_index=True), np.concatenate(ids)


def block(split, val_only=False, k=K):
    s1 = load_normalized(split, "s1", columns=COLS)
    t1, word_df = s1_key_table(s1)  # rarity always from all S1s, also in --val mode
    log(f"S1 keys kept: {len(t1):,}")
    if val_only:
        rows = np.flatnonzero([split_of(e) == "val" for e in s1.entity_id])
        t1 = t1[np.isin(t1.i.values, rows)]
        log(f"val only: {len(rows):,} S1s")
    tc, cand_ids = candidate_keys(split, word_df, np.unique(t1.h.values))
    log(f"candidate keys: {len(tc):,}")

    parts, n_slices = [], 1 if val_only else 10  # S1s in slices so the pairs before the top-K cut fit in memory
    for s in range(n_slices):
        m = tc.merge(t1[t1.i.values % n_slices == s], on="h").groupby(["i", "j"], as_index=False).w.sum()
        parts.append(m.sort_values(["i", "w"], ascending=[True, False]).groupby("i").head(k))
        log(f"slice {s + 1}/{n_slices}: {len(parts[-1]):,} pairs")
    cand = pd.concat(parts, ignore_index=True)
    del parts, tc
    cand = pd.DataFrame({"s1_id": s1.entity_id.values[cand.i.values], "cand_id": cand_ids[cand.j.values],
                         "block_score": cand.w.values})
    cand = cand.sort_values(["s1_id", "block_score"], ascending=[True, False], ignore_index=True)
    n_s1 = len(rows) if val_only else len(s1)
    log(f"{len(cand):,} pairs, {len(cand) / n_s1:.1f} per S1")
    return cand, s1[["entity_id", "country"]]


def val_recall(cand, s1):
    """Micro recall on the val split, overall, per country and for smaller K."""
    gt = read_ground_truth(ground_truth_path())
    val = s1[[split_of(e) == "val" for e in s1.entity_id]]
    true = pd.DataFrame([(a, m) for a in val.entity_id for m in gt[a]], columns=["s1_id", "cand_id"])
    true = true.merge(val.rename(columns={"entity_id": "s1_id"}), on="s1_id")
    c = cand[cand.s1_id.isin(set(val.entity_id))].copy()
    c["rank"] = c.groupby("s1_id").cumcount() + 1
    hit = true.merge(c, on=["s1_id", "cand_id"], how="left")
    print(f"val recall: {hit['rank'].notna().mean():.4f}")
    for country, g in hit.groupby("country"):
        print(f"  {country}: {g['rank'].notna().mean():.4f}")
    for kk in (10, 20, 30):
        print(f"  top {kk}: {(hit['rank'] <= kk).mean():.4f}")


def main():
    ap = argparse.ArgumentParser(description="key blocker")
    ap.add_argument("split", choices=["train", "test"])
    ap.add_argument("--name", default="keys", help="writes data/cache/candidates_<name>_<split>.parquet")
    ap.add_argument("--val", action="store_true", help="only val S1s, don't save (quick recall check)")
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--no-translit", action="store_true", help="don't use the Indian-script word table")
    args = ap.parse_args()
    if not args.no_translit:
        from .translit import load
        TRANSLIT.update(load())
        log(f"translit table: {len(TRANSLIT):,} words" if TRANSLIT else "no translit table (python -m er.translit)")
    cand, s1 = block(args.split, args.val and args.split == "train", args.k)
    if args.split == "train":
        val_recall(cand, s1)
    if not args.val:
        out = CACHE_DIR / f"candidates_{args.name}_{args.split}.parquet"
        cand.to_parquet(out, index=False)
        log(f"saved {out.name}")


if __name__ == "__main__":
    main()
