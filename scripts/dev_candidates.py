"""Dev-only candidates for matcher experiments, on a sample of train S1s.

NOT our blocking (a teammate owns that). This rebuilds the temporary blocker described in
docs/HOW_IT_WORKS.md section 2 (keys c/a/j/p, weights 3/3/2/1, same country, drop keys with >30 S1 or
>300 S2/S3, top 50 per S1) so a cloud session without Vaibhav's parquet can train and score the matcher.
Candidates still come from the full S2/S3 pool, so decoys are there like on test.

    python scripts/dev_candidates.py --train-s1 60000 --val-s1 40000 --name candidates_dev

Writes data/cache/<name>_train.parquet (s1_id, cand_id, block_score), train + val S1s together, and
data/cache/<name>_s1_train.parquet with the sampled S1 ids (some have no candidates; they still count in F0.5).
Use them with: python -m er.cascade train --cands <name> --s1-sample <name>_s1
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "business_entity_resolution" / "src"))

from er.config import CACHE_DIR  # noqa: E402
from er.normalize import load_normalized  # noqa: E402
from er.split import split_of  # noqa: E402

COLS = ["entity_id", "country", "name_core", "name_alt", "addr_norm", "hnum"]
SKIP_AFTER_NUM = {"st", "rd", "ave", "dr", "ln", "blvd", "ct", "cir", "ter", "trl", "n", "s", "e", "w", "ne", "nw",
                  "se", "sw", "no", "sec", "ngr", "rue", "bis", "ter", "and"}
WEIGHT = {"c": 3, "a": 3, "j": 2, "p": 1}


def _core(alt):
    from er.normalize import name_core
    return name_core(alt) if alt else ""


def record_keys(df):
    """Long DataFrame (row, kind, key) with the temp blocker's keys, prefixed by country."""
    rows, kinds, keys = [], [], []

    def add(i, kind, k, country):
        if k:
            rows.append(i)
            kinds.append(kind)
            keys.append(f"{country}|{kind}|{k}")

    for i, (country, core, alt, addr, hnum) in enumerate(zip(df.country, df.name_core, df.name_alt, df.addr_norm,
                                                              df.hnum)):
        for name in (core, _core(alt)):
            toks = name.split()
            if not toks:
                continue
            add(i, "c", " ".join(sorted(toks)), country)
            j = "".join(toks)
            if len(j) >= 6:
                add(i, "j", j, country)
            if len(toks) >= 2:
                add(i, "p", " ".join(toks[:2]), country)
        if hnum:
            toks = addr.split()
            for t, tok in enumerate(toks):
                if tok.lstrip("0").startswith(hnum):
                    nxt = next((w for w in toks[t + 1:] if w not in SKIP_AFTER_NUM and not w.isdigit()), "")
                    if nxt:
                        add(i, "a", f"{hnum} {nxt}", country)
                    break
    out = pd.DataFrame({"row": np.array(rows, dtype=np.int64), "kind": kinds, "key": keys})
    out["h"] = pd.util.hash_array(out.key.to_numpy(dtype=object))
    return out.drop(columns="key").drop_duplicates(["row", "h"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-s1", type=int, default=60_000)
    ap.add_argument("--val-s1", type=int, default=40_000)
    ap.add_argument("--name", default="candidates_dev")
    ap.add_argument("--top", type=int, default=50)
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    s1 = load_normalized("train", "s1", columns=COLS)
    k1_all = record_keys(s1)
    n_s1 = k1_all.groupby("h").row.transform("size")
    k1_all = k1_all[n_s1 <= 30]
    print(f"S1 keys: {len(k1_all):,}", flush=True)

    split = np.array([split_of(i) for i in s1.entity_id])
    pick = np.concatenate([
        rng.choice(np.flatnonzero(split == "train"), args.train_s1, replace=False),
        rng.choice(np.flatnonzero(split == "val"), args.val_s1, replace=False),
    ])
    k1 = k1_all[k1_all.row.isin(pick)]
    wanted = set(k1.h.tolist())

    parts = []
    for src in ("s2", "s3"):
        c = load_normalized("train", src, columns=COLS)
        kc = record_keys(c)
        kc = kc[kc.h.isin(wanted)]
        kc["cand_id"] = c.entity_id.values[kc.row.values]
        parts.append(kc.drop(columns="row"))
        print(f"{src} keys kept: {len(kc):,}", flush=True)
        del c
    kc = pd.concat(parts, ignore_index=True)
    kc = kc[kc.groupby("h").cand_id.transform("size") <= 300]

    pairs = k1.merge(kc, on=["h", "kind"])
    pairs["w"] = pairs.kind.map(WEIGHT).astype(np.float32)
    pairs["s1_id"] = s1.entity_id.values[pairs.row.values]
    # a pair sharing both the c key of the name and of the dba name counts once per key kind
    pairs = pairs.drop_duplicates(["s1_id", "cand_id", "kind"])
    sc = pairs.groupby(["s1_id", "cand_id"], as_index=False).w.sum().rename(columns={"w": "block_score"})
    sc = sc.sort_values(["s1_id", "block_score"], ascending=[True, False])
    sc = sc[sc.groupby("s1_id").cumcount() < args.top]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{args.name}_train.parquet"
    sc.reset_index(drop=True).to_parquet(path, index=False)
    pd.DataFrame({"s1_id": s1.entity_id.values[pick]}).to_parquet(CACHE_DIR / f"{args.name}_s1_train.parquet")
    print(f"wrote {path}: {len(sc):,} pairs, {sc.s1_id.nunique():,} of {len(pick):,} S1s have candidates, "
          f"{len(sc) / len(pick):.1f} per S1")


if __name__ == "__main__":
    main()
