"""Word table for business names written in an Indian script, learned from train-split true pairs.

anyascii turns "एसएस फूड" into "eses phud". For true pairs where the S1 name is latin and the candidate name is in an
Indian script, both core names are lined up word by word when they have the same number of words. A mapping is
kept when it's seen >= MIN_COUNT times and is the top English word for that transliterated word in >= MIN_SHARE of
its pairs (e.g. phud -> food, teknolojij -> technologies). Only S1s of the train split are used, never val/holdout.

    python -m er.translit        -> data/cache/translit_table.json   (~1 min)
"""
import json
from collections import Counter, defaultdict

import pandas as pd

from .config import CACHE_DIR, ground_truth_path
from .io import read_ground_truth
from .normalize import load_normalized
from .split import split_of

MIN_COUNT, MIN_SHARE = 3, 0.5
TABLE_PATH = CACHE_DIR / "translit_table.json"


def build():
    s1 = load_normalized("train", "s1", columns=["entity_id", "name_core", "is_indic"])
    s1 = s1[[split_of(i) == "train" for i in s1.entity_id]].set_index("entity_id")
    gt = read_ground_truth(ground_truth_path())
    owner = {m: a for a in s1.index for m in gt[a]}
    c = pd.concat([load_normalized("train", s, columns=["entity_id", "name_core", "is_indic"]) for s in ["s2", "s3"]])
    c = c[c.is_indic & c.entity_id.isin(owner.keys())]
    print(f"indic candidate names in train-split true pairs: {len(c):,}")

    counts = defaultdict(Counter)
    used = 0
    for cid, core in zip(c.entity_id, c.name_core):
        a = s1.name_core.get(owner[cid], "")
        ta, tb = a.split(), core.split()
        if not ta or len(ta) != len(tb):
            continue
        used += 1
        for x, y in zip(tb, ta):
            if x != y:
                counts[x][y] += 1
    print(f"aligned pairs: {used:,}, transliterated words seen: {len(counts):,}")

    table = {}
    for x, cnt in counts.items():
        total = sum(cnt.values())
        y, n = cnt.most_common(1)[0]
        if n >= MIN_COUNT and n / total >= MIN_SHARE:
            table[x] = y
    print(f"kept mappings: {len(table):,}")
    for x in list(table)[:25]:
        print(f"  {x} -> {table[x]}")
    TABLE_PATH.write_text(json.dumps(table, ensure_ascii=False))
    return table


def load():
    """The table if it was built, else {}."""
    return json.loads(TABLE_PATH.read_text(encoding="utf-8")) if TABLE_PATH.exists() else {}


if __name__ == "__main__":
    build()
