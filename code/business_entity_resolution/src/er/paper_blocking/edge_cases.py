"""Recall broken down by the Stage-1 edge cases (Rahul's checklist), for several blockers at once.

Each true (S1, S2/S3) pair of the val sample gets tags that can be read off the data; recall@k is then
reported per tag and per blocker, so it is clear which cases lose the most pairs.

    python -m er.paper_blocking.edge_cases --runs temp_blocker bm25_full fuse_bm25_full+temp_blocker_k20 --k 20

Checklist cases covered (number = checklist row):
  2/3 one vs several true matches, 4/5/6 S2-only / S3-only / both, 32 S2 vs S3 pairs,
  7 missing name, 8 missing address, 9 missing country, 17/19 Indian script on the S2/S3 side,
  11/13/14 name differences (legal-word-only, word order, other spelling), 20 address shorter,
  22 address reordered, 24 house number differs, 25/27 common vs rare name, 26 common address,
  28 rank > k (the R@k columns), 30 pairs only one blocker finds, 33 per country (France has no labels).
Case 1 (no true match) has nothing to recall, so it only gets a count. 10/12/15/16/18/21/23 are handled
or hidden by normalization (er/normalize.py) and aren't separately detectable after it.
"""

import argparse

import numpy as np
import pandas as pd

from ..normalize import load_normalized
from .data import COLS, RUNS_DIR, add_text, load_queries, load_truth, log


def pair_table(queries, truth, split="train"):
    """One row per true pair with the S1 and candidate fields side by side."""
    rows = [(s, m) for s in queries.entity_id for m in truth.get(s, ())]
    p = pd.DataFrame(rows, columns=["s1_id", "cand_id"])
    want = set(p.cand_id)
    cols = COLS + ["is_indic", "hnum"]
    c = pd.concat([load_normalized(split, s, columns=cols) for s in ("s2", "s3")], ignore_index=True)
    c = c[c.entity_id.isin(want)]
    ct = add_text(c).assign(is_indic=c.is_indic.values, hnum=c.hnum.astype(str).values).set_index("entity_id")
    s1n = load_normalized(split, "s1", columns=["entity_id", "hnum"]).set_index("entity_id").hnum.astype(str)
    q = queries.set_index("entity_id")
    p = p[p.cand_id.isin(ct.index)].reset_index(drop=True)
    a, b = q.loc[p.s1_id], ct.loc[p.cand_id]
    return pd.DataFrame({
        "s1_id": p.s1_id.values, "cand_id": p.cand_id.values, "country": a.country.values,
        "a_name": a.name.values, "b_name": b.name.values, "a_core": a.core.values, "b_core": b.core.values,
        "a_addr": a.addr.values, "b_addr": b.addr.values, "b_indic": b.is_indic.values.astype(bool),
        "a_hnum": s1n.reindex(p.s1_id).fillna("").values, "b_hnum": b.hnum.values, "b_country": b.country.values,
    })


def tag(p, core_freq, addr_freq, queries, truth):
    sets = lambda xs: [frozenset(x.split()) for x in xs]
    n_true = p.groupby("s1_id").cand_id.transform("size")
    src = p.cand_id.str[:2]
    srcs = p.groupby("s1_id").cand_id.transform(lambda x: "".join(sorted(set(x.str[:2]))))
    a_core, b_core = sets(p.a_core), sets(p.b_core)
    a_addr, b_addr = sets(p.a_addr), sets(p.b_addr)
    same_core = np.array([x == y for x, y in zip(a_core, b_core)])
    t = {
        "all": np.ones(len(p), bool),
        "02 S1 has 1 true match": n_true == 1,
        "03 S1 has 2-3 true matches": n_true.between(2, 3),
        "03 S1 has 4+ true matches": n_true >= 4,
        "04 S1 matches in S2 only": srcs == "S2",
        "05 S1 matches in S3 only": srcs == "S3",
        "06 S1 matches in S2 and S3": srcs == "S2S3",
        "32 pair is S2": src == "S2",
        "32 pair is S3": src == "S3",
        "07 candidate name empty": p.b_core.str.strip() == "",
        "08 candidate address empty": p.b_addr.str.strip() == "",
        "08 S1 address empty": p.a_addr.str.strip() == "",
        "09 candidate country empty": p.b_country.str.strip() == "",
        "17/19 candidate name in Indian script": p.b_indic,
        "13 names equal after dropping legal/filler words": (p.a_name != p.b_name) & same_core,
        "14 name same words, other order": np.array([x == y and a != b for x, y, a, b in
                                                     zip(a_core, b_core, p.a_core, p.b_core)]),
        "11 core name differs (typo, abbreviation, extra word)": ~same_core,
        "11 no core-name word in common": np.array([not (x & y) for x, y in zip(a_core, b_core)]),
        "20 candidate address has < half the S1 address words": np.array(
            [len(y) < 0.5 * len(x) for x, y in zip(a_addr, b_addr)]),
        "22 address same words, other order": np.array([x == y and a != b for x, y, a, b in
                                                        zip(a_addr, b_addr, p.a_addr, p.b_addr)]),
        "24 house number differs": (p.a_hnum != "") & (p.b_hnum != "") & (p.a_hnum != p.b_hnum),
        "24 house number missing on candidate": (p.a_hnum != "") & (p.b_hnum == ""),
    }
    f = p.a_core.map(core_freq).fillna(0).values
    t["27 rare S1 name (<= 5 corpus records)"] = f <= 5
    t["25 common S1 name (100-999 records)"] = (f >= 100) & (f < 1000)
    t["25 very common S1 name (1000+ records)"] = f >= 1000
    af = p.a_addr.map(addr_freq).fillna(0).values
    t["26 S1 address shared by 20+ corpus records"] = af >= 20
    for c in sorted(p.country.unique()):
        t[f"33 country {c}"] = (p.country == c).values
    return pd.DataFrame(t)


def ranks(path, s1_ids):
    c = pd.read_parquet(path, columns=["s1_id", "cand_id", "block_score"])
    c = c[c.s1_id.isin(s1_ids)].sort_values(["s1_id", "block_score"], ascending=[True, False], kind="stable")
    c["rank"] = c.groupby("s1_id").cumcount() + 1
    return c.set_index(["s1_id", "cand_id"])["rank"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run names under output/paper_blocking")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n-queries", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-pairs", type=int, default=100, help="hide cases with fewer true pairs")
    ap.add_argument("--out", default="edge_cases")
    args = ap.parse_args()

    queries = load_queries("train", "val", args.n_queries, args.seed)
    truth = load_truth(queries.entity_id)
    n_zero = sum(1 for s in queries.entity_id if not truth.get(s))
    p = pair_table(queries, truth)
    log(f"{len(p):,} true pairs, {n_zero:,} of {len(queries):,} S1s have no true match (case 1)")

    corpus = pd.concat([load_normalized("train", s, columns=["name_core", "addr_norm"]) for s in ("s2", "s3")])
    core_freq = corpus.name_core.value_counts()
    addr_freq = corpus.addr_norm[corpus.addr_norm != ""].value_counts()
    del corpus
    tags = tag(p, core_freq, addr_freq, queries, truth)

    key = pd.MultiIndex.from_arrays([p.s1_id, p.cand_id])
    found = {}
    for r in args.runs:
        rk = ranks(RUNS_DIR / r / "candidates.parquet", set(queries.entity_id)).reindex(key).to_numpy()
        found[r] = np.nan_to_num(rk, nan=1e9) <= args.k
    rows = []
    for name in tags.columns:
        m = tags[name].to_numpy(bool)
        if m.sum() < args.min_pairs and name != "all":
            continue
        row = {"case": name, "true_pairs": int(m.sum()), "share_%": round(100 * m.mean(), 1)}
        for r in args.runs:
            row[f"{r} R@{args.k}"] = round(100 * found[r][m].mean(), 1)
        # pairs lost in this case, as a share of all pairs lost by the last run (where recall goes)
        lost = ~found[args.runs[-1]]
        row[f"% of {args.runs[-1]} misses"] = round(100 * (lost & m).sum() / max(lost.sum(), 1), 1)
        rows.append(row)
    if len(args.runs) >= 2:
        a, b = found[args.runs[0]], found[args.runs[1]]
        log(f"30 multi-pass rescue: {args.runs[1]} finds {int((b & ~a).sum()):,} pairs {args.runs[0]} misses, "
            f"{args.runs[0]} finds {int((a & ~b).sum()):,} pairs {args.runs[1]} misses")
    table = pd.DataFrame(rows)
    out = RUNS_DIR / args.out
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"edge_cases_k{args.k}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
