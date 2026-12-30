"""Reading the tsv files and writing the output files."""

from pathlib import Path

import pandas as pd


def read_source(path, nrows=None):
    """Reads a source file (entity_id, business_name, business_address, country).

    Everything is read as string, and keep_default_na=False so empty addresses stay ""
    and names like "NA" or "null" don't become NaN.
    """
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, nrows=nrows, quoting=3)


def read_ground_truth(path):
    """Reads train_ground_truth.tsv into {s1_id: set of matched ids}."""
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, quoting=3)
    return {
        s1: set(ids.split(",")) if ids else set()
        for s1, ids in zip(df["source1_entity_id"], df["matched_entity_ids"])
    }


def write_id_lists(mapping, all_s1_ids, path, kind="matching"):
    """Writes matching_results.tsv (kind="matching") or candidate_pairs.tsv (kind="candidate").

    mapping is {s1_id: list of S2/S3 ids}. Writes one row for every id in all_s1_ids
    (empty if it has no matches), removes duplicate ids and drops anything that isn't S2-/S3-,
    so the file passes the validator.
    """
    return write_rows(((s1, mapping.get(s1, [])) for s1 in all_s1_ids), path, kind)


def write_rows(rows, path, kind="matching"):
    """Same as write_id_lists but takes (s1_id, ids) rows one by one, so huge outputs don't need to sit
    in memory. The caller must give every S1 exactly once."""
    col = {"matching": "matched_entity_ids", "candidate": "candidate_entity_ids"}[kind]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"source1_entity_id\t{col}\n")
        for s1, ids in rows:
            ids = dict.fromkeys(i for i in ids if i.startswith(("S2-", "S3-")))
            f.write(f"{s1}\t{','.join(ids)}\n")
    return path
