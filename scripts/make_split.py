"""
Makes the train/val/holdout split of the train S1 ids and prints a summary.
Everyone running this gets the exact same split (see er/split.py for how it works).

    python scripts/make_split.py

Writes data/cache/split.parquet (s1_id, country, split) for notebooks. In code you can also
just call er.split.split_of(s1_id) or er.split.load_split().
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "business_entity_resolution" / "src"))

from er.config import CACHE_DIR, check_data, ground_truth_path  # noqa: E402
from er.io import read_ground_truth  # noqa: E402
from er.split import load_split  # noqa: E402


def main():
    check_data(("train",))
    df = load_split()
    gt = read_ground_truth(ground_truth_path())
    df["n_matches"] = df.s1_id.map(lambda x: len(gt[x]))

    summary = df.groupby("split").agg(
        s1=("s1_id", "size"),
        pct=("s1_id", lambda s: round(len(s) / len(df) * 100, 1)),
        india_pct=("country", lambda s: round((s == "India").mean() * 100, 1)),
        no_match_pct=("n_matches", lambda s: round((s == 0).mean() * 100, 2)),
        true_pairs=("n_matches", "sum"),
    )
    print(summary.to_string())

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / "split.parquet"
    df[["s1_id", "country", "split"]].to_parquet(out, index=False)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
