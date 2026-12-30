"""Cross-encoder scoring on the laptop GPU (RTX 3050, 4 GB), low RAM, most uncertain pairs first, saved in parts.
  python -m er.final.ce_score
Model: data/cache/ce/ce_model (saved by the Kaggle run). Pairs: ce_extra_train_fused40_band.parquet (train texts),
then ce_test_fused40_band.parquet (test texts) ordered by |p1 - 0.5|. Every 100k pairs a part is written to
data/cache/ce/parts/<name>_<i>.parquet, so it can be stopped any time and rerun (finished parts are skipped).
Same text as the Kaggle run: raw "business_name | business_address", S1 first."""
import sys, time
from pathlib import Path
from er.config import REPO_ROOT as ROOT
import numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CE = ROOT / "data/cache/ce"
PARTS = CE / "parts"; PARTS.mkdir(exist_ok=True)
BATCH, MAX_LEN, PART = 64, 128, 100_000
T0 = time.time()
log = lambda m: print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


def texts(split, ids):
    out = {}
    for s in ["s1", "s2", "s3"]:
        d = pd.read_parquet(ROOT / f"data/cache/norm_v3_{split}_{s}.parquet",
                            columns=["entity_id", "business_name", "business_address"],
                            filters=[("entity_id", "in", ids)])
        out.update(zip(d.entity_id, (d.business_name.str.strip() + " | " + d.business_address.str.strip()).tolist()))
    return out


def main():
    tok = AutoTokenizer.from_pretrained(CE / "ce_model")
    model = AutoModelForSequenceClassification.from_pretrained(CE / "ce_model", num_labels=1).float().cuda().eval()  # fp32 weights + fp16 autocast, like the Kaggle run
    log("model on " + torch.cuda.get_device_name(0))
    names = sys.argv[1:] or ["extra_train_fused40_band", "test_fused40_band"]  # file ce_<name>.parquet, split from the name
    jobs = [(n, "test" if n.startswith("test") else "train", pd.read_parquet(CE / f"ce_{n}.parquet")) for n in names]
    for name, split, df in jobs:
        df = df.iloc[np.argsort(np.abs(df.p1.values - 0.5), kind="stable")].reset_index(drop=True)  # most uncertain first
        n_parts = (len(df) + PART - 1) // PART
        todo = [i for i in range(n_parts) if not (PARTS / f"{name}_{i:03d}.parquet").exists()]
        if not todo:
            continue
        txt = texts(split, list(set(df.s1_id) | set(df.cand_id)))
        log(f"{name}: {len(df):,} pairs in {n_parts} parts, {len(todo)} to do, texts {len(txt):,}")
        for i in todo:
            part = df.iloc[i * PART:(i + 1) * PART]
            a, b = [txt[x] for x in part.s1_id], [txt[x] for x in part.cand_id]
            order = np.argsort([len(x) + len(y) for x, y in zip(a, b)])
            res = np.empty(len(part), np.float32)
            with torch.inference_mode():
                for j in range(0, len(order), BATCH):
                    idx = order[j:j + BATCH]
                    enc = tok([a[k] for k in idx], [b[k] for k in idx], truncation=True, max_length=MAX_LEN,
                              padding=True, return_tensors="pt").to("cuda")
                    with torch.autocast("cuda", dtype=torch.float16):
                        out = model(**enc).logits.squeeze(-1)
                    res[idx] = out.float().cpu().numpy()
            pd.DataFrame({"s1_id": part.s1_id.values, "cand_id": part.cand_id.values, "ce": res}).to_parquet(
                PARTS / f"{name}_{i:03d}.parquet", index=False)
            done = sum((PARTS / f"{name}_{k:03d}.parquet").exists() for k in range(n_parts))
            log(f"{name}: part {i + 1}/{n_parts} saved ({done * PART / 1000:.0f}k pairs, p1 up to "
                f"|p-0.5| {abs(part.p1.values[-1] - 0.5):.3f})")
        # all parts of this job -> one file named like the Kaggle output, so apply_ce.py / exp.py pick it up
        files = sorted(PARTS.glob(f"{name}_*.parquet"))
        pd.concat([pd.read_parquet(f) for f in files]).to_parquet(CE / f"ce_scores_{name}.parquet", index=False)
        log(f"wrote ce_scores_{name}.parquet")


if __name__ == "__main__":
    main()
