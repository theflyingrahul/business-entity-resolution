"""Does the laptop (transformers 5.x) give the same cross-encoder scores as the Kaggle run? 2000 dev_val pairs."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scratch/fresh"))
import numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from local_ce import texts, CE
k = pd.read_parquet(CE / "ce_scores_dev_val.parquet").sample(2000, random_state=0)
txt = texts("train", list(set(k.s1_id) | set(k.cand_id)))
tok = AutoTokenizer.from_pretrained(CE / "ce_model")
m = AutoModelForSequenceClassification.from_pretrained(CE / "ce_model", num_labels=1).float().cuda().eval()
res = []
with torch.inference_mode():
    for i in range(0, len(k), 64):
        s = k.iloc[i:i + 64]
        enc = tok([txt[x] for x in s.s1_id], [txt[x] for x in s.cand_id], truncation=True, max_length=128, padding=True, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            res.append(m(**enc).logits.squeeze(-1).float().cpu().numpy())
r = np.concatenate(res)
d = np.abs(r - k.ce.values)
print(f"laptop vs kaggle logits: corr {np.corrcoef(r, k.ce.values)[0,1]:.5f}, mean abs diff {d.mean():.4f}, max {d.max():.4f}")
