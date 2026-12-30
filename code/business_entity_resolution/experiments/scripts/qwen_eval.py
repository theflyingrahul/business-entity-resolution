"""Can a local Qwen (Apache) tell true matches from decoys where our LightGBM is unsure? Labelled dev_val pairs."""
import sys, json, math, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/business_entity_resolution/src"))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from er.features import key_to_id
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
MODEL = sys.argv[2] if len(sys.argv) > 2 else "qwen3:4b"
p = pd.read_parquet(ROOT / "scratch/exp/e5/val_pairs.parquet")
p = p[(p.prob > 0.05) & (p.prob < 0.95)].sample(N, random_state=0)
p["s1_id"], p["cand_id"] = key_to_id(p.s1_key.values), key_to_id(p.cand_key.values)
C = ROOT / "data/cache"
txt = {}
for f, ids in [("s1", p.s1_id), ("s2", p.cand_id), ("s3", p.cand_id)]:
    d = pd.read_parquet(C / f"norm_v3_train_{f}.parquet", columns=["entity_id", "business_name", "business_address"],
                        filters=[("entity_id", "in", list(set(ids)))])
    txt.update(zip(d.entity_id, d.business_name.str.strip() + " | " + d.business_address.str.strip()))
INTRO = ("You check business records for entity resolution. Record A is from a clean reference list. Record B is from a "
         "noisy source: it can have typos, abbreviations (Rd/Road, Pvt/Private, Inc/Incorporated), legal words added or "
         "dropped, address parts missing or reordered, an empty address, a website instead of the name, or a name written "
         "in an Indian script. Some B records are a different business that only looks similar: a different house number "
         "on the same street, a name with a different or extra word, or another business at the same address.\n"
         "Is B the same business as A?\n")


def ask(a, b):
    prompt = (f"<|im_start|>user\n{INTRO}A: {a}\nB: {b}<|im_end|>\n<|im_start|>assistant\n"
              "<think>\n\n</think>\n\nAnswer (yes or no):")
    body = {"model": MODEL, "raw": True, "stream": False, "logprobs": True, "top_logprobs": 10,
            "options": {"temperature": 0, "num_predict": 1, "num_ctx": 1024}, "prompt": prompt}
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://localhost:11434/api/generate",
                                                                json.dumps(body).encode(), {"Content-Type": "application/json"})))
    y = n = 1e-9
    for t in r["logprobs"][0]["top_logprobs"]:
        w = t["token"].strip().lower()
        if w == "yes":
            y += math.exp(t["logprob"])
        elif w == "no":
            n += math.exp(t["logprob"])
    return y / (y + n)


t0 = time.time()
q = []
for i, (a, b) in enumerate(zip(p.s1_id, p.cand_id)):
    q.append(ask(txt[a], txt[b]))
    if i % 200 == 0:
        print(f"{i} pairs, {time.time() - t0:.0f}s", flush=True)
p["qwen"] = q
p.to_parquet(ROOT / f"scratch/fresh/qwen_eval_{MODEL.replace(':', '_')}.parquet", index=False)
y = p.label.values
print(f"\n{N} uncertain val pairs ({y.mean():.2f} true), {time.time() - t0:.0f}s")
print(f"AUC  lightgbm {roc_auc_score(y, p.prob):.4f}   qwen {roc_auc_score(y, p.qwen):.4f}   "
      f"average of ranks {roc_auc_score(y, p.prob.rank() + p.qwen.rank()):.4f}")
for t in [0.5]:
    print(f"accuracy at 0.5: lightgbm {((p.prob > t) == y).mean():.3f}  qwen {((p.qwen > t) == y).mean():.3f}")
