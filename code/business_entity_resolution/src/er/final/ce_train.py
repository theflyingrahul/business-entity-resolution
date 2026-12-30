"""Cross-encoder training + dev scoring (GPU). Two modes:
  local (default outside Kaggle): python -m er.final.ce_train   reads the pair ids made by ce_data.py / ce_extra.py
      from data/cache/ce/, writes ce_model/ and ce_scores_dev_*.parquet there. No git, no waiting.
  Kaggle (how our run was done, T4 x2, 3.6 h): paste into a notebook cell; needs internet and a GITHUB_TOKEN secret:

1. clones the repo, rebuilds the train/test tsv files from the <your private data branch> branch
2. reads pair ids from the ce-data branch (ce_train / ce_dev_* .parquet, made on the laptop)
3. fine-tunes mdeberta-v3-base (MIT) on raw "name | address" text of S1 and candidate, 1 epoch
4. scores the dev pairs, prints AUC on the uncertain band next to the LightGBM stage-1 AUC
5. keeps checking the ce-data branch for ce_test_*.parquet, scores each new one, pushes ce_scores_* back
   (or leaves them in /kaggle/working if the push fails). Stops when a file named STOP shows up or after WAIT_H hours.
"""
import os, subprocess, sys, time, math, glob
from pathlib import Path

MODEL = os.environ.get("CE_MODEL", "microsoft/mdeberta-v3-base")
MAX_LEN = int(os.environ.get("CE_MAX_LEN", 128))
BATCH = int(os.environ.get("CE_BATCH", 64))
LR = float(os.environ.get("CE_LR", 3e-5))
MAX_TRAIN = int(os.environ.get("CE_MAX_TRAIN", 1_500_000))
WAIT_H = float(os.environ.get("CE_WAIT_H", 3))  # idle waiting still uses GPU quota
SECRET = os.environ.get("CE_SECRET", "GITHUB_TOKEN")
REPO = "github.com/theflyingrahul/business-entity-resolution.git"
KAGGLE = Path("/kaggle/working").exists()
LOCAL = os.environ.get("CE_LOCAL", "0" if KAGGLE else "1") == "1"
if LOCAL:
    from er.config import CACHE_DIR, DATA_DIR, REPO_ROOT
    W = CACHE_DIR / "ce"
    WAIT_H = 0.0  # nothing to wait for: test pairs are scored with er.final.ce_score
else:
    W = Path("/kaggle/working") if KAGGLE else Path.cwd()
T0 = time.time()


def log(m):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {m}", flush=True)


def sh(cmd, check=True):
    return subprocess.run(cmd, shell=True, check=check, text=True, capture_output=True)


# ---------------------------------------------------------------- setup
if LOCAL:
    os.chdir(REPO_ROOT)
    DATA = DATA_DIR  # <root>/data or ER_DATA_DIR
    D = W


    def pull_ce_data():
        pass
else:
    try:
        from kaggle_secrets import UserSecretsClient
        TOKEN = UserSecretsClient().get_secret(SECRET)
    except Exception:
        TOKEN = os.environ.get("GH_TOKEN", "")
    URL = f"https://{TOKEN}@{REPO}" if TOKEN else f"https://{REPO}"
    R = Path("/tmp/repo") if W.name == "working" else W / "repo"  # keep the data out of the notebook output
    if not R.exists():
        sh(f"git clone -q --depth 1 {URL} {R}")
    os.chdir(R)
    if not Path("data/test/test_source3.tsv").exists():
        log("rebuilding the data from the shards branch")
        sh("git fetch -q --depth 1 origin <your private data branch>")
        sh("mkdir -p /tmp/shards && git archive FETCH_HEAD data/dataset | tar -x -C /tmp/shards")
        sh("python scripts/join_shards.py --shards /tmp/shards/data/dataset --splits train,test")
    D = W / "ce-data"
    DATA = Path("data")


    def pull_ce_data():
        if not D.exists():
            sh(f"git clone -q --depth 1 --branch ce-data {URL} {D}")
        else:
            sh(f"cd {D} && git pull -q --rebase", check=False)


    pull_ce_data()
log("repo, data and pair ids ready")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import roc_auc_score


def read(p):
    return pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False)


def texts(split):
    t = {}
    for s in ["source1", "source2", "source3"]:
        df = read(DATA / split / f"{split}_{s}.tsv")
        t.update(zip(df.entity_id, (df.business_name.str.strip() + " | " + df.business_address.str.strip()).tolist()))
    return t


TXT = {"train": texts("train")}
log(f"train texts {len(TXT['train']):,}")
tok = AutoTokenizer.from_pretrained(MODEL)


class Pairs(Dataset):
    def __init__(self, df, txt):
        self.a = [txt[i] for i in df.s1_id]
        self.b = [txt[i] for i in df.cand_id]
        self.y = df.label.astype(np.float32).values if "label" in df else np.zeros(len(df), np.float32)

    def __len__(self):
        return len(self.a)

    def __getitem__(self, i):
        return self.a[i], self.b[i], self.y[i]


def collate(batch):
    a, b, y = zip(*batch)
    enc = tok(list(a), list(b), truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
    enc["labels"] = torch.tensor(y)
    return enc


dev = torch.device("cuda")
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=1, torch_dtype=torch.float32).float().to(dev)
n_gpu = torch.cuda.device_count()
net = torch.nn.DataParallel(model) if n_gpu > 1 else model
log(f"{MODEL} on {n_gpu} gpu(s)")
CKPT = W / "ce_model"
LOAD = os.environ.get("CE_LOAD", "")  # folder of a model saved by an earlier run (notebook output added as input)
if LOAD and not (CKPT / "done").exists():
    sh(f"mkdir -p {CKPT} && cp -r {LOAD}/. {CKPT}/ && touch {CKPT}/done")
    log(f"copied the saved model from {LOAD}")


def forward(enc):
    enc = {k: v.to(dev, non_blocking=True) for k, v in enc.items()}
    y = enc.pop("labels")
    with torch.autocast("cuda", dtype=torch.float16):
        logit = net(**enc).logits.squeeze(-1)
    return logit.float(), y


# ---------------------------------------------------------------- train (skipped if a finished model is saved)
if not (CKPT / "done").exists():
    tr = pd.read_parquet(D / "ce_train.parquet").head(MAX_TRAIN)
    dl = DataLoader(Pairs(tr, TXT["train"]), batch_size=BATCH, shuffle=True, collate_fn=collate, num_workers=2,
                    drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * len(dl)), len(dl))
    scaler = torch.amp.GradScaler("cuda")  # weights stay fp32, autocast does fp16
    lossf = torch.nn.BCEWithLogitsLoss()
    net.train()
    run, bad = 0.0, 0
    for step, enc in enumerate(dl):
        logit, y = forward(enc)
        loss = lossf(logit, y)
        if not torch.isfinite(loss):
            bad += 1
            opt.zero_grad(set_to_none=True)
            if bad > 50:
                sys.exit("loss keeps going NaN, rerun with CE_MODEL=xlm-roberta-base")
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step else loss.item()
        if step % 500 == 0:
            left = (time.time() - T0) / max(step, 1) * (len(dl) - step) / 60
            log(f"step {step:,}/{len(dl):,} loss {run:.4f} (~{left:.0f} min left)")
    model.save_pretrained(CKPT)
    tok.save_pretrained(CKPT)
    (CKPT / "done").write_text("ok")
    log("trained and saved")
else:
    model = AutoModelForSequenceClassification.from_pretrained(CKPT, num_labels=1, torch_dtype=torch.float32).float().to(dev)
    net = torch.nn.DataParallel(model) if n_gpu > 1 else model
    log("loaded the saved model")


@torch.no_grad()
def score(df, txt):
    net.eval()
    order = np.argsort([len(a) + len(b) for a, b in zip(df.s1_id.map(txt), df.cand_id.map(txt))])  # less padding
    d = df.iloc[order]
    dl = DataLoader(Pairs(d, txt), batch_size=BATCH * 4, collate_fn=collate, num_workers=2)
    out = np.concatenate([forward(enc)[0].cpu().numpy() for enc in dl])
    res = np.empty(len(df), np.float32)
    res[order] = out
    return res


def push(files, msg):
    if LOCAL:
        return
    for f in files:
        sh(f"cp {f} {D}/")
    r = sh(f"cd {D} && git add -A && git -c user.name=Vaibhav -c user.email=noreply@example.com commit -qm '{msg}' "
           f"&& git push -q origin ce-data", check=False)
    log("pushed to ce-data" if r.returncode == 0 else f"push failed, files are in {W}: {r.stderr[-300:]}")


# ---------------------------------------------------------------- dev sets
done = []
for n in ([] if os.environ.get("CE_SKIP_DEV") else ["dev_val", "dev_s2", "dev_gate"]):
    out = W / f"ce_scores_{n}.parquet"
    if out.exists():
        continue
    df = pd.read_parquet(D / f"ce_{n}.parquet")
    df["ce"] = score(df, TXT["train"])
    df[["s1_id", "cand_id", "ce"]].to_parquet(out, index=False)
    band = (df.p1 > 0.01) & (df.p1 < 0.99)
    log(f"{n}: {len(df):,} pairs scored. band AUC cross-encoder {roc_auc_score(df.label[band], df.ce[band]):.4f} "
        f"vs stage 1 {roc_auc_score(df.label[band], df.p1[band]):.4f}; all kept pairs "
        f"{roc_auc_score(df.label, df.ce):.4f} vs {roc_auc_score(df.label, df.p1):.4f}")
    done.append(out)
if done:
    push(done, "cross-encoder scores for the dev sets")

# ---------------------------------------------------------------- more pair files as they show up
# ce_test_<name>.parquet -> test texts, ce_extra_train_<name>.parquet -> train texts (e.g. pairs of a new candidate set)
seen = set()
T_WAIT = time.time()  # the wait window starts after training / dev scoring
while time.time() - T_WAIT < WAIT_H * 3600:
    pull_ce_data()
    if (D / "STOP").exists():
        break
    new = [p for p in sorted(glob.glob(str(D / "ce_extra_train_*.parquet"))) + sorted(glob.glob(str(D / "ce_test_*.parquet")))
           if Path(p).name not in seen]
    for p in new:
        name = Path(p).name
        seen.add(name)
        split = "test" if name.startswith("ce_test_") else "train"
        out = W / ("ce_scores_" + name[len("ce_"):])
        if out.exists():
            continue
        if split not in TXT:
            TXT[split] = texts(split)
        df = pd.read_parquet(p)
        log(f"scoring {name}: {len(df):,} pairs")
        df["ce"] = score(df, TXT[split])
        df[["s1_id", "cand_id", "ce"]].to_parquet(out, index=False)
        push([out], f"cross-encoder scores for {name}")
    if not new:
        time.sleep(300)
log("finished")
