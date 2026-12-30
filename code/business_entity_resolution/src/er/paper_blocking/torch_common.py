"""Torch helpers shared by the GPU methods (dense.py, splade.py, colbert.py).

Everything is resumable: training saves a checkpoint every --save-every steps and continues from the last
one, encoding writes one file per shard and skips shards that exist, search writes one file per country.
Re-running the same command after a crash picks up where it stopped.

--base tiny builds a small random BERT and a WordPiece tokenizer trained on the data (no download).
Only for checking the pipeline end to end on a CPU; the scores mean nothing.
"""

import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import RUNS_DIR, log, serialize


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype():
    """bf16 autocast on the GPU (weights stay fp32). ER_FP32=1 turns it off (fp32 + TF32), in case of NaN."""
    if not torch.cuda.is_available():
        return None
    if os.environ.get("ER_FP32"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_dir(args, default_name):
    d = RUNS_DIR / (args.name or default_name)
    d.mkdir(parents=True, exist_ok=True)
    return d


def add_torch_args(ap, base="xlm-roberta-base"):
    ap.add_argument("--base", default=base, help="HF model name or local path (MIT/Apache only); 'tiny' = CPU smoke test")
    ap.add_argument("--max-len", type=int, default=64, help="tokens per record (names + addresses are short)")
    ap.add_argument("--train-s1", type=int, default=200000, help="labelled train-split S1s used for training")
    ap.add_argument("--train-countries", nargs="*", default=None,
                    help="train only on these countries (e.g. US), the paper's out-of-distribution setting")
    ap.add_argument("--positives", default="both", choices=["aug", "labels", "both"],
                    help="aug = self-supervised as in the paper, labels = true (S1, S2/S3) pairs, both = mixed")
    ap.add_argument("--aug-records", type=int, default=200000, help="corpus records used for aug positives")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--encode-batch", type=int, default=1024)
    ap.add_argument("--shard", type=int, default=200000, help="records per encoding shard")
    ap.add_argument("--stage", default="all", choices=["all", "train", "index", "search"])
    return ap


# ---------------------------------------------------------------- tokenizer / model loading

def tiny_tokenizer(texts, out_dir):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    path = Path(out_dir) / "tiny_tokenizer"
    if (path / "tokenizer.json").exists():
        return PreTrainedTokenizerFast.from_pretrained(path)
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = normalizers.Lowercase()
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[COL]", "[VAL]", "[Q]", "[D]"]
    tok.train_from_iterator(texts, trainers.WordPieceTrainer(vocab_size=4000, special_tokens=special))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
                                   sep_token="[SEP]", mask_token="[MASK]")
    fast.save_pretrained(path)
    return fast


def load_tokenizer(base, out_dir, sample_texts=None):
    if base == "tiny":
        return tiny_tokenizer(sample_texts, out_dir)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base)
    tok.add_special_tokens({"additional_special_tokens": ["[COL]", "[VAL]"]})
    return tok


def load_backbone(base, tok, mlm=False):
    from transformers import AutoModel, AutoModelForMaskedLM, BertConfig
    if base == "tiny":
        cfg = BertConfig(vocab_size=len(tok), hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
                         intermediate_size=128, max_position_embeddings=128)
        from transformers import BertForMaskedLM, BertModel
        m = BertForMaskedLM(cfg) if mlm else BertModel(cfg)
    else:
        m = (AutoModelForMaskedLM if mlm else AutoModel).from_pretrained(base)
    if m.get_input_embeddings().num_embeddings < len(tok):
        m.resize_token_embeddings(len(tok))
    return m


def tokenize(tok, texts, max_len):
    return tok(list(texts), padding=True, truncation=True, max_length=max_len, return_tensors="pt")


def to_dev(batch, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in batch.items()}


# ---------------------------------------------------------------- augmentation (DeepBlocker / Sudowoodo / Ditto)

def aug_delete_words(text, rng, max_frac=0.4):
    """DeepBlocker: randomly delete up to 40% of the words (never all)."""
    w = text.split()
    if len(w) < 2:
        return text
    n = rng.integers(0, int(len(w) * max_frac) + 1)
    drop = set(rng.choice(len(w), n, replace=False).tolist())
    return " ".join(x for i, x in enumerate(w) if i not in drop) or text


def aug_ditto(text, rng):
    """One of Ditto's operators (Sudowoodo uses these): delete span, swap words, delete a word, shuffle a
    few words. Serialized markers ([COL]/[VAL]) are kept."""
    w = text.split()
    if len(w) < 3:
        return text
    keep = [i for i, x in enumerate(w) if x not in ("[COL]", "[VAL]")]
    op = rng.integers(4)
    if op == 0 and len(keep) > 2:   # span delete
        s = rng.integers(len(keep))
        span = set(keep[s:s + rng.integers(1, 3)])
        w = [x for i, x in enumerate(w) if i not in span]
    elif op == 1 and len(keep) > 1:  # swap two words
        i, j = rng.choice(keep, 2, replace=False)
        w[i], w[j] = w[j], w[i]
    elif op == 2:                    # token delete
        d = rng.choice(keep)
        w = [x for i, x in enumerate(w) if i != d]
    else:                            # shuffle a short span
        s = rng.integers(len(keep))
        idx = keep[s:s + 4]
        vals = [w[i] for i in idx]
        rng.shuffle(vals)
        for i, v in zip(idx, vals):
            w[i] = v
    return " ".join(w) or text


def crop(text, rng, min_frac=0.5):
    """Contriever's independent cropping: a random contiguous span of words."""
    w = text.split()
    if len(w) < 3:
        return text
    n = max(2, int(len(w) * rng.uniform(min_frac, 1.0)))
    s = rng.integers(0, len(w) - n + 1)
    return " ".join(w[s:s + n])


# ---------------------------------------------------------------- training data

def training_texts(args, corpus):
    """(left, right) positive text pairs + the pool of records used for random negatives.

    labels: serialized (S1, true match) pairs from train-split S1s.
    aug:    corpus records paired with themselves; the method augments each side differently.
    """
    from .data import train_pairs
    left, right = [], []
    if args.positives in ("labels", "both"):
        q, s1_idx, cand_ids = train_pairs("train", "train", args.train_s1, args.seed, args.train_countries)
        by_id = corpus.set_index("entity_id")
        ok = [c in by_id.index for c in cand_ids]
        c = by_id.loc[[x for x, o in zip(cand_ids, ok) if o]].reset_index()
        left += serialize(q.iloc[s1_idx[np.array(ok, bool)]])
        right += serialize(c)
        log(f"{len(left):,} labelled positive pairs from {len(q):,} train S1s")
    pool = corpus if not args.train_countries else corpus[corpus.country.isin(args.train_countries)]
    pool = serialize(pool.sample(n=min(args.aug_records, len(pool)), random_state=args.seed))
    if args.positives in ("aug", "both"):
        left += pool
        right += pool
        log(f"{len(pool):,} self pairs for augmentation")
    return left, right, pool


# ---------------------------------------------------------------- checkpoints

def save_ckpt(path, model, opt, sched, step, extra=None):
    tmp = Path(str(path) + ".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step,
                "extra": extra or {}}, tmp)
    os.replace(tmp, path)


def load_ckpt(path, model, opt=None, sched=None):
    if not Path(path).exists():
        return 0, {}
    st = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(st["model"])
    if opt is not None:
        opt.load_state_dict(st["opt"])
    if sched is not None:
        sched.load_state_dict(st["sched"])
    log(f"resumed from {path} at step {st['step']}")
    return st["step"], st.get("extra", {})


def check_loss(loss, step):
    if not torch.isfinite(loss):
        raise SystemExit(f"loss is {loss.item()} at step {step}. Rerun the same command with ER_FP32=1 in front "
                         "(it resumes from the last checkpoint)")


def optimizer(model, args, total_steps):
    from transformers import get_linear_schedule_with_warmup
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * args.warmup), total_steps)
    return opt, sched


def epoch_batches(n, batch, seed, order=None):
    """Index batches for one epoch. Deterministic given the seed, so a resumed run gets the same batches
    and skips exactly the ones already done. order: a fixed record order (e.g. by cluster) to cut into
    batches, whose batch order is then shuffled."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n) if order is None else np.asarray(order)
    out = [idx[i:i + batch] for i in range(0, len(idx) - batch + 1, batch)]
    if order is not None:
        out = [out[i] for i in rng.permutation(len(out))]
    return out


# ---------------------------------------------------------------- encoding + exact dense search

@torch.no_grad()
def encode_sharded(texts, encode_fn, out_dir, prefix, shard, batch):
    """Encodes texts in shards of `shard` rows (fp16 .npy per shard, skipped if it exists). Returns a
    memmapped array of all rows."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for s in range(0, len(texts), shard):
        f = out_dir / f"{prefix}_{s // shard:05d}.npy"
        files.append(f)
        end = min(s + shard, len(texts))
        if f.exists() and len(np.load(f, mmap_mode="r")) == end - s:
            continue
        if f.exists():  # written by the old code, where the last batch ran past the shard end
            log(f"  {f.name} has the wrong number of rows, encoding it again")
        # batches never cross the shard end, so shard i always holds rows [i * shard, (i + 1) * shard)
        embs = [encode_fn(texts[i:min(i + batch, end)]) for i in range(s, end, batch)]
        np.save(str(f) + ".tmp.npy", np.concatenate(embs).astype(np.float16))
        os.replace(str(f) + ".tmp.npy", f)
        log(f"  encoded {prefix} shard {s // shard} ({end:,}/{len(texts):,})")
    out = np.concatenate([np.load(f, mmap_mode="r") for f in files]) if files else np.zeros((0, 1), np.float16)
    assert len(out) == len(texts), (len(out), len(texts))
    return out


@torch.no_grad()
def dense_topk(q, d, k, dev, q_chunk=4096, d_chunk=500000):
    """Exact inner-product top-k of every query row against all doc rows, on the GPU in chunks.
    q, d: float16 arrays (normalized). Returns (idx, scores) int64 / float32 numpy (n_q, k)."""
    nq = len(q)
    best_s = torch.full((nq, k), -float("inf"), device=dev)
    best_i = torch.full((nq, k), -1, dtype=torch.long, device=dev)
    dt = torch.float16 if dev.type == "cuda" else torch.float32
    Q = torch.from_numpy(np.ascontiguousarray(q)).to(dev, dt)
    for ds in range(0, len(d), d_chunk):
        D = torch.from_numpy(np.ascontiguousarray(d[ds:ds + d_chunk])).to(dev, dt)
        for qs in range(0, nq, q_chunk):
            s = (Q[qs:qs + q_chunk] @ D.T).float()
            kk = min(k, s.shape[1])
            v, i = s.topk(kk, dim=1)
            cat_s = torch.cat([best_s[qs:qs + q_chunk], v], 1)
            cat_i = torch.cat([best_i[qs:qs + q_chunk], i + ds], 1)
            top = cat_s.topk(k, dim=1)
            best_s[qs:qs + q_chunk] = top.values
            best_i[qs:qs + q_chunk] = cat_i.gather(1, top.indices)
        del D
    return best_i.cpu().numpy(), best_s.cpu().numpy()


def search_by_country(queries, corpus, q_emb, d_emb, k, out_dir, topk_fn, emb_dir=None):
    """Runs topk_fn(q_rows, d_rows) per country (same-country candidates only), caching each country's
    result as a parquet so a crash doesn't redo finished countries."""
    from .data import topk_frame
    parts = []
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for country, qg in queries.groupby("country"):
        f = Path(out_dir) / f"search_{country}.parquet"
        stale = emb_dir is not None and f.exists() and any(
            e.stat().st_mtime > f.stat().st_mtime for e in Path(emb_dir).glob("*.npy"))
        if f.exists() and not stale:
            parts.append(pd.read_parquet(f))
            continue
        di = np.nonzero((corpus.country == country).to_numpy())[0]
        qi = qg.index.to_numpy()
        log(f"{country}: searching {len(qi):,} queries in {len(di):,} records")
        idx, sc = topk_fn(qi, di)
        idx = np.where(idx >= 0, di[np.clip(idx, 0, None)], -1)
        res = topk_frame(qg.entity_id.to_numpy(), corpus.entity_id.to_numpy(), idx, sc)
        res.to_parquet(f, index=False)
        parts.append(res)
    return pd.concat(parts, ignore_index=True)


def write_meta(out_dir, args, extra=None):
    meta = {k: v for k, v in vars(args).items()}
    meta.update(extra or {})
    (Path(out_dir) / "args.json").write_text(json.dumps(meta, indent=2, default=str))
