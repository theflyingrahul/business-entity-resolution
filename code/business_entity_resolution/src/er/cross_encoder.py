"""Cross-encoder: a text model that reads both records of a pair together and scores the match.

Its score becomes one more feature for the LightGBM matcher (see er/cascade.py), computed only for the pairs
the first LightGBM is unsure about.

Two backends, same interface (fit / score / save / load):
- "hf":   a pretrained multilingual transformer from Hugging Face (default microsoft/mdeberta-v3-base, MIT;
          xlm-roberta-base is MIT too). Needs a GPU for a useful amount of data and the weights downloaded.
- "char": a small character-level transformer trained from scratch (no download, runs on CPU). Much weaker
          than a pretrained model; it exists to test the plumbing and give a lower bound on the lift.

Records are written as text like "name | address". Indian-script names go in both as written and as the
anyascii version, so the model can learn the script-to-latin link. During training, one side of some pairs is
changed in ways that shouldn't change the answer (word order, spaces removed, legal words dropped, house number
cut short), following the Ditto and Indian-names papers in research/er_state_of_the_art.md.
"""

import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np

LEGAL = {"inc", "corp", "ltd", "pvt", "co", "llc", "llp", "lp", "plc", "pllc", "pc", "pa", "sarl", "sas", "sa",
         "eurl", "cie", "and", "the", "services", "group", "company"}
TEXT_COLS = ["business_name", "is_indic", "name_norm", "addr_norm", "hnum"]


# ---------------------------------------------------------------- text

def record_text(df):
    """df with TEXT_COLS -> list of 'name | address' strings."""
    out = []
    for raw, indic, name, addr in zip(df.business_name, df.is_indic, df.name_norm, df.addr_norm):
        if indic:
            name = f"{raw.strip()} ; {name}"
        out.append(f"{name} | {addr}")
    return out


def augment(text, rng):
    """One label-preserving change to a 'name | address' string."""
    name, _, addr = text.partition(" | ")
    raw, sep, norm = name.rpartition(" ; ")  # indic: keep the raw part, change the latin part
    toks = norm.split()
    kind = rng.randrange(5)
    if kind == 0 and len(toks) > 1:
        rng.shuffle(toks)
    elif kind == 1 and len(toks) > 1:
        toks = ["".join(toks)]
    elif kind == 2:
        kept = [t for t in toks if t not in LEGAL]
        toks = kept or toks
    elif kind == 3:
        a = addr.split()
        for i, t in enumerate(a):
            if t.isdigit() and len(t) >= 3:
                a[i] = t[:-1]
                break
        addr = " ".join(a)
    elif kind == 4:
        a = addr.split()
        if len(a) > 2:
            rng.shuffle(a)
        addr = " ".join(a)
    norm = " ".join(toks)
    return f"{raw}{sep}{norm} | {addr}"


def augment_pairs(a, b, rng, p=0.3):
    """Augments one side of a fraction p of the pairs, and swaps sides of another fraction p."""
    a, b = list(a), list(b)
    for i in range(len(a)):
        if rng.random() < p:
            b[i] = augment(b[i], rng)
        if rng.random() < p:
            a[i], b[i] = b[i], a[i]
    return a, b


# ---------------------------------------------------------------- common

def _torch():
    import torch
    return torch


def _device(torch):
    return "cuda" if torch.cuda.is_available() else "cpu"


def _log(msg):
    print(f"[ce {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _batches(n, size, shuffle, rng=None):
    idx = list(range(n))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, n, size):
        yield idx[i:i + size]


class _Base:
    def fit(self, a, b, y, epochs=1, batch=256, lr=1e-3, aug_p=0.3, seed=0, a_val=None, b_val=None, y_val=None,
            ckpt=None, ckpt_every=2000):
        """ckpt: file for a checkpoint saved every ckpt_every steps. If it exists, training resumes from it
        (same seed and data give the same batches, so the skipped steps are replayed without computing)."""
        torch = _torch()
        torch.manual_seed(seed)
        rng = random.Random(seed)
        model = self.model
        model.train()
        steps = epochs * math.ceil(len(y) / batch)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        warm = max(1, steps // 20)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
        start = 0
        if ckpt and Path(ckpt).is_file():
            st = torch.load(ckpt, map_location=_device(torch), weights_only=False)
            if all(torch.isfinite(v).all() for v in st["model"].values() if v.is_floating_point()):
                model.load_state_dict(st["model"])
                opt.load_state_dict(st["opt"])
                sched.load_state_dict(st["sched"])
                start = st["step"]
                _log(f"resuming from step {start}/{steps}")
            else:
                _log("checkpoint has NaN weights (from a broken run), starting training from scratch")
        loss_fn = torch.nn.BCEWithLogitsLoss()
        y = np.asarray(y, dtype=np.float32)
        step, t0, skipped = 0, time.time(), 0
        for ep in range(epochs):
            aa, bb = augment_pairs(a, b, rng, aug_p)
            run = None
            for idx in _batches(len(y), batch, True, rng):
                step += 1
                if step <= start:
                    continue
                with self._autocast():
                    logit = self._forward([aa[i] for i in idx], [bb[i] for i in idx])
                loss = loss_fn(logit.float(), torch.from_numpy(y[idx]).to(logit.device))
                opt.zero_grad(set_to_none=True)
                bad = not torch.isfinite(loss)
                if not bad:
                    loss.backward()
                    bad = not torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                if bad:
                    # an inf/NaN loss or gradient would turn every weight into NaN: skip this batch instead
                    skipped += 1
                    opt.zero_grad(set_to_none=True)
                    if skipped > max(10, 0.05 * (step - start)):
                        weights_ok = all(torch.isfinite(p).all() for p in model.parameters())
                        raise RuntimeError(
                            f"{skipped} of {step - start} steps had an inf/NaN loss or gradient (last loss {loss.item()}, "
                            f"weights {'all finite' if weights_ok else 'contain NaN'}, dtype "
                            f"{next(model.parameters()).dtype}); stopping before the weights are saved")
                    continue
                opt.step()
                sched.step()
                if step == start + 1:
                    _log(f"first step: loss {loss.item():.4f}, weights finite after update: "
                         f"{all(torch.isfinite(p).all() for p in model.parameters())}")
                run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
                if step % 200 == 0 or step == steps:
                    done = step - start
                    eta = (time.time() - t0) / done * (steps - step)
                    _log(f"epoch {ep + 1} step {step}/{steps} loss {run:.4f} ({time.time() - t0:.0f}s, ~{eta / 60:.0f} min left)"
                         + (f", {skipped} steps skipped (inf/NaN)" if skipped else ""))
                if ckpt and (step % ckpt_every == 0 or step == steps):
                    Path(ckpt).parent.mkdir(parents=True, exist_ok=True)
                    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                                "step": step}, str(ckpt) + ".tmp")
                    Path(str(ckpt) + ".tmp").replace(ckpt)
            if y_val is not None and step > start:
                s = self.score(a_val, b_val)
                model.train()
                self.val_auc = _auc(np.asarray(y_val), s)
                _log(f"epoch {ep + 1}: val AUC {self.val_auc:.4f}")
        model.eval()
        return self

    def score(self, a, b, batch=512):
        """Logits (float32). Sorted by length so batches waste little padding."""
        torch = _torch()
        self.model.eval()
        order = np.argsort([len(x) + len(y) for x, y in zip(a, b)])
        out = np.empty(len(a), dtype=np.float32)
        with torch.inference_mode(), self._autocast():
            for i in range(0, len(order), batch):
                idx = order[i:i + batch]
                out[idx] = self._forward([a[j] for j in idx], [b[j] for j in idx]).float().cpu().numpy()
        return out

    def _autocast(self):
        torch = _torch()
        # fp32 by default (mDeBERTa gave NaN in bf16 on an RTX 5000 Ada); TF32 matmuls keep it fast.
        # ER_CE_BF16=1 turns bf16 back on. fp16 is never used: it overflows DeBERTa.
        if _device(torch) == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            if os.environ.get("ER_CE_BF16") and torch.cuda.is_bf16_supported():
                return torch.autocast("cuda", dtype=torch.bfloat16)
        return torch.autocast(_device(torch), enabled=False)


def _auc(y, s):
    y = y.astype(bool)
    r = np.argsort(np.argsort(s)) + 1
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


# ---------------------------------------------------------------- char backend

VOCAB = 4096  # 0 pad, then ascii, other scripts hashed into the rest


def _char_ids(s, max_len):
    return [ord(c) if ord(c) < 128 else 128 + ord(c) % (VOCAB - 128) for c in s[:max_len]]


class CharCrossEncoder(_Base):
    backend = "char"

    def __init__(self, dim=128, layers=2, heads=4, max_len=96):
        torch = _torch()
        nn = torch.nn
        self.cfg = {"dim": dim, "layers": layers, "heads": heads, "max_len": max_len}
        self.max_len = max_len

        class Net(nn.Module):
            # each side: chars -> conv with stride 2 (char n-grams, half the length), then one transformer
            # over [cls] a [sep] b so every part of a can attend to every part of b
            def __init__(self):
                super().__init__()
                self.tok = nn.Embedding(VOCAB, dim, padding_idx=0)
                self.conv = nn.Sequential(nn.Conv1d(dim, dim, 5, padding=2), nn.GELU(),
                                          nn.Conv1d(dim, dim, 3, stride=2, padding=1), nn.GELU())
                self.cls = nn.Parameter(torch.zeros(1, 1, dim))
                self.pos = nn.Embedding(max_len // 2 + 2, dim)
                self.seg = nn.Embedding(2, dim)
                layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, 0.1, batch_first=True, norm_first=True)
                self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
                self.head = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 1))

            def side(self, ids, seg):
                x = self.conv(self.tok(ids).transpose(1, 2)).transpose(1, 2)
                mask = ids[:, ::2] != 0
                pos = torch.arange(x.shape[1], device=ids.device)
                return x + self.pos(pos)[None] + self.seg.weight[seg], mask

            def forward(self, ia, ib):
                xa, ma = self.side(ia, 0)
                xb, mb = self.side(ib, 1)
                cls = self.cls.expand(len(ia), 1, -1)
                x = torch.cat([cls, xa, xb], 1)
                mask = torch.cat([torch.ones(len(ia), 1, dtype=torch.bool, device=ia.device), ma, mb], 1)
                x = self.enc(x, src_key_padding_mask=~mask)
                m = mask.unsqueeze(-1).float()
                mean = (x * m).sum(1) / m.sum(1)
                return self.head(torch.cat([x[:, 0], mean], -1)).squeeze(-1)

        self.model = Net().to(_device(torch))

    def _ids(self, texts):
        torch = _torch()
        seqs = [_char_ids(t, self.max_len) or [VOCAB - 1] for t in texts]
        n = max(map(len, seqs))
        ids = torch.zeros(len(seqs), n + n % 2, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
        return ids.to(_device(torch))

    def _forward(self, a, b):
        return self.model(self._ids(a), self._ids(b))

    def save(self, folder):
        torch = _torch()
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), folder / "char_model.pt")
        (folder / "ce.json").write_text(json.dumps({"backend": "char", **self.cfg}, indent=2))

    @classmethod
    def _load(cls, folder, cfg):
        torch = _torch()
        ce = cls(**{k: cfg[k] for k in ("dim", "layers", "heads", "max_len")})
        ce.model.load_state_dict(torch.load(Path(folder) / "char_model.pt", map_location=_device(torch)))
        ce.model.eval()
        return ce


# ---------------------------------------------------------------- hugging face backend

def _raw_state_dict(name):
    """The checkpoint's tensors as stored, from a local folder or the Hugging Face cache."""
    import torch
    folder = Path(name)
    for fname in ("model.safetensors", "pytorch_model.bin"):
        if folder.is_dir():
            path = folder / fname
            if not path.is_file():
                continue
        else:
            from huggingface_hub import hf_hub_download
            try:
                path = hf_hub_download(name, fname)
            except Exception:
                continue
        if fname.endswith(".safetensors"):
            from safetensors.torch import load_file
            return load_file(str(path))
        return torch.load(path, map_location="cpu", weights_only=True)
    return {}


def _fix_word_embeddings(model, name):
    """microsoft/mdeberta-v3-base stores its word embeddings as '...word_embeddings._weight'. Recent transformers
    versions don't load that key, so the embeddings are left random or uninitialised and the loss goes NaN.
    Copy them in by hand. Returns True if it had to."""
    torch = _torch()
    state = _raw_state_dict(name)
    key = next((k for k in state if k.endswith("word_embeddings._weight")), None)
    if key is None:
        return False
    emb = model.get_input_embeddings().weight
    with torch.no_grad():
        emb.copy_(state[key].to(emb.dtype))
    _log(f"loaded word embeddings from '{key}' by hand (transformers skips that key)")
    return True


def _check_finite(model, what):
    torch = _torch()
    bad = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
    if bad:
        raise RuntimeError(f"{what}: {len(bad)} weight tensors have NaN/inf, e.g. {bad[:3]}")


# Qwen3-Reranker is a causal LM, not a classifier: its model card scores a pair by the next-token logits of "yes" vs
# "no" after a fixed chat prompt, with left padding. Loading it as a sequence classifier would throw away that
# trained judgement and put a random head on top, so it gets this path instead (the "lm" mode of HFCrossEncoder).
RERANK_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
                 "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
RERANK_TASK = ("Given a business listing (name | address), judge whether the Document is a listing of the same real-world "
               "business at the same place as the Query")


def _is_reranker(name):
    return "reranker" in str(name).lower()


class HFCrossEncoder(_Base):
    backend = "hf"

    def __init__(self, name="microsoft/mdeberta-v3-base", max_len=128, tokenizer=None, model=None, lm=None):
        from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
        torch = _torch()
        self.name, self.max_len = name, max_len
        self.lm = _is_reranker(name) if lm is None else lm
        self.tok = tokenizer or AutoTokenizer.from_pretrained(name, **({"padding_side": "left"} if self.lm else {}))
        if model is None:
            if self.lm:
                model = AutoModelForCausalLM.from_pretrained(name)
            else:
                model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=1)
                _fix_word_embeddings(model, name)
            # training needs fp32 master weights: AdamW on fp16/bf16 weights turns them into NaN after one step
            model = model.float()
            _check_finite(model, f"weights of {name} after loading")
            _log(f"loaded {name}{' as a yes/no reranker' if self.lm else ''}: "
                 f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M params, "
                 f"embedding std {model.get_input_embeddings().weight.std().item():.4f}")
        # decoder models have no pad token by default
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if getattr(model.config, "pad_token_id", None) is None:
            model.config.pad_token_id = self.tok.pad_token_id
        if self.lm:
            self.tok.padding_side = "left"  # the score is read at the last position, so every row must end there
            self.yes_no = [self.tok.convert_tokens_to_ids("yes"), self.tok.convert_tokens_to_ids("no")]
            self.prefix = self.tok.encode(RERANK_PREFIX, add_special_tokens=False)
            self.suffix = self.tok.encode(RERANK_SUFFIX, add_special_tokens=False)
        self.model = model.to(_device(torch))

    def _forward(self, a, b):
        torch = _torch()
        if self.lm:
            return self._forward_lm(a, b)
        enc = self.tok(a, b, truncation=True, max_length=self.max_len, padding=True, return_tensors="pt")
        enc = {k: v.to(_device(torch)) for k, v in enc.items()}
        return self.model(**enc).logits.squeeze(-1)

    def _forward_lm(self, a, b):
        """Model card format; the logit is logit(yes) - logit(no), so sigmoid(logit) is the card's P(yes) and
        BCE on it fine-tunes exactly that. Only the two needed rows of the LM head are computed (the full
        150k-word vocabulary for every position would not fit in memory for a batch)."""
        torch = _torch()
        body = [f"<Instruct>: {RERANK_TASK}\n<Query>: {x}\n<Document>: {y}" for x, y in zip(a, b)]
        room = self.max_len - len(self.prefix) - len(self.suffix)
        ids = self.tok(body, padding=False, truncation="longest_first", max_length=room,
                       add_special_tokens=False, return_attention_mask=False)["input_ids"]
        enc = self.tok.pad({"input_ids": [self.prefix + x + self.suffix for x in ids]}, padding=True,
                           return_tensors="pt")
        enc = {k: v.to(_device(torch)) for k, v in enc.items()}
        h = self.model.model(**enc).last_hidden_state[:, -1]
        w = self.model.get_output_embeddings().weight[self.yes_no]
        yes_no = h @ w.t().to(h.dtype)
        return yes_no[:, 0] - yes_no[:, 1]

    def _autocast(self):
        torch = _torch()
        # Qwen trains fine in bf16 (the fp32 master weights stay fp32); ER_CE_FP32=1 turns it off
        if self.lm and _device(torch) == "cuda" and torch.cuda.is_bf16_supported() and not os.environ.get("ER_CE_FP32"):
            torch.backends.cuda.matmul.allow_tf32 = True
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return super()._autocast()

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(folder / "hf")
        self.tok.save_pretrained(folder / "hf")
        (folder / "ce.json").write_text(json.dumps({"backend": "hf", "base": self.name, "max_len": self.max_len,
                                                    "lm": self.lm}, indent=2))

    @classmethod
    def _load(cls, folder, cfg):
        ce = cls(str(Path(folder) / "hf"), cfg["max_len"], lm=cfg.get("lm", False))
        ce.name = cfg["base"]
        ce.model.eval()
        return ce


def make(backend, **kw):
    return {"char": CharCrossEncoder, "hf": HFCrossEncoder}[backend](**kw)


def load(folder):
    cfg = json.loads((Path(folder) / "ce.json").read_text())
    return {"char": CharCrossEncoder, "hf": HFCrossEncoder}[cfg["backend"]]._load(folder, cfg)
