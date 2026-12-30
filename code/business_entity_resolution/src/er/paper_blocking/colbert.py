"""ColBERT (Khattab & Zaharia 2020): late interaction (GPU). Every token gets a 128-d vector, score =
sum over query tokens of the best-matching record token (MaxSim). Trained with triplets + in-batch
negatives, like the paper. Starts from colbert-ir/colbertv2.0 (MIT).

Search is exact MaxSim with no compression (the paper disabled compression). Storing token vectors for 10M
records would take ~60 GB, so records are encoded on the fly in blocks and scored against every query,
keeping a running top k. The running state is saved every --save-every-blocks blocks, so a crash resumes
from there. Queries are processed in groups of --query-group (all fit on the GPU); each group re-reads the
corpus, so a full test run (1.7M S1s) takes several passes.

    python -m er.paper_blocking.colbert
    python -m er.paper_blocking.colbert --train-countries US
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import common_args, evaluate_and_save, load_corpus, load_inputs, log, serialize, topk_frame
from .torch_common import (add_torch_args, check_loss, amp_dtype, aug_ditto, device, epoch_batches, load_backbone, load_ckpt,
                           load_tokenizer, optimizer, run_dir, save_ckpt, seed_all, training_texts, write_meta)


class ColBERT(torch.nn.Module):
    def __init__(self, backbone, dim):
        super().__init__()
        self.backbone = backbone
        self.linear = torch.nn.Linear(backbone.config.hidden_size, dim, bias=False)

    def forward(self, ids, mask):
        h = self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
        return F.normalize(self.linear(h).float(), dim=-1)


def load_colbert_linear(model, base):
    """colbertv2.0 ships its 768->128 projection next to the BERT weights; use it if we can find it."""
    try:
        from huggingface_hub import hf_hub_download
        for fname in ("model.safetensors", "pytorch_model.bin"):
            try:
                p = Path(base) / fname if Path(base).exists() else Path(hf_hub_download(base, fname))
            except Exception:
                continue
            if not p.exists():
                continue
            if fname.endswith(".safetensors"):
                from safetensors.torch import load_file
                st = load_file(str(p))
            else:
                st = torch.load(p, map_location="cpu", weights_only=True)
            w = next((v for k, v in st.items() if k.endswith("linear.weight")), None)
            if w is not None and tuple(w.shape) == tuple(model.linear.weight.shape):
                model.linear.weight.data.copy_(w)
                log(f"loaded ColBERT projection from {base}/{fname}")
                return
    except Exception as e:  # noqa: BLE001
        log(f"could not load ColBERT projection ({e})")
    log("ColBERT projection starts random")


class Tok:
    """ColBERT tokenisation: [CLS] marker text..., queries padded to a fixed length with [MASK]
    (query augmentation), records padded to the longest in the batch."""

    def __init__(self, tok, q_len, d_len):
        self.tok, self.q_len, self.d_len = tok, q_len, d_len
        vocab = tok.get_vocab()
        if "[unused0]" in vocab:
            self.q_id, self.d_id = vocab["[unused0]"], vocab["[unused1]"]
        else:
            tok.add_special_tokens({"additional_special_tokens": ["[Q]", "[D]"]})
            self.q_id, self.d_id = tok.convert_tokens_to_ids("[Q]"), tok.convert_tokens_to_ids("[D]")

    def _enc(self, texts, n, marker, pad_to_max):
        t = self.tok(list(texts), truncation=True, max_length=n - 1,
                     padding="max_length" if pad_to_max else True, return_tensors="pt")
        ids, mask = t["input_ids"], t["attention_mask"]
        m = torch.full((len(ids), 1), marker, dtype=ids.dtype)
        return torch.cat([ids[:, :1], m, ids[:, 1:]], 1), torch.cat([mask[:, :1], torch.ones_like(m), mask[:, 1:]], 1)

    def queries(self, texts):
        ids, mask = self._enc(texts, self.q_len, self.q_id, True)
        ids[mask == 0] = self.tok.mask_token_id
        return ids, mask  # every query position (incl. [MASK]) takes part in MaxSim

    def docs(self, texts):
        return self._enc(texts, self.d_len, self.d_id, False)


def maxsim(q, d, dmask):
    """q (Bq, Lq, D), d (Bd, Ld, D), dmask (Bd, Ld) -> (Bq, Bd)."""
    s = torch.einsum("qid,bjd->qbij", q, d)
    s = s.masked_fill(~dmask.bool()[None, :, None, :], -1e4)
    return s.max(-1).values.sum(-1)


def train(args, corpus, out):
    final = out / "model_final.pt"
    tok = load_tokenizer(args.base, out, serialize(corpus.sample(n=min(50000, len(corpus)), random_state=0)))
    ct = Tok(tok, args.query_len, args.max_len)
    model = ColBERT(load_backbone(args.base, tok), args.dim)
    if len(tok) > model.backbone.get_input_embeddings().num_embeddings:
        model.backbone.resize_token_embeddings(len(tok))
    dev = device()
    if final.exists():
        model.load_state_dict(torch.load(final, map_location="cpu", weights_only=False))
        return model.to(dev).eval(), ct
    if args.base != "tiny":
        load_colbert_linear(model, args.base)
    model.to(dev).train()
    left, right, pool = training_texts(args, corpus)
    n_self = len(pool) if args.positives in ("aug", "both") else 0
    is_self = np.zeros(len(left), bool)
    is_self[len(left) - n_self:] = n_self > 0
    per_epoch = len(left) // args.batch
    total = int(per_epoch * args.epochs)
    opt, sched = optimizer(model, args, total)
    ckpt = out / "ckpt.pt"
    step, _ = load_ckpt(ckpt, model, opt, sched)
    scaler = torch.amp.GradScaler(enabled=amp_dtype() == torch.float16)
    log(f"training colbert: {total:,} steps of {args.batch}, starting at {step}")
    plan, cur = None, -1
    while step < total:
        e = step // per_epoch
        if e != cur:
            plan, cur = epoch_batches(len(left), args.batch, args.seed + e), e
        b = plan[step % per_epoch]
        r = np.random.default_rng(args.seed * 1_000_003 + step)
        q = [aug_ditto(left[i], r) if is_self[i] else left[i] for i in b]
        d = [aug_ditto(right[i], r) if is_self[i] else right[i] for i in b]
        d += [pool[i] for i in r.integers(0, len(pool), len(b))]   # one random negative per query (triplets)
        with torch.autocast(dev.type, dtype=amp_dtype(), enabled=amp_dtype() is not None):
            qi, qm = ct.queries(q)
            di, dm = ct.docs(d)
            eq = model(qi.to(dev), qm.to(dev))
            ed = model(di.to(dev), dm.to(dev))
            loss = F.cross_entropy(maxsim(eq, ed, dm.to(dev)), torch.arange(len(q), device=dev))
        check_loss(loss, step)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        if step % 50 == 0:
            log(f"step {step}/{total} loss {loss.item():.4f}")
        if step % args.save_every == 0 or step == total:
            save_ckpt(ckpt, model, opt, sched, step)
    torch.save(model.state_dict(), final)
    return model.eval(), ct


@torch.no_grad()
def stream_search(model, ct, q_texts, d_texts, args, dev, state_file):
    """Exact MaxSim top-k of q_texts against d_texts, encoding records block by block."""
    ac = dict(device_type=dev.type, dtype=amp_dtype(), enabled=amp_dtype() is not None)
    Q = []
    for i in range(0, len(q_texts), args.encode_batch):
        ids, mask = ct.queries(q_texts[i:i + args.encode_batch])
        with torch.autocast(**ac):
            Q.append(model(ids.to(dev), mask.to(dev)).half())
    Q = torch.cat(Q)
    k = args.k
    start, best_s, best_i = 0, torch.full((len(Q), k), -float("inf"), device=dev), \
        torch.full((len(Q), k), -1, dtype=torch.long, device=dev)
    if Path(state_file).exists():
        st = torch.load(state_file, map_location=dev, weights_only=False)
        start, best_s, best_i = st["next"], st["s"], st["i"]
        log(f"  resuming at record {start:,}")
    nb = 0
    dt = torch.float16 if dev.type == "cuda" else torch.float32
    for ds in range(start, len(d_texts), args.doc_block):
        ids, mask = ct.docs(d_texts[ds:ds + args.doc_block])
        with torch.autocast(**ac):
            D = model(ids.to(dev), mask.to(dev)).to(dt)
        dm = mask.to(dev)
        for qs in range(0, len(Q), args.q_chunk):
            s = maxsim(Q[qs:qs + args.q_chunk].to(dt), D, dm).float()
            v, i = s.topk(min(k, s.shape[1]), dim=1)
            cs = torch.cat([best_s[qs:qs + args.q_chunk], v], 1)
            ci = torch.cat([best_i[qs:qs + args.q_chunk], i + ds], 1)
            top = cs.topk(k, dim=1)
            best_s[qs:qs + args.q_chunk] = top.values
            best_i[qs:qs + args.q_chunk] = ci.gather(1, top.indices)
        nb += 1
        if nb % args.save_every_blocks == 0:
            tmp = str(state_file) + ".tmp"
            torch.save({"next": ds + args.doc_block, "s": best_s, "i": best_i}, tmp)
            Path(tmp).replace(state_file)
            log(f"  {min(ds + args.doc_block, len(d_texts)):,}/{len(d_texts):,} records scored")
    return best_i.cpu().numpy(), best_s.cpu().numpy()


def main():
    ap = common_args(argparse.ArgumentParser())
    add_torch_args(ap, base="colbert-ir/colbertv2.0")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--query-len", type=int, default=32)
    ap.add_argument("--doc-block", type=int, default=2048, help="records encoded + scored at a time")
    ap.add_argument("--q-chunk", type=int, default=128, help="queries per MaxSim call (lower if out of memory)")
    ap.add_argument("--query-group", type=int, default=200000, help="queries kept on the GPU per corpus pass")
    ap.add_argument("--save-every-blocks", type=int, default=100)
    ap.set_defaults(batch=64, lr=1e-5)
    args = ap.parse_args()
    seed_all(args.seed)
    tag = "" if not args.train_countries else "_train" + "-".join(args.train_countries)
    out = run_dir(args, f"colbert{tag}")
    write_meta(out, args)
    queries, corpus = load_inputs(args)
    model, ct = train(args, corpus if args.split == "train" else load_corpus("train"), out)
    if args.stage in ("train", "index"):
        return
    dev = device()
    model.to(dev).eval()
    qtag = f"q_{args.queries}_{args.n_queries}_{args.seed}_{'-'.join(args.countries or ['all'])}"
    sdir = out / f"search_{args.split}_{qtag}"
    sdir.mkdir(parents=True, exist_ok=True)
    parts = []
    d_all = serialize(corpus)
    for country, qg in queries.groupby("country"):
        di = np.nonzero((corpus.country == country).to_numpy())[0]
        d_texts = [d_all[i] for i in di]
        q_texts = serialize(qg)
        for g, gs in enumerate(range(0, len(qg), args.query_group)):
            f = sdir / f"{country}_{g:03d}.parquet"
            if not f.exists():
                log(f"{country} group {g}: {min(args.query_group, len(qg) - gs):,} queries vs {len(di):,} records")
                idx, sc = stream_search(model, ct, q_texts[gs:gs + args.query_group], d_texts, args, dev,
                                        sdir / f"{country}_{g:03d}.state.pt")
                idx = np.where(idx >= 0, di[np.clip(idx, 0, None)], -1)
                topk_frame(qg.entity_id.to_numpy()[gs:gs + args.query_group], corpus.entity_id.to_numpy(), idx, sc
                           ).to_parquet(f, index=False)
            parts.append(pd.read_parquet(f))
    evaluate_and_save(args, out.name if args.split == "train" else f"{out.name}_{args.split}",
                      pd.concat(parts, ignore_index=True), queries)


if __name__ == "__main__":
    main()
