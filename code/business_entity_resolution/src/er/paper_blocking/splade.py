"""SPLADE (Formal et al. 2022): learned sparse retrieval (GPU to train and encode, CPU to search).

Each record becomes a sparse vector over the PLM vocabulary: w_t = max over tokens of log(1 + relu(MLM
logit of t)). Trained with in-batch-negative contrastive loss + FLOPS regularisation (keeps vectors sparse).
Search is the same sparse top-k as bm25.py, with the learned weights.

The paper fine-tunes naver/splade-cocondenser-ensembledistil, which is CC-BY-NC-SA, so here the recipe is
trained from an Apache/MIT MLM instead (default distilbert-base-multilingual-cased, Apache 2.0; the paper's
SPLADE is DistilBERT-based too).

    python -m er.paper_blocking.splade
    python -m er.paper_blocking.splade --train-countries US
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from .data import common_args, evaluate_and_save, load_corpus, load_inputs, log, serialize, topk_frame
from .sparse import search
from .torch_common import (add_torch_args, check_loss, amp_dtype, aug_ditto, device, epoch_batches, load_backbone, load_ckpt,
                           load_tokenizer, optimizer, run_dir, save_ckpt, seed_all, to_dev, tokenize, training_texts,
                           write_meta)


class Splade(torch.nn.Module):
    def __init__(self, mlm):
        super().__init__()
        self.mlm = mlm

    def forward(self, batch):
        logits = self.mlm(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        # max over tokens of log(1 + relu(x)) = log(1 + relu(max over tokens of x)), since both are
        # increasing. Taking the max first never builds a float32 (batch, tokens, vocab) tensor.
        pad = (batch["attention_mask"] == 0).unsqueeze(-1)
        m = logits.masked_fill(pad, torch.finfo(logits.dtype).min).amax(1)
        return torch.log1p(torch.relu(m.float()))


def flops(x):
    return (x.abs().mean(0) ** 2).sum()


def train(args, corpus, out):
    final = out / "model_final.pt"
    tok = load_tokenizer(args.base, out, serialize(corpus.sample(n=min(50000, len(corpus)), random_state=0)))
    model = Splade(load_backbone(args.base, tok, mlm=True))
    dev = device()
    if final.exists():
        model.load_state_dict(torch.load(final, map_location="cpu", weights_only=False))
        return model.to(dev).eval(), tok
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
    log(f"training splade: {total:,} steps of {args.batch}, starting at {step}")
    plan, cur = None, -1
    while step < total:
        e = step // per_epoch
        if e != cur:
            plan, cur = epoch_batches(len(left), args.batch, args.seed + e), e
        b = plan[step % per_epoch]
        r = np.random.default_rng(args.seed * 1_000_003 + step)
        q = [aug_ditto(left[i], r) if is_self[i] else left[i] for i in b]
        d = [aug_ditto(right[i], r) if is_self[i] else right[i] for i in b]
        neg = [pool[i] for i in r.integers(0, len(pool), len(b))]
        # FLOPS weights grow quadratically over the first third of training (as in SPLADE)
        ramp = min(1.0, (step / max(1, total / 3)) ** 2)
        with torch.autocast(dev.type, dtype=amp_dtype(), enabled=amp_dtype() is not None):
            eq = model(to_dev(tokenize(tok, q, args.max_len), dev))
            ed = model(to_dev(tokenize(tok, d + neg, args.max_len), dev))
            loss = F.cross_entropy(eq @ ed.T, torch.arange(len(eq), device=dev))
            loss = loss + ramp * (args.lambda_q * flops(eq) + args.lambda_d * flops(ed))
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
            log(f"step {step}/{total} loss {loss.item():.4f} nnz/q {(eq > 0).sum(1).float().mean().item():.0f}")
        if step % args.save_every == 0 or step == total:
            save_ckpt(ckpt, model, opt, sched, step)
    torch.save(model.state_dict(), final)
    return model.eval(), tok


@torch.no_grad()
def encode_sparse(model, tok, texts, args, dev, out_dir, prefix, top_terms):
    """Sparse vectors (top `top_terms` weights per record) as CSR, one .npz per shard (resumable)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mats = []
    for s in range(0, len(texts), args.shard):
        f = out_dir / f"{prefix}_{s // args.shard:05d}.npz"
        end = min(s + args.shard, len(texts))
        if f.exists() and sp.load_npz(f).shape[0] != end - s:  # old code let the last batch run past the shard end
            log(f"  {f.name} has the wrong number of rows, encoding it again")
            f.unlink()
        if not f.exists():
            rows = []
            for i in range(s, end, args.encode_batch):
                with torch.autocast(dev.type, dtype=amp_dtype(), enabled=amp_dtype() is not None):
                    w = model(to_dev(tokenize(tok, texts[i:min(i + args.encode_batch, end)], args.max_len), dev)).float()
                v, j = w.topk(min(top_terms, w.shape[1]), dim=1)
                v, j = v.cpu().numpy(), j.cpu().numpy()
                r = np.repeat(np.arange(len(v)), v.shape[1])
                m = sp.csr_matrix((v.ravel(), (r, j.ravel())), shape=(len(v), w.shape[1]), dtype=np.float32)
                m.eliminate_zeros()
                rows.append(m)
            tmp = str(f) + ".tmp.npz"
            sp.save_npz(tmp, sp.vstack(rows, format="csr"))
            Path(tmp).replace(f)
            log(f"  encoded {prefix} shard {s // args.shard}")
        mats.append(sp.load_npz(f))
    out = sp.vstack(mats, format="csr")
    assert out.shape[0] == len(texts), (out.shape, len(texts))
    return out


@torch.no_grad()
def exact_topk(W, Q, k, dev, q_chunk=256, d_chunk=2_000_000):
    """Exact sparse dot-product top-k (torch, on the GPU when there is one). W: records x vocab CSR,
    Q: queries x vocab CSR. Records go to the device in chunks of d_chunk, queries as dense blocks."""
    nq = Q.shape[0]
    best_s = torch.full((nq, k), -float("inf"), device=dev)
    best_i = torch.full((nq, k), -1, dtype=torch.long, device=dev)
    for ds in range(0, W.shape[0], d_chunk):
        w = W[ds:ds + d_chunk]
        Wt = torch.sparse_csr_tensor(torch.from_numpy(w.indptr.astype(np.int64)),
                                     torch.from_numpy(w.indices.astype(np.int64)),
                                     torch.from_numpy(w.data.astype(np.float32)), size=w.shape).to(dev)
        for qs in range(0, nq, q_chunk):
            q = torch.from_numpy(Q[qs:qs + q_chunk].toarray().astype(np.float32)).to(dev)
            s = torch.sparse.mm(Wt, q.T.contiguous()).T          # (queries, records)
            v, i = s.topk(min(k, s.shape[1]), dim=1)
            cs = torch.cat([best_s[qs:qs + q_chunk], v], 1)
            ci = torch.cat([best_i[qs:qs + q_chunk], i + ds], 1)
            top = cs.topk(k, dim=1)
            best_s[qs:qs + q_chunk] = top.values
            best_i[qs:qs + q_chunk] = ci.gather(1, top.indices)
        del Wt
    s, i = best_s.cpu().numpy(), best_i.cpu().numpy()
    i[~np.isfinite(s)] = -1
    return i, s


def main():
    ap = common_args(argparse.ArgumentParser())
    add_torch_args(ap, base="distilbert-base-multilingual-cased")
    ap.add_argument("--lambda-q", type=float, default=3e-4)
    ap.add_argument("--lambda-d", type=float, default=1e-4)
    ap.add_argument("--doc-terms", type=int, default=64, help="weights kept per record")
    ap.add_argument("--query-terms", type=int, default=64)
    ap.add_argument("--search", default="exact", choices=["exact", "pruned"],
                    help="exact = torch sparse matmul (GPU); pruned = the CPU rare-terms-first search in sparse.py")
    ap.add_argument("--d-chunk", type=int, default=2000000, help="records per GPU block in exact search")
    ap.add_argument("--max-df", type=int, default=20000, help="pruned search only, see sparse.py")
    ap.add_argument("--pool", type=int, default=200)
    # the MLM head outputs (batch, tokens, vocab) logits: keep encode batches small
    ap.set_defaults(batch=64, encode_batch=128)
    args = ap.parse_args()
    seed_all(args.seed)
    tag = "" if not args.train_countries else "_train" + "-".join(args.train_countries)
    out = run_dir(args, f"splade{tag}")
    write_meta(out, args)
    queries, corpus = load_inputs(args)
    model, tok = train(args, corpus if args.split == "train" else load_corpus("train"), out)
    if args.stage == "train":
        return
    dev = device()
    model.to(dev).eval()
    emb = out / f"emb_{args.split}"
    D = encode_sparse(model, tok, serialize(corpus), args, dev, emb, "corpus", args.doc_terms)
    qtag = f"q_{args.queries}_{args.n_queries}_{args.seed}_{'-'.join(args.countries or ['all'])}"
    Q = encode_sparse(model, tok, serialize(queries), args, dev, emb, qtag, args.query_terms)
    if args.stage == "index":
        return
    del model
    parts = []
    for country, qg in queries.groupby("country"):
        di = np.nonzero((corpus.country == country).to_numpy())[0]
        W = D[di]
        log(f"{country}: searching {len(qg):,} queries in {len(di):,} records ({args.search})")
        if args.search == "exact":
            idx, sc = exact_topk(W, Q[qg.index.to_numpy()], args.k, dev, d_chunk=args.d_chunk)
        else:
            index = SimpleNamespace(W=W, df=np.bincount(W.indices, minlength=W.shape[1]))
            idx, sc = search(index, Q[qg.index.to_numpy()], k=args.k, max_df=args.max_df or None, pool=args.pool)
        idx = np.where(idx >= 0, di[np.clip(idx, 0, None)], -1)
        parts.append(topk_frame(qg.entity_id.to_numpy(), corpus.entity_id.to_numpy(), idx, sc))
    evaluate_and_save(args, out.name if args.split == "train" else f"{out.name}_{args.split}",
                      pd.concat(parts, ignore_index=True), queries)


if __name__ == "__main__":
    main()
