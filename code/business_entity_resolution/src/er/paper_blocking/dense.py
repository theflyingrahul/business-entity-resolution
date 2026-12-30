"""Dense bi-encoder blocking methods from the paper (GPU). One embedding per record, exact cosine top-k
within the same country.

  deepblocker  DeepBlocker (Thirumuruganathan et al. 2021), the paper's version: PLM encoder, mean pooling,
               triplet loss, positives = the record with up to 40% of its words deleted, random negatives
  sudowoodo    Sudowoodo (Wang et al. 2022): SimCLR (NT-Xent) + Barlow Twins on a projector head, Ditto
               augmentation operators + embedding cutoff, CLS pooling, batches built from k-means clusters
               so in-batch negatives are hard (the clustering-based negative sampling)
  contriever   Contriever recipe (Izacard et al. 2021): InfoNCE with in-batch negatives + cross-batch
               negatives from a MoCo queue (momentum encoder), independent cropping for positives, mean
               pooling. The facebook/contriever checkpoint is CC-BY-NC, so we train the recipe from an
               MIT/Apache base instead

The paper trains these self-supervised (augmented copies of a record are positives). We have labels, so
by default positives are both (--positives both): true (S1, S2/S3) pairs from train-split S1s plus
augmented self pairs. --positives aug is the paper's setting.

    python -m er.paper_blocking.dense --method sudowoodo                         # train + index + eval
    python -m er.paper_blocking.dense --method sudowoodo --train-countries US    # out-of-distribution check
    python -m er.paper_blocking.dense --method sudowoodo --split test --n-queries 0 --stage search
"""

import argparse
import copy

import numpy as np
import torch
import torch.nn.functional as F

from .data import common_args, evaluate_and_save, load_corpus, load_inputs, log, serialize, set_text_format
from .torch_common import (add_torch_args, check_loss, amp_dtype, aug_delete_words, aug_ditto, crop, dense_topk,
                           device, encode_sharded, epoch_batches, load_backbone, load_ckpt, load_tokenizer, optimizer, run_dir,
                           save_ckpt, search_by_country, seed_all, to_dev, tokenize, write_meta)

POOLING = {"deepblocker": "mean", "sudowoodo": "cls", "contriever": "mean"}


class Encoder(torch.nn.Module):
    def __init__(self, backbone, pooling, proj_dim=0):
        super().__init__()
        self.backbone, self.pooling = backbone, pooling
        h = backbone.config.hidden_size
        # Sudowoodo's projector (only used by the training loss, not for retrieval)
        self.proj = torch.nn.Sequential(torch.nn.Linear(h, proj_dim), torch.nn.BatchNorm1d(proj_dim),
                                        torch.nn.ReLU(), torch.nn.Linear(proj_dim, proj_dim)) if proj_dim else None

    def forward(self, batch, cutoff=0.0):
        if cutoff > 0:
            emb = self.backbone.get_input_embeddings()(batch["input_ids"])
            # token cutoff + feature cutoff (Sudowoodo / Shen et al. 2020)
            tok_keep = (torch.rand(emb.shape[:2], device=emb.device) >= cutoff).unsqueeze(-1)
            feat_keep = (torch.rand(emb.shape[0], 1, emb.shape[2], device=emb.device) >= cutoff)
            out = self.backbone(inputs_embeds=emb * tok_keep * feat_keep, attention_mask=batch["attention_mask"])
        else:
            out = self.backbone(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        h = out.last_hidden_state
        if self.pooling == "cls":
            return h[:, 0]
        m = batch["attention_mask"].unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp(min=1)

    def embed(self, batch):
        return F.normalize(self.forward(batch).float(), dim=-1)


# ---------------------------------------------------------------- losses

def nt_xent(z1, z2, tau):
    z1, z2 = F.normalize(z1.float(), dim=-1), F.normalize(z2.float(), dim=-1)
    z = torch.cat([z1, z2])
    sim = z @ z.T / tau
    sim.fill_diagonal_(-float("inf"))
    n = len(z1)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


def barlow_twins(z1, z2, lambd=5e-3):
    z1, z2 = z1.float(), z2.float()
    z1 = (z1 - z1.mean(0)) / (z1.std(0) + 1e-6)
    z2 = (z2 - z2.mean(0)) / (z2.std(0) + 1e-6)
    c = z1.T @ z2 / len(z1)
    on = (torch.diagonal(c) - 1).pow(2).sum()
    off = (c - torch.diag(torch.diagonal(c))).pow(2).sum()
    return (on + lambd * off) / c.shape[0]


# ---------------------------------------------------------------- training

def cluster_order(model, tok, texts, args, dev, seed):
    """Sudowoodo's clustering-based negatives: k-means on current embeddings, then batches are filled
    cluster by cluster so records in a batch look alike."""
    model.eval()
    with torch.no_grad(), torch.autocast(dev.type, dtype=amp_dtype(), enabled=amp_dtype() is not None):
        embs = torch.cat([model.embed(to_dev(tokenize(tok, texts[i:i + args.encode_batch], args.max_len), dev))
                          for i in range(0, len(texts), args.encode_batch)])
    k = max(2, len(texts) // args.batch)
    g = torch.Generator(device="cpu").manual_seed(seed)
    cent = embs[torch.randperm(len(embs), generator=g)[:k].to(dev)].clone()
    for _ in range(10):
        assign = torch.cat([(embs[i:i + 65536] @ cent.T).argmax(1) for i in range(0, len(embs), 65536)])
        for c in range(k):
            m = assign == c
            if m.any():
                cent[c] = F.normalize(embs[m].mean(0), dim=0)
    assign = assign.cpu().numpy()
    rng = np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(np.nonzero(assign == c)[0]) for c in rng.permutation(k)])
    model.train()
    return order


def train(args, corpus, out):
    from .torch_common import training_texts
    final = out / "model_final.pt"
    tok = load_tokenizer(args.base, out, serialize(corpus.sample(n=min(50000, len(corpus)), random_state=0)))
    backbone = load_backbone(args.base, tok)
    model = Encoder(backbone, POOLING[args.method], proj_dim=args.proj_dim if args.method == "sudowoodo" else 0)
    dev = device()
    if final.exists():
        model.load_state_dict(torch.load(final, map_location="cpu", weights_only=False))
        return model.to(dev).eval(), tok
    model.to(dev).train()

    if args.epochs <= 0:  # zero-shot: use the base model as it is
        torch.save(model.state_dict(), final)
        return model.eval(), tok
    left, right, pool = training_texts(args, corpus)
    n_self = len(pool) if args.positives in ("aug", "both") else 0
    is_self = np.zeros(len(left), bool)
    if n_self:
        is_self[len(left) - n_self:] = True

    per_epoch = len(left) // args.batch
    total = int(per_epoch * args.epochs)
    opt, sched = optimizer(model, args, total)
    ckpt = out / "ckpt.pt"
    step, _ = load_ckpt(ckpt, model, opt, sched)

    queue = None
    if args.method == "contriever":
        key_model = copy.deepcopy(model).eval()
        for p in key_model.parameters():
            p.requires_grad = False
        queue = F.normalize(torch.randn(args.queue, model.backbone.config.hidden_size, device=dev), dim=-1)
        qptr = 0

    scaler = torch.amp.GradScaler(enabled=amp_dtype() == torch.float16)
    log(f"training {args.method}: {total:,} steps of {args.batch}, starting at {step}")
    cur_epoch, plan = -1, None
    while step < total:
        e = step // per_epoch
        if e != cur_epoch:
            order = None
            if args.method == "sudowoodo" and args.cluster_negatives:
                log(f"clustering {len(left):,} records for hard negatives (epoch {e})")
                order = cluster_order(model, tok, left, args, dev, args.seed + e)
            plan, cur_epoch = epoch_batches(len(left), args.batch, args.seed + e, order), e
        b = plan[step % per_epoch]
        r = np.random.default_rng(args.seed * 1_000_003 + step)
        L = [left[i] for i in b]
        R = [right[i] for i in b]
        with torch.autocast(dev.type, dtype=amp_dtype(), enabled=amp_dtype() is not None):
            if args.method == "deepblocker":
                a = [aug_delete_words(x, r) if s else x for x, s in zip(L, is_self[b])]
                p = [aug_delete_words(x, r) for x in R]
                n = [pool[i] for i in r.integers(0, len(pool), len(b))]
                ea, ep, en = (model.embed(to_dev(tokenize(tok, t, args.max_len), dev)) for t in (a, p, n))
                loss = F.relu((1 - (ea * ep).sum(-1)) - (1 - (ea * en).sum(-1)) + args.margin).mean()
            elif args.method == "sudowoodo":
                v1 = [aug_ditto(x, r) for x in L]
                v2 = [aug_ditto(x, r) for x in R]
                h1 = model(to_dev(tokenize(tok, v1, args.max_len), dev), cutoff=args.cutoff)
                h2 = model(to_dev(tokenize(tok, v2, args.max_len), dev), cutoff=args.cutoff)
                z1, z2 = model.proj(h1.float()), model.proj(h2.float())
                loss = (1 - args.bt_weight) * nt_xent(z1, z2, args.tau) + args.bt_weight * barlow_twins(z1, z2)
            else:  # contriever
                qs = [crop(x, r) if s else x for x, s in zip(L, is_self[b])]
                ks = [crop(x, r) for x in R]
                eq = model.embed(to_dev(tokenize(tok, qs, args.max_len), dev))
                with torch.no_grad():
                    ek = key_model.embed(to_dev(tokenize(tok, ks, args.max_len), dev))
                logits = torch.cat([eq @ ek.T, eq @ queue.T], 1) / args.tau
                loss = F.cross_entropy(logits, torch.arange(len(eq), device=dev))
        check_loss(loss, step)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if queue is not None:
            with torch.no_grad():
                for pk, pq in zip(key_model.parameters(), model.parameters()):
                    pk.mul_(args.momentum).add_(pq.detach(), alpha=1 - args.momentum)
                n = len(ek)
                idx = (torch.arange(n, device=dev) + qptr) % len(queue)
                queue[idx] = ek.float()
                qptr = (qptr + n) % len(queue)
        step += 1
        if step % 50 == 0:
            log(f"step {step}/{total} loss {loss.item():.4f}")
        if step % args.save_every == 0 or step == total:
            save_ckpt(ckpt, model, opt, sched, step)
    torch.save(model.state_dict(), final)
    return model.eval(), tok


def main():
    ap = common_args(argparse.ArgumentParser())
    add_torch_args(ap)
    ap.add_argument("--method", required=True, choices=list(POOLING))
    ap.add_argument("--margin", type=float, default=0.5, help="deepblocker triplet margin (cosine distance)")
    ap.add_argument("--tau", type=float, default=None, help="temperature (sudowoodo 0.07, contriever 0.05)")
    ap.add_argument("--proj-dim", type=int, default=768, help="sudowoodo projector size")
    ap.add_argument("--bt-weight", type=float, default=0.5, help="sudowoodo: weight of Barlow Twins vs SimCLR")
    ap.add_argument("--cutoff", type=float, default=0.05, help="sudowoodo embedding cutoff rate")
    ap.add_argument("--no-cluster-negatives", dest="cluster_negatives", action="store_false")
    ap.add_argument("--queue", type=int, default=16384, help="contriever MoCo queue size")
    ap.add_argument("--momentum", type=float, default=0.999)
    ap.add_argument("--text-format", default="auto", choices=["auto", "cols", "plain"],
                    help="auto = plain 'name, address' for e5 models, the paper's [COL]/[VAL] otherwise")
    ap.add_argument("--text-prefix", default=None, help="text put before every record (e5 default 'query: ')")
    args = ap.parse_args()
    args.tau = args.tau or (0.07 if args.method == "sudowoodo" else 0.05)
    if args.text_format == "auto":
        args.text_format = "plain" if "e5" in args.base.lower() else "cols"
    if args.text_prefix is None:
        args.text_prefix = "query: " if "e5" in args.base.lower() else ""  # e5: "query: " on both sides for symmetric matching
    set_text_format(args.text_format, args.text_prefix)
    seed_all(args.seed)
    tag = "" if not args.train_countries else "_train" + "-".join(args.train_countries)
    out = run_dir(args, f"{args.method}{tag}")
    write_meta(out, args)

    queries, corpus = load_inputs(args)
    train_corpus = corpus if args.split == "train" else load_corpus("train")
    model, tok = train(args, train_corpus, out)
    if args.stage == "train":
        return
    del train_corpus
    dev = device()
    model.to(dev).eval()

    def enc(texts):
        with torch.autocast(dev.type, dtype=amp_dtype(), enabled=amp_dtype() is not None):
            return model.embed(to_dev(tokenize(tok, texts, args.max_len), dev)).float().cpu().numpy()

    emb_dir = out / f"emb_{args.split}"
    d_emb = encode_sharded(serialize(corpus), enc, emb_dir, "corpus", args.shard, args.encode_batch)
    qtag = f"q_{args.queries}_{args.n_queries}_{args.seed}_{'-'.join(args.countries or ['all'])}"
    q_emb = encode_sharded(serialize(queries), enc, emb_dir, qtag, args.shard, args.encode_batch)
    if args.stage == "index":
        return
    cands = search_by_country(queries, corpus, q_emb, d_emb, args.k, emb_dir.parent / f"search_{args.split}_{qtag}",
                              lambda qi, di: dense_topk(q_emb[qi], d_emb[di], args.k, dev), emb_dir=emb_dir)
    evaluate_and_save(args, out.name if args.split == "train" else f"{out.name}_{args.split}", cands, queries)


if __name__ == "__main__":
    main()
