# Blocking methods from Wang & Zhang (NAACL 2024)

"Pre-trained Language Models for Entity Blocking: A Generalization Study" compares 7 blocking methods by
recall at a fixed number of candidates per record. Code: `code/business_entity_resolution/src/er/paper_blocking/`.
It is separate from `er/blocking.py`, and every method writes the shared candidates format
(`s1_id, cand_id, block_score`).

A teammate smoke-tested all 7 against a ~100K-record subsample (1% of the corpus). SPLADE, BM25,
Contriever and ColBERT came out on top, so those four come first. Sparkly, Sudowoodo and DeepBlocker are
implemented (`sparkly.py`, `dense.py --method sudowoodo|deepblocker`), but we are not running them for now.

## How we score

- Queries: a fixed sample of 20k **val** S1s (`er/split.py`, seed 0): 8,088 India, 11,912 US, 69,186 true pairs
- Corpus: **every** train S2/S3 record of the same country (6.2M US, 4.1M India), the same setup as test.
  The 100K subsample makes recall look much higher (BM25 at 50 gets 98.2% there and 94.2% here)
- Metric: share of true pairs found when each S1 keeps its top k candidates (`R@k`). Our budget is 16 to 20

```bash
cd code/business_entity_resolution/src
# score any candidates file on the same sample
python -m er.paper_blocking.data ../../../data/cache/candidates_temp_train.parquet temp_blocker
```

## Results (20k val S1s, full corpus)

| method | where | R@5 | R@10 | R@16 | R@20 | R@50 | India R@16 | US R@16 |
|---|---|---|---|---|---|---|---|---|
| current temp blocker | - | 62.6 | 71.8 | 75.7 | 77.1 | 80.5 | 63.5 | 84.1 |
| BM25 (name + address) | CPU, ~3 min | 84.8 | 92.3 | 93.1 | 93.4 | 94.2 | 88.8 | 96.1 |
| SPLADE (fine-tuned, exact search) | GPU, GPU server | 88.0 | 97.0 | 98.0 | **98.4** | 99.1 | 96.7 | 98.9 |
| multilingual-e5-small, zero-shot | GPU, GPU server | 85.7 | 93.9 | 94.7 | 95.0 | 96.0 | 90.6 | 97.5 |
| multilingual-e5-small, fine-tuned (Contriever recipe) | GPU, GPU server | 90.0 | 97.9 | 98.5 | 98.7 | 99.1 | 97.8 | 99.0 |
| **SPLADE + e5 fine-tuned, fused (chosen)** | - | 90.0 | 98.4 | 99.1 | **99.2** | - | 98.6 | 99.4 |
| SPLADE + BM25 (w 0.3) fused | - | 88.6 | 97.3 | 98.3 | 98.5 | - | 97.2 | 99.1 |
| Contriever recipe | GPU | | | | | | | |
| ColBERT | GPU | | | | | | | |

(Vaibhav's local blocker v2 gets 91.5% at 20 and 93.5% at 36.8 per S1, measured on all train S1s.)

A teammate's full-scale run (all 110k val S1s, all 10.3M records, K=50 each) got: BM25 95.4%, word
TF-IDF name+address 96.0%, zero-shot multilingual-e5-small 96.1%, char-3 TF-IDF 94.2%, and a union of
exact keys + BM25 + char-3 + dense at ~155 candidates per S1 98.3%. Our work aims at the same recall with
16-20 candidates.

**SPLADE is the best blocker**: 98.4% at 20 per S1 (a colleague's separate SPLADE: 97.4% at 20, 98.4% at
50). Two things were needed: the corpus encoding bug fix (shards were misaligned) and exact search
(`--search exact`, torch sparse matmul on the GPU). The CPU rare-terms-first search from `sparse.py` gave
77% because SPLADE's terms are mostly common word pieces. Compared with the CPU fusion, SPLADE at 20 lifts empty
candidate addresses 62 to 87%, short addresses 63 to 89%, Indian-script names 80 to 94% and missing house
numbers 79 to 93%. What's left is names with no word in common (95%) and India (97.3% vs US 99.1%).

### Getting more into 20 candidates (fusion, `fuse.py`)

Reciprocal rank fusion of several blockers, cut at K per S1 (score = sum of w / (60 + rank)).

| candidates (20k val S1s) | R@5 | R@10 | R@16 | R@20 | India R@20 | US R@20 |
|---|---|---|---|---|---|---|
| BM25 name + address | 84.8 | 92.3 | 93.1 | 93.4 | 89.3 | 96.2 |
| BM25 + exact keys (temp blocker), fused | 82.2 | 92.4 | 94.4 | 94.9 | 91.6 | 97.2 |
| BM25 with name skeleton for India + exact keys, fused | 82.0 | 92.5 | 94.6 | **95.2** | 92.3 | 97.2 |

Things that did not help at K=20: name-only BM25 (word or char-3) as extra fused lists (94.0-94.5).
Name-only lists fill the 20 slots with same-name records elsewhere. The name skeleton hurts the US
(96.1 to 94.8 at 16), so it is used for India only.

**Name skeleton** (`data.skeleton`): each name word's consonant skeleton (ph to f, ch to k, j to g, vowels
dropped, doubles merged). Indian-script names come out of `anyascii` as rough transliterations, and the
skeleton lines them up with S1's English names: `shakti urban products` / `skti arbn prodkts` both become
`skt rbn prdkts`. BM25 on full text + skeleton raises India R@16 from 88.8 to 91.3.

### Edge cases (`edge_cases.py`)

Recall at 20 per case from Rahul's Stage-1 checklist (69,186 true pairs of the 20k val S1s). "Share of
misses" is the part of the fused list's misses that falls in that case (cases overlap).

| case | pairs | temp blocker | BM25 | BM25 + keys fused | share of misses |
|---|---|---|---|---|---|
| all | 69,186 | 77.1 | 93.4 | 94.9 | 100 |
| 20 candidate address < half the S1 address words | 5,652 | 53.7 | 50.6 | 64.7 | 57 |
| 11 no core-name word in common | 9,471 | 51.9 | 84.6 | 86.1 | 37 |
| 24 house number missing on candidate | 6,641 | 60.5 | 73.3 | 81.7 | 34 |
| 17/19 candidate name in Indian script | 5,011 | 32.1 | 77.9 | 78.0 | 31 |
| 08 candidate address empty | 3,001 | 64.4 | 48.4 | 68.3 | 27 |
| 24 house number differs | 9,362 | 52.1 | 91.4 | 92.1 | 21 |
| 25 common S1 name (100-999 records) | 7,064 | 58.4 | 90.2 | 90.8 | 18 |
| 05 S1 matches in S3 only | 3,046 | 76.9 | 92.8 | 94.6 | 5 |
| 32 pair is S3 / S2 | 35,844 / 33,342 | 75.4 / 79.0 | 92.9 / 94.0 | 94.5 / 95.4 | 56 / 44 |
| 33 India / US | 28,079 / 41,107 | 64.8 / 85.6 | 89.3 / 96.2 | 91.6 / 97.2 | 67 / 33 |

1,140 of the 20k S1s (5.7%) have no true match (case 1, nothing to recall). Cases 7 (empty name) and 9
(empty country) have under 100 pairs. Cases 10, 12, 15, 16, 18 and 21 are removed by normalization, so
they can't be told apart afterwards. France (33) has no labels; the `--train-countries US` options stand
in for it. No val labels are used for training or tuning (34): trainable methods use train-split S1s,
and Sparkly selection uses train-split S1s.

Where recall goes: short or empty candidate addresses (BM25 ranks records that share the address above
the name-only true match), Indian-script names (fixed in part by the skeleton), and missing house numbers.

## CPU: BM25

```bash
python -m er.paper_blocking.bm25                                   # 20k val sample
python -m er.paper_blocking.bm25 --queries all --n-queries 0 --k 20 --name bm25_train_all_k20   # all train S1s
python -m er.paper_blocking.bm25 --split test --n-queries 0 --k 20 --name bm25_test_k20         # test
```

This is the same scoring as rank-bm25 (Lucene idf, k1=1.2, b=0.75), done with sparse matrices so it
scales. To keep it fast, only terms in 20,000 records or fewer are used to find a pool of 200 records per
query. The common terms (state codes, "st"...) are then added to those records' scores. See
`sparse.py`. Exact search on the full corpus ran out of memory here (16 GB).

## GPU: SPLADE, Contriever, ColBERT (run on GPU server)

The checkpoints the paper used for Contriever (`facebook/contriever`, CC-BY-NC) and SPLADE
(`naver/splade-cocondenser-ensembledistil`, CC-BY-NC-SA) don't meet the MIT/Apache rule, so we train
the same recipes from allowed bases:

| method | base (licence) | what it trains |
|---|---|---|
| SPLADE | `distilbert-base-multilingual-cased` (Apache 2.0) | sparse term weights, in-batch negatives + FLOPS regularisation |
| Contriever | `xlm-roberta-base` (MIT) | mean-pooled embeddings, InfoNCE with in-batch + MoCo-queue negatives, independent cropping |
| ColBERT | `colbert-ir/colbertv2.0` (MIT) | 128-d token vectors, MaxSim, triplets + in-batch negatives, exact search (no compression) |

Positives are true (S1, S2/S3) pairs from **train-split** S1s plus augmented copies of records
(`--positives both`). `--positives aug` is the paper's self-supervised setting. Validation S1s are never
used for training.

Every stage can be resumed. Training checkpoints every 500 steps, encoding writes one file per shard,
and search saves each country (ColBERT saves every 100 blocks). If something stops, run the same command
again. Outputs go to `output/paper_blocking/<run>/` (`recall.csv`, `candidates.parquet`).

```bash
cd <repo> && git fetch origin claude/project-thread-4pcyfk && git checkout claude/project-thread-4pcyfk && git pull
source $VENV/bin/activate
nohup bash scripts/run_paper_blocking_gpu.sh > paper_blocking.log 2>&1 &    # bm25, e5 (zero-shot, fine-tuned), splade, contriever, colbert
tail -f paper_blocking.log
```

The script checks that `data/train` is there, lists any missing
packages (install with the `pip install ...` line it prints), then runs each method one after another and
prints a summary to paste back (also saved in `output/paper_blocking/results.txt`). You can pass a single
method: `bash scripts/run_paper_blocking_gpu.sh splade`. The same thing by hand:

```bash
cd code/business_entity_resolution/src
python -m er.paper_blocking.splade --name splade
python -m er.paper_blocking.dense --method contriever --name contriever
python -m er.paper_blocking.colbert --name colbert
python -m er.paper_blocking.splade --train-countries US     # optional: the paper's out-of-distribution test
```

The runs share one GPU, so run them one at a time unless it has room. If a run stops with "loss is nan", run it again with `ER_FP32=1` in front (fp32 + TF32; the cross-encoder needed this). If memory runs out: `--batch 32`
(training), `--encode-batch 256`, and for ColBERT `--q-chunk 64 --doc-block 1024`.

Rough cost: training uses 200k train S1s plus 200k augmented records for 1 epoch (~3-6k steps).
Encoding 10.3M records takes most of the time. ColBERT scores every query against every record:
about 5e16 FLOPs for the 20k sample.

When a run finishes, send back `output/paper_blocking/<run>/recall.csv`. To make candidates for the
matcher, add `--queries all --n-queries 0 --k 20 --stage search`, and for test also `--split test`.
This reuses the trained model.

CPU smoke test with a tiny random model (checks that the pipeline runs; the scores mean nothing):

```bash
python -m er.paper_blocking.splade --base tiny --n-queries 300 --corpus-sample 3000 --train-s1 2000 \
    --aug-records 2000 --batch 16 --shard 5000 --name smoke_splade
```
