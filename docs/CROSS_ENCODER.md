# Cross-encoder score as a matcher feature

A text model reads both records of a pair together ("name | address" on each side) and scores the match.
Its score becomes one more LightGBM feature, and it only runs on the pairs the normal LightGBM is unsure about.
Code: `er/cross_encoder.py` (the model), `er/cascade.py` (train / evaluate / predict). Blocking is untouched.

## How it works

1. **Stage 1**: the normal LightGBM on the normal features, trained on 2 folds of the train S1s, so every train
   pair gets an out-of-fold probability `p1`. Val and test get the average of the 2 fold models.
2. The train S1s are split in two halves. Half **A** trains the cross-encoder and half **B** trains stage 2, so the
   cross-encoder never scores pairs it learned from.
3. **Cross-encoder training**: A's hard pairs (`0.01 <= p1 <= 0.99`) plus 5% of the easy ones, capped at 3M.
   Indian-script names go in both as written and as anyascii (`राम मार्केटिंग ; ram marketing | ...`). One side of
   30% of the pairs gets a change that shouldn't alter the answer: word order shuffled, spaces removed, legal words
   dropped, house number cut short, or address words shuffled. Another 30% have their sides swapped.
4. **Uncertain band**: the cross-encoder runs only where `0.05 <= p1 <= 0.95`. That band is about 4% of pairs on
   the dev candidates, so test inference costs about 1.2M pairs instead of 30M. Pairs outside the band get NaN.
5. **Stage 2**: LightGBM on the normal features + `p1` + `ce_logit`, trained on B, with the threshold tuned on val.
   `train` also fits stage 2 **without** `ce_logit`, so the printed table separates the cross-encoder's gain
   from the gain of stacking alone.

Backends:
- `hf` (default): a pretrained model from Hugging Face. The default is `microsoft/mdeberta-v3-base` (MIT); `xlm-roberta-base`
  is also MIT. Needs a GPU and the weights downloaded. It trains in fp32 with TF32 matmuls (bf16 gave NaN with mDeBERTa); `ER_CE_BF16=1` turns bf16 on.
- `char`: a small character-level transformer trained from scratch (1M params, no download). Much weaker. It exists
  to test the code on CPU and give a lower bound on the gain.

## Running it on a GPU machine

Copy-paste, from the machine with the GPU (reuses an existing venv, installs nothing by itself):

```bash
cd ~ && [ -d amazon-ml-2026-entity-resolution ] || git clone https://github.com/theflyingrahul/amazon-ml-2026-entity-resolution.git
cd ~/amazon-ml-2026-entity-resolution
git fetch origin && git checkout claude/cross-encoder-feature-a7q03k && git pull
source $VENV/bin/activate
nvidia-smi
python scripts/check_gpu_env.py          # lists anything missing, and the pip command for it
python -c "from transformers import AutoTokenizer as T; T.from_pretrained('microsoft/mdeberta-v3-base'); print('download ok')"
nohup bash scripts/run_cross_encoder_gpu.sh > models_run.log 2>&1 &
tail -f models_run.log                   # Ctrl-C stops watching, not the run
```

What `scripts/run_cross_encoder_gpu.sh` does:
1. Checks that the challenge data is in `data/train` (see `data/README.md`).
2. Uses `data/cache/candidates_temp_train.parquet` if it's there. Otherwise it builds the dev copy of the temp
   blocker for 400k train S1s and all 220k val S1s (a few minutes, CPU only).
3. Runs `python -m er.cascade train --backend hf` on 400k train S1s. The cross-encoder trains on 1M pairs for
   1 epoch at batch 64, lr 3e-5, max 96 tokens. That's about 16k steps, and the log shows the time left.
   The first run also normalizes the data, which takes about 5 min.

If it stops, run the same command again: it picks up from the last finished step. The cross-encoder checkpoint is
saved every 2000 steps. The last lines are a short `=== cross-encoder results ===` block, also saved in
`models/ce_mdeberta/results.txt`, to paste back. XLM-R instead: `bash scripts/run_cross_encoder_gpu.sh ce_xlmr
xlm-roberta-base`. Environment knobs: `TRAIN_S1=100000 CE_PAIRS=300000` for a quicker first try. If the first model fails, the script
retries with `FALLBACK` (default `xlm-roberta-base`) as `<name>_fallback_xlm-roberta-base`, reusing features and stage 1;
`FALLBACK=` turns that off.

About the baseline: main's LightGBM scores 0.882 on Vaibhav's own candidates and 0.876 on the shared ones. Stage 1
in the results is that same model on the same candidates as the cross-encoder run, so the fair comparison is stage 1
against stage 2 + cross-encoder in the same table. Log the val numbers in `docs/EXPERIMENTS.md`, not holdout ones.

To predict on test later: `python -m er.cascade predict --cands candidates_temp --name ce_mdeberta`.
It needs test candidates, which only Vaibhav's temp blocker (or the real blocking) makes.

Flags of `er.cascade train`: `--band-lo/--band-hi` (which pairs get scored), `--hard-lo/--hard-hi` (which pairs it
trains on), `--ce-share` (share of train S1s in half A), `--max-len`, `--ckpt-every`.

## Results so far

| run | cross-encoder | AUC on uncertain pairs (cross-encoder / stage 1) | val F0.5 stage 1 | stage 2 no CE | stage 2 + CE |
|---|---|---|---|---|---|
| CPU, dev candidates, 60k train / 40k val S1s | char model from scratch, 50k pairs, 3 epochs | 0.594 / 0.857 | 0.8733 | 0.8729 | 0.8734 |
| RTX 5000 Ada, dev candidates, 400k train / all 220k val S1s | mDeBERTa-v3-base, 307k hard pairs, 1 epoch, fp32/TF32, 18 min | **0.924** / 0.855 | 0.8745 | 0.8742 | **0.8810** |

mDeBERTa by country (val F0.5, stage 1 -> stage 2 + CE): India 0.7742 -> 0.7824, US 0.9419 -> 0.9472. It is 2.9% of
stage 2's gain, third after p1 and both_gap. Caveats: like main, early stopping and the threshold use val, so the
numbers are a little optimistic; holdout not checked yet.

The char model is far too weak to help (+0.0001, which is noise). That's expected for 1M parameters trained from
scratch on 50k pairs. It proves the pipeline runs; it says nothing about mDeBERTa, which starts pretrained on 100
languages and trains on 1M pairs. Stacking alone (stage 2 without the cross-encoder) adds nothing.
