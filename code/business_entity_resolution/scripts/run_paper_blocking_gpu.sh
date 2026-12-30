#!/usr/bin/env bash
# Blocking methods from Wang & Zhang (NAACL 2024) on a GPU machine: SPLADE, Contriever, ColBERT, plus BM25 (CPU)
# as the reference. Each is scored on the same 20k val S1s against the full train corpus (docs/PAPER_BLOCKING.md).
# Safe to run again after a crash or Ctrl-C: data, training checkpoints, encoded shards and search results
# are reused.
#
#   bash scripts/run_paper_blocking_gpu.sh                 # bm25, splade, contriever, colbert, one after another
#   bash scripts/run_paper_blocking_gpu.sh splade          # just one (bm25 / e5_zeroshot / e5_ft / splade / contriever / colbert)
#
# The summary to paste back is printed at the end and saved in output/paper_blocking/results.txt.
set -euo pipefail
METHODS=${1:-"bm25 e5_zeroshot e5_ft splade contriever colbert"}
cd "$(dirname "$0")/../../.."  # the root that has code/ and data/
mkdir -p logs output/paper_blocking

# 1. data: not in this repo, see data/README.md
if [ ! -f data/train/train_ground_truth.tsv ] || [ ! -f data/train/train_source3.tsv ]; then
  echo "put the challenge data in data/train first (see data/README.md)"; exit 1
fi

# 2. packages: say what's missing instead of failing halfway
python - <<'PY'
import importlib, sys
need = {"torch": "torch", "transformers": "transformers", "tokenizers": "tokenizers", "safetensors": "safetensors",
        "huggingface_hub": "huggingface_hub", "scipy": "scipy", "sklearn": "scikit-learn", "pandas": "pandas",
        "pyarrow": "pyarrow", "anyascii": "anyascii", "rapidfuzz": "rapidfuzz"}
missing = []
for mod, pkg in need.items():
    try:
        importlib.import_module(mod)
    except Exception:
        missing.append(pkg)
if missing:
    sys.exit("missing packages, install with:\n  pip install " + " ".join(missing))
import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
PY

# 3. one method at a time (they share the GPU)
run() {  # log-name module args...
  local name=$1; shift
  echo "=== $name ($(date +%T)) ==="
  (cd code/business_entity_resolution/src && python -m "$@") 2>&1 | tee -a "logs/paper_$name.log"
}
for m in $METHODS; do
  case $m in
    bm25)       run bm25 er.paper_blocking.bm25 --name bm25_full ;;
    splade)     run splade er.paper_blocking.splade --name splade ;;
    contriever) run contriever er.paper_blocking.dense --method contriever --name contriever ;;
    colbert)    run colbert er.paper_blocking.colbert --name colbert ;;
    # multilingual-e5-small (MIT): the teammate's best single method at K=50, as it is and fine-tuned
    e5_zeroshot) run e5_zeroshot er.paper_blocking.dense --method contriever --base intfloat/multilingual-e5-small \
                   --epochs 0 --name e5_zeroshot ;;
    e5_ft)      run e5_ft er.paper_blocking.dense --method contriever --base intfloat/multilingual-e5-small \
                   --lr 5e-5 --name e5_ft ;;
    *) echo "unknown method $m"; exit 1 ;;
  esac
done

# 4. summary to paste back
python - <<'PY' | tee output/paper_blocking/results.txt
from pathlib import Path
import pandas as pd
rows = []
for name in ["bm25_full", "e5_zeroshot", "e5_ft", "splade", "contriever", "colbert"]:
    f = Path("output/paper_blocking") / name / "recall.csv"
    if not f.exists():
        continue
    t = pd.read_csv(f).set_index("country")
    rows.append({"method": name, **{f"R@{k}": t.loc["all", f"R@{k}"] for k in (5, 16, 20, 50)},
                 **{f"India R@{k}": t.loc["India", f"R@{k}"] for k in (16, 20, 50)},
                 "US R@16": t.loc["US", "R@16"]})
print("paper blocking, 20k val S1s vs full train corpus (current temp blocker: R@16 75.7, R@20 77.1, R@50 80.5)")
print(pd.DataFrame(rows).to_string(index=False) if rows else "no finished runs yet")
PY
