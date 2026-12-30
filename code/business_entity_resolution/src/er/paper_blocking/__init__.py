"""Blocking methods from Wang & Zhang, "Pre-trained Language Models for Entity Blocking: A Generalization
Study" (NAACL 2024), ported to this challenge.

Separate from er/blocking.py on purpose (a teammate owns that). Everything here writes the same
candidates contract (s1_id, cand_id, block_score) and is scored the same way: recall of true pairs when
each S1 keeps its top k candidates (the paper's recall vs candidate-set-size curve).

CPU:  bm25.py (BM25), sparkly.py (Sparkly, TF-IDF/BM25 top-k with auto-picked fields/analyzers)
GPU:  dense.py (DeepBlocker, Sudowoodo, Contriever recipe), splade.py (SPLADE), colbert.py (ColBERT)

See docs/PAPER_BLOCKING.md for how to run each one.
"""
