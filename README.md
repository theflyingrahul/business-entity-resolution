# Business entity resolution (Amazon ML Challenge 2026)

Team ASPIRES' pipeline for matching noisy business records across three sources, with no shared identifiers.

| | |
|---|---|
| Records | 12.5M in training, 11.7M in test (US, India, and France, which appears only in test) |
| Candidate search | 17 trillion possible test pairs cut to 67.4M, keeping 99.35% of true pairs (validation) |
| F0.5 (macro) | **0.9889** on validation, **0.98507** on the public leaderboard |

## How it works

1. **Clean** names and addresses: legal words, street types, Indian scripts, house numbers.
2. **Find candidates** with a rule-based key blocker plus two fine-tuned retrievers, SPLADE and multilingual-e5-small, fused by rank.
3. **Score** every pair with a two-stage LightGBM.
4. **Re-read** the uncertain pairs (about 3%) with a fine-tuned mDeBERTa cross-encoder.
5. **Decide**: each record goes to at most one business, above a threshold of 0.85.

The full write-up is in [docs/METHODOLOGY.md](docs/METHODOLOGY.md). Every experiment, including the ones that failed, is in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r code/business_entity_resolution/requirements.txt pytest
pytest -q tests
```

The tests need no data. To run the pipeline, put the challenge files in place ([data/README.md](data/README.md)) and follow [the pipeline README](code/business_entity_resolution/README.md).

## Not included

- **The dataset**, the problem statement and the official validator. They belong to Amazon.
- Trained models, outputs and private job scripts. Some notes in `docs/` mention branches of the private team repo.

## Authors

Vaibhav KE, Shubham Thakur and Pon Rahul Murugaraj. The logs in `docs/` record who did what.

## Licence

[Apache License 2.0](LICENSE). Copyright 2026 Vaibhav KE, Shubham Thakur and Pon Rahul Murugaraj.

The licence covers the code and notes in this repo. It does not cover the challenge data, which belongs to Amazon, or the pretrained models, which have their own licences.
