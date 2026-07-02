# V16 Implementation

This directory contains the complete Team Daedalus V16 ranking implementation.

## Entry Point

```bash
python3 implementation/run_ranker.py \
  --candidates ./candidates.jsonl \
  --jd ./job_description.md \
  --out ./team_daedalus.csv \
  --config ./implementation/configs/redrob_senior_ai_engineer.yaml \
  --reference-date 2026-07-02
```

## Runtime Dependencies

```bash
python3 -m pip install -r implementation/requirements.txt
```

The submitted V16 runtime is CPU-only and uses only `numpy`, `scikit-learn`, and `PyYAML`.

## Main Components

- `run_ranker.py` - CLI entrypoint.
- `configs/redrob_senior_ai_engineer.yaml` - final V16 role configuration.
- `src/jd_parser.py` - parses the JD plus config into a role specification.
- `src/normalizer.py` - normalizes raw candidate records.
- `src/features.py` - extracts hard-fit, retrieval/search, production, seniority, logistics, and outreach-readiness features.
- `src/semantic.py` - local TF-IDF/token-overlap semantic agreement.
- `src/prototype_reranker.py`, `src/pairwise_reranker.py`, `src/feature_calibrator.py` - shortlist rerankers.
- `src/submission.py` and `src/reasoning.py` - final sorting, CSV writing, and grounded reasoning.

## Tests

```bash
python3 -m unittest discover -s implementation/tests
```

The tests use the small sample under `docs/challenge/sample_candidates.json`; the full challenge pool is only needed for final reproduction.
