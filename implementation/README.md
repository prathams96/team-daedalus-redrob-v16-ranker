# V1 AI Engineer Ranker

This folder contains the V1 implementation of a configurable candidate ranker for the Redrob AI Engineer challenge.

## Entry point

```bash
python implementation/run_ranker.py \
  --candidates candidates.jsonl \
  --jd job_description.md \
  --out team_xxx.csv \
  --config implementation/configs/redrob_senior_ai_engineer.yaml
```

If you want the full local semantic backend enabled, run with the local virtualenv and model cache:

```bash
implementation/.venv/bin/python implementation/run_ranker.py \
  --candidates candidates.jsonl \
  --jd job_description.md \
  --out team_xxx.csv \
  --config implementation/configs/redrob_senior_ai_engineer.yaml \
  --model-cache-dir implementation/.model_cache
```

## Main pieces

- `run_ranker.py`: CLI entrypoint
- `evaluate_roles.py`: offline multi-role evaluation harness
- `src/`: reusable ranking pipeline modules
- `configs/redrob_senior_ai_engineer.yaml`: role-specific override config
- `role_packs/`: adjacent role archetypes for offline generalization checks
- `tests/test_pipeline.py`: unit and CLI smoke tests

## Multi-role evaluation

Use the offline evaluator to run the current stack across multiple role packs and inspect proxy fit metrics:

```bash
implementation/.venv/bin/python implementation/evaluate_roles.py \
  --candidates candidates.jsonl \
  --roles-dir implementation/role_packs \
  --model-cache-dir implementation/.model_cache \
  --out /tmp/role_eval.json
```

Optional:
- `--role recommendation_ml_engineer`
- `--role search_relevance_engineer`
- `--top-k 20`
- `--shortlist-k 1000`
- `--disable-aux-rerankers`

## v15 triage experiments

Compare the full v14 stack against an ablation that disables the pseudo-label prototype, pairwise, and feature-calibrator rerankers:

```bash
implementation/.venv/bin/python implementation/compare_reranker_ablation.py \
  --candidates candidates.jsonl \
  --jd job_description.md \
  --config implementation/configs/redrob_senior_ai_engineer.yaml \
  --model-cache-dir implementation/.model_cache \
  --out /tmp/aux_ablation_report.json
```

Export a validation-only 200-candidate anchor set for manual labeling:

```bash
implementation/.venv/bin/python implementation/anchor_set.py export \
  --candidates candidates.jsonl \
  --jd job_description.md \
  --config implementation/configs/redrob_senior_ai_engineer.yaml \
  --model-cache-dir implementation/.model_cache \
  --out /tmp/anchor_review.csv \
  --labels-out /tmp/anchor_labels.csv
```

After filling the labels CSV with `Strong Fit`, `Borderline`, `Clear No`, or `Honeypot/Trap`, evaluate a ranked output:

```bash
implementation/.venv/bin/python implementation/anchor_set.py evaluate \
  --ranked team_xxx.csv \
  --labels /tmp/anchor_labels.csv \
  --out /tmp/anchor_metrics.json
```

## Notes

- The pipeline expects JSONL candidate input, not a JSON array.
- The checked-in config is tuned for the Redrob Senior AI Engineer role, while the code structure is reusable for later role generalization.
