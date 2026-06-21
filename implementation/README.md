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
- `src/`: reusable ranking pipeline modules
- `configs/redrob_senior_ai_engineer.yaml`: role-specific override config
- `tests/test_pipeline.py`: unit and CLI smoke tests

## Notes

- The pipeline expects JSONL candidate input, not a JSON array.
- The checked-in config is tuned for the Redrob Senior AI Engineer role, while the code structure is reusable for later role generalization.
