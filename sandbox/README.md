# Redrob Ranker Sandbox

This is the small-sample sandbox entrypoint for Stage 1 metadata and Stage 3 sanity checks. It creates a deterministic 100-candidate JSONL file, runs the same `implementation/run_ranker.py` flow, and writes a validated CSV.

Run locally:

```bash
python3 -m pip install -r sandbox/requirements.txt
python3 sandbox/run_sandbox.py
```

Run in Docker:

```bash
docker build -f sandbox/Dockerfile -t redrob-ranker-sandbox .
docker run --rm redrob-ranker-sandbox
```

The runtime is offline by default through `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `REDROB_DISABLE_TRANSFORMERS=1`.
