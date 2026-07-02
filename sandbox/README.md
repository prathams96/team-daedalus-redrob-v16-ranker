# Team Daedalus V16 Sandbox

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

The sandbox uses the same CPU-only ranker entrypoint as the full submission, but on a generated 100-candidate sample.
