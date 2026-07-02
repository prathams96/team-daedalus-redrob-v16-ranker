# Team Daedalus Redrob V16 Ranker

Final submission repository for Team Daedalus in the India Runs / Redrob Intelligent Candidate Discovery & Ranking Challenge.

V16 is a deterministic CPU-only ranking pipeline for the released Senior AI Engineer job description. It uses structured candidate parsing, role-specific feature scoring, local lexical agreement, lightweight rerankers, and grounded reasoning generation.

## Submitted Files

- `team_daedalus.csv` - final top-100 ranking CSV for portal upload.
- `submission_metadata.yaml` - public-safe metadata mirroring the portal fields.
- `implementation/` - complete source code used to produce the CSV.
- `sandbox/` - small-sample runnable sandbox for demo/review.
- `colab/redrob_ranker_colab_sandbox.ipynb` - Colab-ready sandbox notebook.
- `docs/challenge/` - reference copies of the challenge schema/spec/sample records.

The full `candidates.jsonl` pool is not committed because it is a large challenge artifact. Place the released `candidates.jsonl` file at the repository root before running the full reproduction command.

## Reproduce The Submission

Install the minimal runtime dependencies:

```bash
python3 -m pip install -r implementation/requirements.txt
```

Run the exact ranking command:

```bash
python3 implementation/run_ranker.py \
  --candidates ./candidates.jsonl \
  --jd ./job_description.md \
  --out ./team_daedalus.csv \
  --config ./implementation/configs/redrob_senior_ai_engineer.yaml \
  --reference-date 2026-07-02
```

Validate the generated CSV:

```bash
python3 validate_submission.py team_daedalus.csv
```

This command was tested on a local Apple Silicon macOS machine (M4 Air) with 16 GB RAM and completed the full 100k-candidate run in about 2 minutes 44 seconds.

## Method Summary

The pipeline has three stages:

1. Parse the JD and V16 config into a role specification.
2. Normalize each candidate and compute hard-fit, retrieval/search evidence, production ML delivery, seniority, title, logistics, and outreach-readiness features.
3. Rerank the shortlist with local lexical/structured agreement signals, pseudo-label prototype scoring, pairwise preference scoring, and feature calibration, then emit grounded 1-2 sentence reasoning.

All scoring runs locally on CPU. The semantic layer is TF-IDF/token-overlap based, so Stage 3 reproduction is straightforward.

## Sandbox

Run the small-sample sandbox locally:

```bash
python3 -m pip install -r sandbox/requirements.txt
python3 sandbox/run_sandbox.py
```

Run the Docker sandbox:

```bash
docker build -f sandbox/Dockerfile -t redrob-ranker-sandbox .
docker run --rm redrob-ranker-sandbox
```

## Colab Demo

[Open in Google Colab](https://colab.research.google.com/drive/1NryAC990ZWUe1A4XgPFkAZ-t30wYcp0Z?usp=sharing). The notebook clones this public repo directly, installs the minimal CPU-only dependencies, runs the small-sample sandbox, validates the CSV, and downloads the output. No zip upload is required.
