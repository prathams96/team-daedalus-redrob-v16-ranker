# Team Daedalus Redrob V16 Ranker

This repository contains Team Daedalus's V16 submission package for the India Runs / Redrob Intelligent Candidate Discovery & Ranking Challenge.

The submitted system is a deterministic, CPU-only candidate ranker for the released Senior AI Engineer job description. It does not call hosted LLMs, embedding APIs, or any network service during ranking.

The final CSV included for portal upload is:

```text
team_daedalus.csv
```

Implementation details live under [implementation/README.md](implementation/README.md).

## Submission Reproduction

The Stage 3 reproduction command is intentionally a single explicit command. It expects the released `candidates.jsonl` file at the repository root, runs locally on CPU, and disables transformer model discovery so the result does not depend on network access or hidden local model caches:

```bash
REDROB_DISABLE_TRANSFORMERS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 implementation/run_ranker.py --candidates ./candidates.jsonl --jd ./job_description.md --out ./team_daedalus.csv --config ./implementation/configs/redrob_senior_ai_engineer.yaml --reference-date 2026-07-02
```

Install dependencies before running the full ranker:

```bash
python3 -m pip install -r implementation/requirements.txt
```

Validate the generated CSV before upload:

```bash
python3 validate_submission.py team_daedalus.csv
```

The full released candidate pool is intentionally not committed because it is a large challenge artifact. Place `candidates.jsonl` in the repository root before running the reproduction command.

## Sandbox

The small-sample sandbox lives in [sandbox/](sandbox/). It creates a deterministic 100-candidate JSONL sample and calls the same `implementation/run_ranker.py` flow:

```bash
python3 -m pip install -r sandbox/requirements.txt
python3 sandbox/run_sandbox.py
```

Docker sandbox recipe:

```bash
docker build -f sandbox/Dockerfile -t redrob-ranker-sandbox .
docker run --rm redrob-ranker-sandbox
```

## Colab Sandbox

A Google Colab-ready notebook is included at [colab/redrob_ranker_colab_sandbox.ipynb](colab/redrob_ranker_colab_sandbox.ipynb). It clones this public repo directly, installs the minimal CPU-only dependencies, runs the small-sample sandbox, validates the CSV, and downloads the output. No zip upload is required.

The Docker recipe is the public sandbox/demo path for this repository. The public metadata file uses privacy-safe contact placeholders; provide the real contact details directly in the Redrob portal.

 

# **What's in this bundle**

| File | What it is |
| :---- | :---- |
| candidates.jsonl.gz | The 100,000-candidate pool you'll rank. Gzipped JSONL (\~52 MB compressed, \~465 MB uncompressed). |
| sample\_candidates.json | First 50 candidates as pretty-printed JSON. Use this to inspect the schema quickly. |
| job\_description.md | The job description you're ranking candidates against. **Read it carefully — including the section at the end specifically for hackathon participants.** |
| submission\_spec.md | **Read this in full before starting.** Submission format, rules, compute constraints, evaluation stages. |
| submission\_metadata\_template.yaml | Template for the metadata you'll provide alongside your submission. |
| candidate\_schema.json | JSON Schema describing every field in a candidate record. |
| redrob\_signals\_doc.md | Reference for the 23 behavioral signals in each candidate's redrob\_signals object. |
| sample\_submission.csv | A format reference. **Not a high-quality ranking** — just an example of the CSV structure your submission should match. |
| validate\_submission.py | Format validator. Run this on your submission before uploading. |

 

# **Getting started**

## **1\. Read the docs (\~30 minutes)**

In this order:

1\.   	job\_description.md — understand what role you're ranking candidates for  
2\.   	submission\_spec.md — understand the rules and evaluation pipeline  
3\.   	redrob\_signals\_doc.md — understand the trap candidates and signal envelopes  
4\.   	candidate\_schema.json — understand the candidate data structure  
5\.   	Open sample\_candidates.json and skim a few candidates to see what real data looks like

## **2\. Unpack the candidate pool**

gunzip \-k candidates.jsonl.gz   \# \-k keeps the .gz; you get both files  
  wc \-l candidates.jsonl  	    	\# should print 100000

Or load the gzipped file directly in Python:

import gzip, json  
  with gzip.open("candidates.jsonl.gz", "rt") as f:  
   	candidates \= \[json.loads(line) for line in f if line.strip()\]  
  print(len(candidates))  \# 100000

## **3\. Build your ranker**

Your job: produce a CSV with the **top 100 candidates** for the JD, ranked best-fit first, with a 1-2 sentence reasoning for each.

The format is described in submission\_spec.md Section 2-3. The compute constraints are in Section 3 (5 min, 16 GB, CPU only, no network during ranking).

## **4\. Validate before submitting**

This catches format errors before you upload. The validator handles both .jsonl and gzipped .jsonl.gz files.

## **5\. Submit**

Submit via the portal. You'll be asked for:

·     	The CSV file  
·     	All the metadata from submission\_metadata\_template.yaml (team name, GitHub repo, **sandbox link**, AI tools declaration, etc.)  
·     	See submission\_spec.md Section 10 for the full list

Sandbox link is **required** — a working hosted environment (HuggingFace Spaces, Streamlit Cloud, Replit, Colab, Docker, or Binder) where your ranker can be run on a small sample. See Section 10.5 for what counts as a valid sandbox.

# **Key things to know**

·     	**No live leaderboard.** Scores are revealed only after submissions close. There is no feedback during the competition.  
·     	**Three submissions max.** Your last valid submission counts.  
·     	**AI tools are allowed.** Declare them honestly. The evaluation is designed so that AI-assisted work where you did real engineering succeeds, while AI-only submissions fail at Stages 3-5.  
·     	**The dataset contains traps.** Keyword stuffers, plain-language Tier 5s, behavioral twins, and \~80 honeypots with subtly impossible profiles.Submissions with honeypot rate \> 10% in top 100 are disqualified you. See redrob\_signals\_doc.md.  
·     	**You will be interviewed if you reach the top X.** Be prepared to walk through your architecture and defend your design choices.

# **Asking for help**

If you find a bug in the bundle (e.g., schema doesn't match data, validator rejects valid format) please report it via the official hackathon support channel.

Good luck.

   
