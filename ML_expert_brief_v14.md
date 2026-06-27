# ML Expert Brief: Current "v14" Candidate Ranking Approach

## Scope

This note boils the hackathon problem into a technical ranking problem, summarizes the current implementation in this repo, and highlights the main places where ML expert feedback would help.

Assumption: the repo does not explicitly tag a `v14`, so this document treats the current checked-in pipeline as the present `v14` implementation.

## Problem Statement Reframed as a Tech Problem

The business problem is "find the best 100 candidates for a niche Senior AI Engineer role from a pool of 100,000 profiles."

Technically, this is a constrained ranking problem with:

- Query: one job description with a lot of implied intent, not just explicit keywords.
- Documents: structured candidate profiles with profile text, skills, career history, education, and 23 behavioral signals.
- Output: top 100 ranked candidates with grounded 1-2 sentence reasoning.
- Objective: maximize hidden relevance metrics such as `NDCG@10`, `NDCG@50`, `MAP`, and `P@10`.
- Constraints: CPU only, no network, 5 minute runtime, 16 GB RAM, no per-candidate hosted LLM calls.
- Failure modes to avoid:
  - keyword-match false positives
  - trap candidates with AI buzzwords but weak real fit
  - consultant-only or non-technical profiles that mention AI
  - stale or unavailable candidates
  - honeypots with internally inconsistent histories

So the actual ML problem is closer to:

`rank(candidate | JD, profile_text, work_history, skills, behavior_signals)` under extreme latency constraints, with heavy emphasis on precision at the top of the list and robustness to adversarial or misleading lexical signals.

## What the JD Seems to Mean

The current implementation assumes the target candidate is roughly:

- 5-9 years experience, usually 6-8 is ideal
- strong retrieval / ranking / recommendation / search background
- production engineer, not just researcher
- product-company background preferred over IT services / consulting-only history
- understands evaluation of ranking systems, not just model building
- Python / backend / deployment strength matters
- recruiter- or marketplace-adjacent relevance is a bonus
- current activity and responsiveness matter because "hireability" is part of fit

In short, this is not generic AI matching. It is "high-precision retrieval of shipping-oriented IR / ranking engineers with decent availability signals."

## Current Implementation Overview

The current stack is a two-stage hybrid ranker:

1. Stage A does fast heuristic scoring over all 100K candidates.
2. Top `shortlist_k` candidates, default 1000, go through Stage B reranking.
3. Stage B combines semantic similarity, shortlist refinement, and three pseudo-label-based auxiliary rerankers.
4. The top 100 are written to CSV with generated reasoning.

Entry point:

- [`implementation/run_ranker.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/run_ranker.py)

Main orchestration:

- [`implementation/src/pipeline.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/pipeline.py)

## Pipeline Flow

### 1. JD parsing into a role spec

File:

- [`implementation/src/jd_parser.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/jd_parser.py)

What it does:

- Converts the JD into a `RoleSpec`.
- Extracts or hardcodes:
  - target titles
  - adjacent titles
  - negative titles
  - required skill clusters
  - adjacent skill clusters
  - preferred industries
  - discouraged backgrounds
  - seniority range
  - location policy
  - behavioral policy
  - risk rules
  - score weights

Important detail:

- This is mostly heuristic and partly hand-authored rather than learned from labeled data.
- The checked-in override file further tunes the role for this specific JD:
  - [`implementation/configs/redrob_senior_ai_engineer.yaml`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/configs/redrob_senior_ai_engineer.yaml)

### 2. Candidate normalization

File:

- [`implementation/src/normalizer.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/normalizer.py)

What it does:

- Converts raw JSON candidate rows into a compact `NormalizedCandidate`.
- Keeps:
  - current title / company / industry
  - summary / headline
  - skills
  - up to first 5 career history entries
  - behavioral signals
  - profile completeness
- Builds normalized text blobs used later for lexical and semantic scoring.

Important detail:

- The implementation currently truncates career history to first 5 roles and semantic evidence mostly to recent roles, which is efficient but may lose older high-signal experience.

### 3. Feature extraction

File:

- [`implementation/src/features.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/features.py)

What it does:

- Produces a `FeatureVector` per candidate.
- This is the heart of the current system.

Feature groups:

- Title fit
  - exact target-title match
  - adjacent-title match
  - negative-title penalty
  - title specificity score

- Skill-cluster fit
  - required cluster coverage
  - required cluster depth
  - history-based cluster support

- Retrieval / ranking depth
  - retrieval strength
  - production retrieval score
  - recruiter-domain score
  - search infra strength
  - evaluation strength

- Engineering / delivery evidence
  - generic engineering score
  - ownership language score
  - cluster delivery score

- Career quality
  - technical progression
  - product background score
  - profile completeness / summary quality

- Behavior / availability
  - open to work
  - recruiter response rate
  - response time
  - notice period
  - interview completion
  - last active date
  - relocation and work-mode fit

- Risk / anti-honeypot style checks
  - consulting penalty
  - non-technical penalty
  - consistency penalty
  - skill inflation penalty
  - generic ranking penalty
  - CV/speech/robotics mismatch penalty

What the features are trying to capture:

- not just "does the profile mention AI"
- but "did this person likely ship the kind of retrieval / ranking system the JD is actually about"

### 4. Stage A scoring over all candidates

File:

- [`implementation/src/scoring.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/scoring.py)

What it does:

- Computes an initial score from:
  - `hard_fit_score`
  - `systems_depth_score`
  - `career_quality_score`
  - `availability_score`
- Applies a behavioral multiplier.
- Subtracts risk penalties.
- Keeps only the top `shortlist_k` candidates using a heap.

Why it exists:

- This is the cheap high-recall filter that makes the full problem fit the competition runtime constraints.

### 5. Semantic reranking

File:

- [`implementation/src/semantic.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/semantic.py)

What it does:

- Applies a hybrid semantic score on the Stage A shortlist.
- Combines:
  - lexical similarity
  - embedding similarity
  - section-aware semantic similarity

Backends:

- If available locally:
  - `sklearn` TF-IDF
  - `sentence-transformers/all-MiniLM-L6-v2`
  - `cross-encoder/ms-marco-MiniLM-L-6-v2`
- If not available:
  - token-overlap and lexical fallbacks

Section-aware scoring compares:

- title section
- skills section
- summary
- recent history
- recent roles
- full profile

against:

- JD text
- must-have text from required skill clusters
- target / adjacent title text
- per-cluster texts

Why it matters:

- It tries to move from keyword presence to "which part of the profile semantically supports the JD intent."

### 6. Shortlist refinement score

File:

- [`implementation/src/scoring.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/scoring.py)

What it does:

- Adds a second structured score specialized for the shortlist stage.
- Rewards:
  - cluster coverage and depth
  - retrieval-specific strength
  - title specificity
  - product background
  - strong production retrieval evidence
- Penalizes:
  - consulting-only history
  - non-technical title mismatch
  - inflated skill lists
  - weak availability
  - long notice period
  - generic ranking background without recruiter-search relevance

### 7. Cross-encoder reranking on the top slice

File:

- [`implementation/src/semantic.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/semantic.py)

What it does:

- Runs a cross-encoder only on top `cross_encoder_top_k`, default 100.
- Uses richer JD-profile paired text.
- Helps refine the very top of the shortlist where precision matters most.

Why only top 100:

- runtime constraint
- cross-encoder is more expensive than the base semantic pass

### 8. Prototype latent reranker

File:

- [`implementation/src/prototype_reranker.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/prototype_reranker.py)

What it does:

- Builds pseudo-positive and pseudo-negative seeds from the shortlist using teacher scores.
- Vectorizes candidate evidence text with TF-IDF and optional SVD.
- Creates positive and negative centroids in latent space.
- Scores candidates by:
  - margin to positive vs negative centroid
  - density around positive seeds
  - alignment with structured feature signals

Intuition:

- If there are enough obviously good candidates in the shortlist, use them to define the local notion of "this JD's neighborhood."

### 9. Pairwise preference reranker

File:

- [`implementation/src/pairwise_reranker.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/pairwise_reranker.py)

What it does:

- Creates pseudo-labeled positive and negative candidates from teacher scores.
- Builds pairwise feature differences.
- Trains a logistic-regression preference model on the fly.
- Scores a candidate by how often it "wins" against positive and negative anchors.

Intuition:

- Instead of absolute fit scoring, learn local ranking preferences within the current shortlist.

### 10. Feature calibrator reranker

File:

- [`implementation/src/feature_calibrator.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/feature_calibrator.py)

What it does:

- Trains a small random-forest classifier on pseudo-positive / pseudo-negative examples.
- Uses structured feature interactions to calibrate the shortlist ranking.
- Blends:
  - model probability
  - delivery evidence
  - cluster evidence
  - retrieval evidence
  - support from other rerankers

Intuition:

- Capture nonlinear feature interactions missed by the earlier weighted formulas.

### 11. Auxiliary gate

File:

- [`implementation/src/pipeline.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/pipeline.py)

What it does:

- Computes a gating factor for the auxiliary rerankers.
- Uses:
  - classic structured strength from Stage A style signals
  - agreement among semantic / cross / prototype / pairwise / calibrator rankings
  - ambiguity weighting

Why it exists:

- Prevents late rerankers from dominating equally across all candidates.
- Gives more influence when the ensemble agrees or when the candidate is ambiguous enough to benefit from reranking.

### 12. Reasoning generation and submission writing

Files:

- [`implementation/src/reasoning.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/reasoning.py)
- [`implementation/src/submission.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/submission.py)

What they do:

- Turn feature evidence into short grounded explanations.
- Write the final CSV and validate it with the provided validator.

Important detail:

- Reasoning is template-based and grounded in extracted positives / concerns, which is safer than generative free-form reasoning under the no-hallucination requirement.

## Current Score Composition

Very roughly, the checked-in system behaves like:

`final_score = strong structured heuristic base + semantic reranking + shortlist refinement + gated auxiliary rerankers`

The checked-in config currently weights Stage B approximately as:

- 0.52 stage A normalized score
- 0.22 semantic score
- 0.10 shortlist refinement
- 0.06 cross-encoder
- 0.04 prototype reranker
- 0.08 pairwise reranker
- 0.05 feature calibrator

with extra scaling and gating on the auxiliary rerankers.

So despite the added ML-like components, the system is still anchored by hand-built structure rather than end-to-end learned ranking.

## Why This Approach Probably Works Reasonably Well

Strengths:

- directly optimized for challenge realities, not generic semantic search
- uses structured profile fields, not just one text blob
- explicitly encodes trap-candidate logic from the JD
- incorporates behavioral signals as hireability multipliers
- computationally feasible under CPU-only constraints
- semantic and auxiliary rerankers are limited to the shortlist, which keeps costs bounded
- reasoning is grounded and reproducible

## Main Weaknesses / Likely Failure Modes

### 1. Heavy heuristic bias

- Many priors are hand-authored.
- Good candidates from unusual backgrounds may be under-ranked.
- Bad priors can get locked in via pseudo-labeling downstream.

### 2. Pseudo-label feedback loops

- Prototype, pairwise, and calibrator rerankers all derive supervision from earlier scores.
- If Stage A or semantic ranking is systematically wrong, later rerankers may amplify the mistake instead of correcting it.

### 3. Limited true interaction modeling

- Even with the random-forest calibrator, the system is not learning from ground-truth labels.
- There is no proper learning-to-rank objective trained on human judgments.

### 4. Semantic models are generic

- `MiniLM` and `ms-marco` are generic retrieval / passage-ranking models.
- They are not tuned for JD-to-candidate matching or recruiter relevance.

### 5. Weak use of the full behavioral signal set

- The dataset offers 23 behavioral signals.
- The current pipeline uses only a subset for availability scoring.
- Signals like recruiter saves, search appearances, assessments, GitHub activity, and offer acceptance are mostly unused.

### 6. No explicit uncertainty handling

- Scores are blended deterministically.
- There is no confidence estimate, calibration check, or abstention logic beyond heuristic penalties.

### 7. Potential recency truncation issue

- Early-career or older high-signal roles may be missed because only a limited part of career history is emphasized.

## What an ML Expert Should Know Before Advising

### Data available per candidate

From the schema and sample data, each candidate has:

- profile summary / headline / current title / company / industry / location
- years of experience
- skill list with proficiency, endorsements, duration
- career history with titles, companies, industries, duration, descriptions
- education
- 23 Redrob behavioral signals

### Evaluation realities

- Hidden ground truth
- Top-heavy ranking metrics
- Honeypot disqualification risk
- Need reproducibility, explainability, and runtime discipline

This means any advice should assume:

- precision at the top matters more than global scoring quality
- robustness matters more than elegant modeling
- a slightly "ugly but stable" ranker may beat a more ambitious offline model

## High-Value Questions for an ML Expert

These are the main places where expert advice would likely help the most:

1. Should the heuristic Stage A be replaced with a light learned ranker?
   - Example: LambdaMART / LightGBM ranker over structured features.

2. Is pseudo-labeling helping or just reinforcing bias?
   - The three auxiliary rerankers currently learn from teacher scores, not labels.

3. What is the best CPU-feasible shortlist reranker?
   - Cross-encoder on top 100 may be useful, but maybe a better domain-specific bi-encoder or LTR model would dominate.

4. How should behavioral signals be integrated?
   - Multiplier, additive features, separate hireability head, or post-ranking business rule?

5. How should we model recruiter-domain relevance?
   - Right now this is phrase-based and likely brittle.

6. How should we handle trap / adversarial candidates?
   - Current penalties are heuristic. A better inconsistency detector may help.

7. Would a two-head design be better?
   - Example:
     - head A: technical fit
     - head B: hireability / availability
     - final score: calibrated combination

8. Is there a cleaner way to use structured and text data together?
   - Current system mixes manual features with generic embeddings but not in a unified learned model.

## Concrete Advice We Would Like

If sharing this with an ML expert, the most useful feedback would be on:

- better shortlist reranking strategies under CPU-only constraints
- whether to keep or remove the pseudo-label ensemble
- how to convert this into a more principled learning-to-rank setup
- feature ideas for detecting "real shipped IR/ranking experience" vs "buzzword AI"
- better use of behavioral signals without over-penalizing strong but passive candidates
- whether a domain-specific JD-candidate encoder is worth building offline
- calibration / score-combination strategies for top-k precision

## Repo Files Most Relevant to Review

- [`job_description.md`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/job_description.md)
- [`redrob_signals_doc.md`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/redrob_signals_doc.md)
- [`implementation/src/pipeline.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/pipeline.py)
- [`implementation/src/features.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/features.py)
- [`implementation/src/semantic.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/semantic.py)
- [`implementation/src/prototype_reranker.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/prototype_reranker.py)
- [`implementation/src/pairwise_reranker.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/pairwise_reranker.py)
- [`implementation/src/feature_calibrator.py`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/src/feature_calibrator.py)
- [`implementation/configs/redrob_senior_ai_engineer.yaml`](/Users/prathams/Downloads/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge/implementation/configs/redrob_senior_ai_engineer.yaml)

## One-Line Summary

The current `v14` stack is a strong heuristic-first, shortlist-reranked hybrid ranking system designed to recognize shipping-oriented retrieval / ranking engineers and avoid AI-keyword traps, but its biggest open question is whether the pseudo-learned reranking layers genuinely add signal beyond the hand-built features and priors.
