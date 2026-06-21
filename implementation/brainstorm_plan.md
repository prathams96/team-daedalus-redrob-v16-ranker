# Brainstorm Plan

## What the challenge is really testing

This is not a generic semantic search challenge.

The expected solution needs to:

- understand the gap between JD wording and JD intent
- avoid keyword-stuffed and behaviorally weak candidates
- remain reproducible under a 5 minute CPU-only ranking budget
- produce specific, honest reasoning for the final top 100
- survive manual review and a defend-your-work interview

## Key observations from the docs

- The JD strongly prefers candidates with real retrieval, ranking, recommendation, embeddings, and evaluation-system experience.
- The JD also prefers product-minded builders over pure researchers or framework-demo candidates.
- The JD explicitly warns against consulting-only profiles, non-NLP/IR backgrounds, and title-chasing patterns.
- Behavioral signals are meant to modify fit, not replace fit.
- Honeypots and trap candidates are deliberately present in the pool.

## Key observations from the dataset

- The pool is broad and noisy: many non-technical and irrelevant profiles appear in large numbers.
- `IT Services` is the single largest industry bucket, so company and career-history filtering will matter.
- AI-related skill tags are common enough that skills alone are not trustworthy.
- Many profiles combine unrealistic skill mixes with weak career evidence, which supports using consistency checks.
- The candidate schema is nested and useful fields live mostly in:
  - `profile`
  - `career_history`
  - `skills`
  - `education`
  - `redrob_signals`

## Recommended ranking approach

Use a two-stage local ranker:

1. Stage A: fast feature extraction and weighted scoring over all 100k candidates
2. Stage B: deeper reranking over the top shortlist, still using only local CPU-safe logic

This gives us speed, interpretability, and room for nuance.

## Role-agnostic architecture direction

Design the system as a reusable ranking pipeline where the JD is configuration and input, not hard-coded logic.

### Core modules

- `jd_parser`
  - extracts structured hiring intent from any JD
  - examples: target titles, required skills, adjacent skills, disqualifiers, seniority band, location constraints, behavioral preferences
- `candidate_normalizer`
  - converts raw candidate JSON into a consistent internal candidate object
  - standardizes titles, skills, industries, dates, and text fields
- `feature_extractor`
  - computes reusable candidate features independent of any one role
  - examples: technical seniority, search/retrieval evidence, product-vs-services evidence, role-family alignment, stability, responsiveness, relocation fit
- `role_scorer`
  - combines JD intent with candidate features to produce role-specific scores
  - this is where weights, semantic matching, and penalties are applied
- `risk_engine`
  - detects suspicious, inconsistent, or honeypot-like profiles
  - kept generic so it works across JDs
- `reranker`
  - takes the top shortlist and applies a deeper local semantic score plus rule refinements
- `reasoning_generator`
  - turns extracted facts into grounded, rank-consistent explanations
- `submission_writer`
  - writes CSV and runs validation

### Design principle

The reusable asset should be the feature space and pipeline.

The JD-specific part should be:

- parsed intent
- role weights
- title allowlists
- preferred skill clusters
- penalties and modifiers

That way we can reuse the same system later for a backend role, PM role, or another AI role by changing configuration rather than rewriting the engine.

## Configuration shape for future roles

Each JD should compile into a config-like object with fields such as:

- `target_role_family`
- `title_positive_patterns`
- `title_negative_patterns`
- `required_skill_clusters`
- `adjacent_skill_clusters`
- `preferred_industries`
- `discouraged_backgrounds`
- `seniority_range`
- `location_policy`
- `behavioral_multiplier_policy`
- `risk_rules`

For this challenge, we can start by generating that config manually from the released JD.

## Proposed scoring rubric

### 1. Hard-fit score

Reward evidence for:

- current or recent titles like `ML Engineer`, `AI Engineer`, `Search Engineer`, `Recommendation Systems Engineer`, `Data Scientist`, `Applied Scientist`
- career-history descriptions mentioning retrieval, ranking, recommendation, semantic search, embeddings, vector search, evaluation, A/B testing, relevance, recommender systems
- production Python and backend/system ownership
- product-company or platform-company experience
- years of experience roughly in the 5-9 band, with some flexibility

Penalize:

- obviously irrelevant current tracks like marketing, sales, HR, support, operations
- pure services/consulting careers with no product-company evidence
- computer vision / speech / robotics profiles with little NLP/IR/search evidence
- pure research profiles with weak production signals

### 2. Systems-depth score

Reward evidence for:

- vector DB / search infra tools: FAISS, Pinecone, Weaviate, Qdrant, Milvus, Elasticsearch, OpenSearch, BM25
- evaluation concepts: NDCG, MAP, MRR, A/B testing, relevance evaluation
- ranking / recommendation / retrieval systems in descriptions, not just skill tags
- end-to-end ownership language such as shipped, deployed, productionized, scaled, monitored

### 3. Career-quality score

Reward:

- coherent technical progression
- meaningful technical titles over time
- experience at software / fintech / e-commerce / SaaS / AI-heavy companies
- strong summaries and profile completeness when aligned with the rest of the profile

Penalize:

- erratic title histories that do not support the claimed skill set
- inflated-looking skill portfolios with weak supporting experience
- seniority claims unsupported by career duration or role depth

### 4. Availability / hiring-likelihood score

Reward:

- `open_to_work_flag = true`
- recent activity
- strong recruiter response rate
- low response time
- solid interview completion rate
- manageable notice period
- willingness to relocate when location is a weak fit

Penalize:

- stale activity
- low recruiter response
- very long notice periods
- poor hiring-engagement signals

This score should be a multiplier or capped additive adjustment, not the main ranking signal.

### 5. Risk / honeypot score

Penalize:

- mismatch between title and skill claims
- impossible or suspicious skill-duration combinations
- many advanced AI skills with no supporting technical history
- keyword-heavy profiles in clearly non-matching job families
- implausible seniority or cross-domain jumps without evidence

## Suggested weighting for v1

Start with something simple and interpretable:

- 40% hard-fit score
- 25% systems-depth score
- 15% career-quality score
- 15% availability / hiring-likelihood score
- -15% to -40% risk penalty when triggered

We can tune these after inspecting early top-200 outputs.

## Implementation outline

### Phase 1

- load and stream candidates from `candidates.jsonl`
- normalize text from titles, summaries, skills, and career descriptions
- build deterministic feature extractors
- compute candidate-level feature dictionaries
- score all candidates

### Phase 2

- keep top 300-1000 candidates from Stage A
- apply richer logic:
  - better title-family matching
  - product-vs-services heuristics
  - stronger consistency checks
  - optional lightweight local lexical-semantic similarity against the JD

### Phase 3

- produce final top 100
- generate reasoning from extracted facts only
- validate with `validate_submission.py`

## Recommended first build order

1. dataset profiler
2. feature extractor
3. weighted baseline scorer
4. top-k inspection notebook or script
5. risk / honeypot heuristics
6. reasoning generator
7. submission writer + validator wrapper

## Best first implementation choice

Start with a transparent rules-and-features baseline before trying local embeddings or learning-to-rank.

Why:

- easier to debug against traps
- easier to defend in interview
- more likely to fit the CPU budget
- gives us strong baselines for later reranking experiments

## Do we need an ML model?

Not for v1.

A strong system here does not require a trained ML model to be competitive.

What is likely enough:

- deterministic feature extraction
- a carefully designed weighted scorer
- a local semantic similarity component for shortlist reranking
- grounded reasoning generation

Why this is a good first choice:

- the challenge only releases one JD, so labeled training data is not available
- hidden ground truth means we cannot properly supervise a model without risking blind overfitting
- Stage 3 and Stage 5 favor interpretable systems we can reproduce and defend
- feature engineering plus local reranking is more robust under a tight CPU budget

When an ML model may become useful:

- if we later want to learn score calibration from synthetic preference labels we create ourselves
- if we train a tiny reranker on manually labeled pairwise comparisons from our own review set
- if we build a generic ranking platform after the hackathon with multiple JDs and feedback loops

Recommended stance:

- use ML components where they are cheap and local, especially embeddings for semantic shortlist reranking
- do not make a trained predictive model the foundation of v1

## Open decisions for brainstorming

- How strict should we be on consulting-only backgrounds?
- Should recommendation/search experience outrank generic LLM experience by a large margin?
- Should we treat strong behavioral signals as a multiplier, or as a late reranking tie-breaker?
- How broad should our title allowlist be for adjacent candidates?
- Do we want a local semantic scorer in Stage B, or stay fully heuristic for v1?

## Current decisions

- Consulting-only backgrounds: apply a moderate penalty, not an auto-reject
- Recommendation / search / retrieval experience: clearly outranks generic LLM experience
- Behavioral signals: use as a multiplier on top of fit, not just a tie-breaker
- Adjacent-title allowlist: medium breadth for v1
- Stage B reranking: include a local semantic scorer, but keep it bounded and interpretable

## Guardrails against bad overfitting

- Optimize for the released JD's intent, because this challenge is explicitly about ranking for one specific role.
- Do not hard-code candidate IDs, sample-output patterns, or brittle trap-only rules.
- Use semantic and structural evidence from titles, career history, skills, and behavior rather than one-off hacks.
- Keep every major scoring component explainable enough to defend in Stage 4 and Stage 5.
- Treat risk heuristics as penalties for inconsistency, not as a hidden whitelist/blacklist of exact profiles.
