#!/usr/bin/env python3
"""Offline small-sample entrypoint for the Redrob ranker sandbox.

This script intentionally calls implementation/run_ranker.py instead of
duplicating ranking logic. It creates a deterministic 100-candidate JSONL sample
so the existing Stage 1 CSV validator can still be used unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SANDBOX_DIR = ROOT / "sandbox"
DEFAULT_WORK_DIR = SANDBOX_DIR / "output"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the ranker on a deterministic sandbox sample.")
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR), help="Directory for generated inputs and outputs")
    parser.add_argument("--out", default="", help="Optional output CSV path")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    sample_path = work_dir / "sandbox_candidates.jsonl"
    out_path = Path(args.out) if args.out else work_dir / "sandbox_submission.csv"
    write_sample_candidates(sample_path)

    env = os.environ.copy()
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "REDROB_DISABLE_TRANSFORMERS": "1",
        }
    )

    command = [
        sys.executable,
        str(ROOT / "implementation" / "run_ranker.py"),
        "--candidates",
        str(sample_path),
        "--jd",
        str(ROOT / "job_description.md"),
        "--out",
        str(out_path),
        "--config",
        str(ROOT / "implementation" / "configs" / "redrob_senior_ai_engineer.yaml"),
        "--shortlist-k",
        "100",
        "--cross-encoder-top-k",
        "100",
    ]
    print("Running sandbox command:")
    print(" ".join(command))
    subprocess.run(command, cwd=str(ROOT), env=env, check=True)
    print(f"Sandbox output: {out_path}")


def write_sample_candidates(path: Path) -> None:
    archetypes = [
        {
            "title": "Recommendation Systems Engineer",
            "company": "Swiggy",
            "industry": "Software",
            "years": 6.5,
            "skills": ["Python", "Embeddings", "FAISS", "Recommendation Systems", "Semantic Search"],
            "summary": "Built retrieval, ranking, vector search, and recommendation systems for production discovery.",
            "open_to_work": True,
            "response_rate": 0.82,
            "last_active": "2026-06-10",
            "notice": 30,
        },
        {
            "title": "Applied Scientist, Ranking",
            "company": "Flipkart",
            "industry": "E-commerce",
            "years": 7.0,
            "skills": ["Python", "Learning to Rank", "Search Relevance", "A/B Testing", "PyTorch"],
            "summary": "Owned search relevance experiments, offline evaluation, and ranking model iteration.",
            "open_to_work": False,
            "response_rate": 0.58,
            "last_active": "2026-06-07",
            "notice": 45,
        },
        {
            "title": "ML Platform Engineer",
            "company": "Razorpay",
            "industry": "Fintech",
            "years": 8.0,
            "skills": ["Python", "ML Pipelines", "Feature Stores", "Model Monitoring", "Kubernetes"],
            "summary": "Shipped ML infrastructure, batch scoring, monitoring, and reliable model deployment workflows.",
            "open_to_work": True,
            "response_rate": 0.74,
            "last_active": "2026-06-01",
            "notice": 60,
        },
        {
            "title": "LLM Application Engineer",
            "company": "ConsultCo",
            "industry": "IT Services",
            "years": 5.5,
            "skills": ["Python", "RAG", "Prompt Engineering", "LangChain", "LLMs"],
            "summary": "Built RAG demos and internal assistants, with limited ranking or retrieval ownership.",
            "open_to_work": True,
            "response_rate": 0.69,
            "last_active": "2026-05-29",
            "notice": 30,
        },
        {
            "title": "Operations Manager",
            "company": "Infosys",
            "industry": "IT Services",
            "years": 4.0,
            "skills": ["Stakeholder Management", "Excel", "Reporting", "LLMs"],
            "summary": "Managed delivery operations and occasional AI reporting demos.",
            "open_to_work": False,
            "response_rate": 0.20,
            "last_active": "2025-12-01",
            "notice": 90,
        },
    ]

    with path.open("w", encoding="utf-8") as handle:
        for index in range(100):
            archetype = archetypes[index % len(archetypes)]
            candidate = make_candidate(index, archetype)
            handle.write(json.dumps(candidate, sort_keys=True) + "\n")


def make_candidate(index: int, archetype: dict[str, object]) -> dict[str, object]:
    candidate_id = f"CAND_{9000000 + index + 1:07d}"
    years = float(archetype["years"]) + ((index % 3) * 0.25)
    skills = list(archetype["skills"])
    response_rate = max(0.05, min(0.98, float(archetype["response_rate"]) - (index % 4) * 0.03))
    applications = 2 + (index % 9)

    return {
        "candidate_id": candidate_id,
        "profile": {
            "anonymized_name": "Sandbox Candidate",
            "headline": f"{archetype['title']} | {archetype['industry']}",
            "summary": archetype["summary"],
            "location": ["Bengaluru, Karnataka", "Hyderabad, Telangana", "Pune, Maharashtra"][index % 3],
            "country": "India",
            "years_of_experience": years,
            "current_title": archetype["title"],
            "current_company": archetype["company"],
            "current_company_size": "201-500",
            "current_industry": archetype["industry"],
        },
        "career_history": [
            {
                "company": archetype["company"],
                "title": archetype["title"],
                "start_date": "2022-01-01",
                "end_date": None,
                "duration_months": 36 + (index % 24),
                "is_current": True,
                "industry": archetype["industry"],
                "company_size": "201-500",
                "description": archetype["summary"],
            }
        ],
        "education": [],
        "skills": [
            {
                "name": skill,
                "proficiency": "advanced",
                "endorsements": 6 + (index % 8),
                "duration_months": 18 + (index % 18),
            }
            for skill in skills
        ],
        "certifications": [],
        "languages": [],
        "redrob_signals": {
            "profile_completeness_score": 80 + (index % 18),
            "signup_date": "2024-01-01",
            "last_active_date": archetype["last_active"],
            "open_to_work_flag": archetype["open_to_work"],
            "profile_views_received_30d": 10 + (index % 30),
            "applications_submitted_30d": applications,
            "recruiter_response_rate": response_rate,
            "avg_response_time_hours": 8 + (index % 24),
            "skill_assessment_scores": {"Python": 76 + (index % 20)},
            "connection_count": 120 + (index * 7),
            "endorsements_received": 20 + (index % 40),
            "notice_period_days": archetype["notice"],
            "expected_salary_range_inr_lpa": {"min": 18, "max": 32},
            "preferred_work_mode": "hybrid",
            "willing_to_relocate": index % 5 != 0,
            "github_activity_score": 20 + (index % 45),
            "search_appearance_30d": 12 + (index % 20),
            "saved_by_recruiters_30d": 2 + (index % 8),
            "interview_completion_rate": 0.65 + ((index % 20) / 100),
            "offer_acceptance_rate": 0.45 + ((index % 30) / 100),
            "verified_email": index % 11 != 0,
            "verified_phone": index % 13 != 0,
            "linkedin_connected": index % 7 != 0,
        },
    }


if __name__ == "__main__":
    main()
