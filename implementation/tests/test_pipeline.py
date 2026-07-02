from __future__ import annotations

import csv
import datetime as dt
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMPL_ROOT = ROOT / "implementation"
sys.path.insert(0, str(IMPL_ROOT))

from src.features import build_feature_vector  # noqa: E402
from src.jd_parser import parse_jd  # noqa: E402
from src.normalizer import normalize_candidate  # noqa: E402
from src.reasoning import generate_reasoning  # noqa: E402
from src.scoring import compute_shortlist_refinement_score, compute_stage_a_score  # noqa: E402
from src.submission import sort_final_candidates  # noqa: E402
from src.types import ScoredCandidate  # noqa: E402


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = parse_jd(str(ROOT / "job_description.md"), override={"source_notes": ["test"]})
        cls.sample_candidates = json.loads((ROOT / "docs" / "challenge" / "sample_candidates.json").read_text(encoding="utf-8"))

    def test_jd_parser_extracts_expected_intent(self) -> None:
        self.assertEqual(self.spec.seniority_range, (5.0, 9.0))
        self.assertIn("ml engineer", self.spec.target_titles)
        self.assertIn("recommendation systems", self.spec.required_skill_clusters["retrieval"])
        self.assertIn("pune", self.spec.location_policy["preferred_cities"])

    def test_normalizer_handles_sample_shape(self) -> None:
        candidate = normalize_candidate(self.sample_candidates[0])
        self.assertTrue(candidate.candidate_id.startswith("CAND_"))
        self.assertIsInstance(candidate.skills, list)
        self.assertGreater(len(candidate.career_history), 0)
        self.assertIn("summary", candidate.raw["profile"])

    def test_feature_extraction_prefers_retrieval_over_generic_llm(self) -> None:
        retrieval_candidate = normalize_candidate(_make_candidate(
            candidate_id="CAND_1000001",
            title="Recommendation Systems Engineer",
            company="Swiggy",
            industry="Software",
            years=6.5,
            skills=["Python", "Embeddings", "FAISS", "Recommendation Systems", "Semantic Search"],
            history_description="Built retrieval, ranking, and recommendation systems for production search.",
            open_to_work=True,
            response_rate=0.82,
            last_active="2026-06-01",
            notice=30,
        ))
        llm_candidate = normalize_candidate(_make_candidate(
            candidate_id="CAND_1000002",
            title="ML Engineer",
            company="ConsultCo",
            industry="IT Services",
            years=6.5,
            skills=["LLMs", "Fine-tuning LLMs", "RAG", "LoRA", "Hugging Face"],
            history_description="Worked on LLM apps and prompt chains for client demos.",
            open_to_work=True,
            response_rate=0.82,
            last_active="2026-06-01",
            notice=30,
        ))

        retrieval_features = build_feature_vector(retrieval_candidate, self.spec, dt.date(2026, 6, 21))
        llm_features = build_feature_vector(llm_candidate, self.spec, dt.date(2026, 6, 21))
        self.assertGreater(retrieval_features.retrieval_strength, llm_features.retrieval_strength)
        self.assertGreater(retrieval_features.cluster_delivery_score, llm_features.cluster_delivery_score)
        self.assertGreater(retrieval_features.history_cluster_support_score, llm_features.history_cluster_support_score)
        self.assertGreater(compute_stage_a_score(retrieval_features, self.spec), compute_stage_a_score(llm_features, self.spec))

    def test_outreach_readiness_gate_flags_ineligible_profiles(self) -> None:
        active_verified_interested = build_feature_vector(
            normalize_candidate(_make_candidate(
                candidate_id="CAND_1000003",
                title="Recommendation Systems Engineer",
                company="Swiggy",
                industry="Software",
                years=6.5,
                skills=["Python", "Embeddings", "FAISS", "Recommendation Systems"],
                history_description="Built retrieval, ranking, and recommendation systems in production.",
                open_to_work=False,
                response_rate=0.30,
                last_active="2026-05-15",
                notice=30,
                applications_submitted_30d=4,
                verified_email=True,
                verified_phone=True,
                linkedin_connected=False,
            )),
            self.spec,
            dt.date(2026, 6, 21),
        )
        inactive = build_feature_vector(
            normalize_candidate(_make_candidate(
                candidate_id="CAND_1000004",
                title="Recommendation Systems Engineer",
                company="Swiggy",
                industry="Software",
                years=6.5,
                skills=["Python", "Embeddings", "FAISS", "Recommendation Systems"],
                history_description="Built retrieval, ranking, and recommendation systems in production.",
                open_to_work=True,
                response_rate=0.80,
                last_active="2025-11-01",
                notice=30,
            )),
            self.spec,
            dt.date(2026, 6, 21),
        )
        unverified = build_feature_vector(
            normalize_candidate(_make_candidate(
                candidate_id="CAND_1000005",
                title="Recommendation Systems Engineer",
                company="Swiggy",
                industry="Software",
                years=6.5,
                skills=["Python", "Embeddings", "FAISS", "Recommendation Systems"],
                history_description="Built retrieval, ranking, and recommendation systems in production.",
                open_to_work=True,
                response_rate=0.80,
                last_active="2026-06-01",
                notice=30,
                verified_email=True,
                verified_phone=False,
                linkedin_connected=False,
            )),
            self.spec,
            dt.date(2026, 6, 21),
        )
        uninterested = build_feature_vector(
            normalize_candidate(_make_candidate(
                candidate_id="CAND_1000006",
                title="Recommendation Systems Engineer",
                company="Swiggy",
                industry="Software",
                years=6.5,
                skills=["Python", "Embeddings", "FAISS", "Recommendation Systems"],
                history_description="Built retrieval, ranking, and recommendation systems in production.",
                open_to_work=False,
                response_rate=0.20,
                last_active="2026-06-01",
                notice=30,
                applications_submitted_30d=0,
                offer_acceptance_rate=-1,
            )),
            self.spec,
            dt.date(2026, 6, 21),
        )

        self.assertTrue(active_verified_interested.is_outreach_eligible)
        self.assertFalse(inactive.is_outreach_eligible)
        self.assertFalse(inactive.is_active)
        self.assertFalse(unverified.is_outreach_eligible)
        self.assertFalse(unverified.is_verified)
        self.assertFalse(uninterested.is_outreach_eligible)
        self.assertFalse(uninterested.is_interested)

    def test_outreach_gate_suppresses_risky_candidates_without_replacing_technical_ordering(self) -> None:
        strong_candidate = normalize_candidate(_make_candidate(
            candidate_id="CAND_1000007",
            title="Recommendation Systems Engineer",
            company="Swiggy",
            industry="Software",
            years=6.5,
            skills=["Python", "Embeddings", "FAISS", "Recommendation Systems", "Semantic Search"],
            history_description="Built retrieval, ranking, vector search, and recommendation systems in production.",
            open_to_work=False,
            response_rate=0.50,
            last_active="2026-06-01",
            notice=30,
            applications_submitted_30d=2,
            verified_email=True,
            verified_phone=True,
            linkedin_connected=False,
        ))
        weaker_candidate = normalize_candidate(_make_candidate(
            candidate_id="CAND_1000008",
            title="ML Engineer",
            company="ProdCo",
            industry="Software",
            years=6.0,
            skills=["Python", "LLMs", "RAG"],
            history_description="Built LLM workflows and backend services for internal support tooling.",
            open_to_work=True,
            response_rate=0.90,
            last_active="2026-06-10",
            notice=30,
            applications_submitted_30d=8,
            offer_acceptance_rate=0.80,
            verified_email=True,
            verified_phone=True,
            linkedin_connected=True,
        ))
        risky_strong_candidate = normalize_candidate(_make_candidate(
            candidate_id="CAND_1000009",
            title="Recommendation Systems Engineer",
            company="Swiggy",
            industry="Software",
            years=6.5,
            skills=["Python", "Embeddings", "FAISS", "Recommendation Systems", "Semantic Search"],
            history_description="Built retrieval, ranking, vector search, and recommendation systems in production.",
            open_to_work=True,
            response_rate=0.90,
            last_active="2025-10-01",
            notice=30,
        ))

        strong_scored = _make_scored(strong_candidate, self.spec, dt.date(2026, 6, 21))
        weaker_scored = _make_scored(weaker_candidate, self.spec, dt.date(2026, 6, 21))
        risky_scored = _make_scored(risky_strong_candidate, self.spec, dt.date(2026, 6, 21))
        strong_scored.final_score = 0.90
        weaker_scored.final_score = 0.70
        risky_scored.final_score = 0.95
        ordered = sort_final_candidates([weaker_scored, risky_scored, strong_scored])

        self.assertTrue(strong_scored.features.is_outreach_eligible)
        self.assertTrue(weaker_scored.features.is_outreach_eligible)
        self.assertFalse(risky_scored.features.is_outreach_eligible)
        self.assertEqual([candidate.candidate_id for candidate in ordered], [
            strong_scored.candidate_id,
            weaker_scored.candidate_id,
            risky_scored.candidate_id,
        ])

    def test_reasoning_uses_grounded_facts(self) -> None:
        candidate = normalize_candidate(self.sample_candidates[0])
        features = build_feature_vector(candidate, self.spec, dt.date(2026, 6, 21))
        scored = ScoredCandidate(
            candidate_id=candidate.candidate_id,
            normalized_candidate=candidate,
            features=features,
            stage_a_score=compute_stage_a_score(features, self.spec),
            semantic_score=0.55,
            agreement_score=0.55,
            prototype_reranker_score=0.55,
            pairwise_reranker_score=0.55,
            feature_calibrator_score=0.55,
            auxiliary_gate_score=0.55,
            shortlist_refinement_score=compute_shortlist_refinement_score(features, self.spec),
            behavior_multiplier=features.behavior_multiplier,
            risk_penalty=features.risk_penalty,
            final_score=0.7,
            reasoning_facts=features.evidence.copy(),
        )
        reasoning = generate_reasoning(scored, 15)
        self.assertIn(candidate.current_title, reasoning)
        self.assertTrue(any(text in reasoning for text in ["years of experience", "retrieval", "search", "availability", "technical"]))

    def test_cli_emits_valid_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sample_path = Path(tmpdir) / "sample.jsonl"
            out_path = Path(tmpdir) / "team_test.csv"
            with sample_path.open("w", encoding="utf-8") as handle:
                for index in range(120):
                    raw = _make_candidate(
                        candidate_id=f"CAND_{index + 1:07d}",
                        title="ML Engineer" if index < 30 else "Operations Manager",
                        company="ProdCo" if index < 60 else "Infosys",
                        industry="Software" if index < 60 else "IT Services",
                        years=6.0 if index < 60 else 4.0,
                        skills=["Python", "Embeddings", "Semantic Search", "FAISS"] if index < 60 else ["LLMs", "RAG", "Sales"],
                        history_description=(
                            "Built retrieval, ranking, vector search, and recommendation systems in production."
                            if index < 60 else
                            "Led operations and some AI demos with LLM tools."
                        ),
                        open_to_work=index % 2 == 0,
                        response_rate=0.75 if index < 60 else 0.20,
                        last_active="2026-06-05" if index < 60 else "2025-12-01",
                        notice=30 if index < 60 else 90,
                    )
                    handle.write(json.dumps(raw) + "\n")

            subprocess.run(
                [
                    sys.executable,
                    str(IMPL_ROOT / "run_ranker.py"),
                    "--candidates",
                    str(sample_path),
                    "--jd",
                    str(ROOT / "job_description.md"),
                    "--out",
                    str(out_path),
                    "--config",
                    str(IMPL_ROOT / "configs" / "redrob_senior_ai_engineer.yaml"),
                    "--shortlist-k",
                    "100",
                    "--disable-aux-rerankers",
                ],
                cwd=str(ROOT),
                check=True,
            )

            with out_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(rows[0], ["candidate_id", "rank", "score", "reasoning"])
            self.assertEqual(len(rows), 101)


def _make_candidate(
    *,
    candidate_id: str,
    title: str,
    company: str,
    industry: str,
    years: float,
    skills: list[str],
    history_description: str,
    open_to_work: bool,
    response_rate: float,
    last_active: str,
    notice: int,
    applications_submitted_30d: int = 4,
    offer_acceptance_rate: float = 0.6,
    verified_email: bool = True,
    verified_phone: bool = True,
    linkedin_connected: bool = True,
) -> dict:
    return {
        "candidate_id": candidate_id,
        "profile": {
            "anonymized_name": "Candidate",
            "headline": f"{title} | {industry}",
            "summary": history_description,
            "location": "Hyderabad, Telangana",
            "country": "India",
            "years_of_experience": years,
            "current_title": title,
            "current_company": company,
            "current_company_size": "201-500",
            "current_industry": industry,
        },
        "career_history": [
            {
                "company": company,
                "title": title,
                "start_date": "2022-01-01",
                "end_date": None,
                "duration_months": 30,
                "is_current": True,
                "industry": industry,
                "company_size": "201-500",
                "description": history_description,
            }
        ],
        "education": [],
        "skills": [
            {"name": skill, "proficiency": "advanced", "endorsements": 10, "duration_months": 18}
            for skill in skills
        ],
        "certifications": [],
        "languages": [],
        "redrob_signals": {
            "profile_completeness_score": 92,
            "signup_date": "2024-01-01",
            "last_active_date": last_active,
            "open_to_work_flag": open_to_work,
            "profile_views_received_30d": 20,
            "applications_submitted_30d": applications_submitted_30d,
            "recruiter_response_rate": response_rate,
            "avg_response_time_hours": 12,
            "skill_assessment_scores": {"Python": 88},
            "connection_count": 300,
            "endorsements_received": 45,
            "notice_period_days": notice,
            "expected_salary_range_inr_lpa": {"min": 20, "max": 28},
            "preferred_work_mode": "hybrid",
            "willing_to_relocate": True,
            "github_activity_score": 35,
            "search_appearance_30d": 25,
            "saved_by_recruiters_30d": 6,
            "interview_completion_rate": 0.9,
            "offer_acceptance_rate": offer_acceptance_rate,
            "verified_email": verified_email,
            "verified_phone": verified_phone,
            "linkedin_connected": linkedin_connected,
        },
    }


def _make_scored(candidate, spec, reference_date: dt.date) -> ScoredCandidate:
    features = build_feature_vector(candidate, spec, reference_date)
    stage_a_score = compute_stage_a_score(features, spec)
    return ScoredCandidate(
        candidate_id=candidate.candidate_id,
        normalized_candidate=candidate,
        features=features,
        stage_a_score=stage_a_score,
        semantic_score=0.0,
        agreement_score=0.0,
        prototype_reranker_score=0.0,
        pairwise_reranker_score=0.0,
        feature_calibrator_score=0.0,
        auxiliary_gate_score=1.0,
        shortlist_refinement_score=compute_shortlist_refinement_score(features, spec),
        behavior_multiplier=features.behavior_multiplier,
        risk_penalty=features.risk_penalty,
        final_score=stage_a_score,
        reasoning_facts=features.evidence.copy(),
    )


if __name__ == "__main__":
    unittest.main()
