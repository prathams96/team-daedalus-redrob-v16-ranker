from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.types import RoleSpec


DEFAULT_WEIGHTS = {
    "hard_fit": 0.40,
    "systems_depth": 0.25,
    "career_quality": 0.20,
    "availability": 0.15,
    "hard_fit_cluster_scale": 1.0,
    "systems_cluster_scale": 1.0,
    "refinement_cluster_scale": 1.0,
    "engineering_cluster_scale": 1.0,
    "retrieval_signal_scale": 1.0,
    "semantic_lexical": 0.22,
    "semantic_embedding": 0.33,
    "semantic_section": 0.45,
    "semantic_title_weight": 0.22,
    "semantic_skill_weight": 0.26,
    "semantic_history_weight": 0.34,
    "semantic_summary_weight": 0.18,
    "aux_cluster_scale": 1.0,
    "aux_engineering_scale": 1.0,
    "aux_retrieval_scale": 1.0,
    "aux_gate_min": 0.45,
    "aux_gate_max": 1.0,
    "aux_gate_agreement_weight": 0.60,
    "aux_gate_ambiguity_weight": 0.40,
    "aux_gate_dispersion_scale": 0.22,
    "stage_b_cross_encoder_scale": 1.0,
    "stage_b_prototype_scale": 1.0,
    "stage_b_pairwise_scale": 1.0,
    "stage_b_feature_calibrator_scale": 1.0,
    "stage_b_stage_a": 0.52,
    "stage_b_semantic": 0.22,
    "stage_b_refinement": 0.10,
    "stage_b_cross_encoder": 0.06,
    "stage_b_prototype_reranker": 0.04,
    "stage_b_pairwise_reranker": 0.08,
    "stage_b_feature_calibrator": 0.05,
}

REPLACE_ON_OVERRIDE_KEYS = {
    "required_skill_clusters",
    "adjacent_skill_clusters",
}


def _extract_experience_range(text: str) -> tuple[float, float]:
    match = re.search(r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s+years", text, re.I)
    if not match:
        return (5.0, 9.0)
    return (float(match.group(1)), float(match.group(2)))


def _extract_location_policy(text: str) -> dict[str, Any]:
    lower = text.lower()
    preferred_cities = []
    for city in ["pune", "noida", "hyderabad", "mumbai", "delhi ncr", "bangalore", "bengaluru"]:
        if city in lower:
            preferred_cities.append(city)
    return {
        "preferred_cities": preferred_cities or ["pune", "noida"],
        "preferred_country": "india" if "india" in lower else "",
        "relocation_allowed": "relocation" in lower,
        "hybrid_preferred": "hybrid" in lower,
    }


def parse_jd(jd_path: str, override: dict[str, Any] | None = None) -> RoleSpec:
    text = Path(jd_path).read_text(encoding="utf-8")
    lower = text.lower()
    role_family = "ai_ml_search"
    seniority_range = _extract_experience_range(text)

    target_titles = [
        "ai engineer",
        "ml engineer",
        "machine learning engineer",
        "applied scientist",
        "data scientist",
        "search engineer",
        "recommendation systems engineer",
        "relevance engineer",
        "nlp engineer",
    ]
    adjacent_titles = [
        "backend engineer",
        "software engineer",
        "senior software engineer",
        "data engineer",
        "platform engineer",
        "mlops engineer",
        "research engineer",
    ]
    negative_titles = [
        "marketing manager",
        "sales executive",
        "operations manager",
        "customer support",
        "hr manager",
        "content writer",
        "graphic designer",
        "accountant",
        "civil engineer",
        "mechanical engineer",
        "project manager",
    ]

    required_skill_clusters = {
        "retrieval": [
            "retrieval",
            "ranking",
            "semantic search",
            "vector search",
            "recommendation systems",
            "relevance",
            "recommender",
            "embeddings",
            "information retrieval",
        ],
        "infra": [
            "pinecone",
            "weaviate",
            "qdrant",
            "milvus",
            "faiss",
            "elasticsearch",
            "opensearch",
            "bm25",
            "pgvector",
        ],
        "evaluation": [
            "ndcg",
            "mrr",
            "map",
            "a/b testing",
            "evaluation",
            "offline benchmark",
            "ranking systems",
        ],
        "engineering": [
            "python",
            "backend",
            "production",
            "deployed",
            "shipped",
            "scal",
            "system design",
        ],
    }
    adjacent_skill_clusters = {
        "llm_adjacent": [
            "llm",
            "rag",
            "fine tuning",
            "lora",
            "qlora",
            "hugging face",
        ],
        "data_platform": [
            "spark",
            "airflow",
            "kafka",
            "feature engineering",
            "data pipelines",
        ],
    }
    preferred_industries = ["software", "saas", "fintech", "e-commerce", "ai/ml", "healthtech ai", "food delivery"]
    discouraged_backgrounds = ["it services", "consulting", "computer vision", "speech", "robotics"]
    behavioral_policy = {
        "base_multiplier": 1.0,
        "min_multiplier": 0.82,
        "max_multiplier": 1.18,
        "stale_days_threshold": 120,
        "excellent_response_rate": 0.65,
        "poor_response_rate": 0.20,
    }
    risk_rules = {
        "high_ai_skill_threshold": 4,
        "short_skill_months_threshold": 8,
        "non_technical_penalty_titles": negative_titles,
        "cv_terms": ["computer vision", "image classification", "opencv", "object detection", "speech recognition", "tts", "asr", "robotics"],
        "retrieval_terms": required_skill_clusters["retrieval"] + required_skill_clusters["infra"],
    }

    spec_data: dict[str, Any] = {
        "role_family": role_family,
        "target_titles": target_titles,
        "adjacent_titles": adjacent_titles,
        "negative_titles": negative_titles,
        "required_skill_clusters": required_skill_clusters,
        "adjacent_skill_clusters": adjacent_skill_clusters,
        "preferred_industries": preferred_industries,
        "discouraged_backgrounds": discouraged_backgrounds,
        "seniority_range": seniority_range,
        "location_policy": _extract_location_policy(lower),
        "behavioral_policy": behavioral_policy,
        "risk_rules": risk_rules,
        "weights": DEFAULT_WEIGHTS.copy(),
        "source_notes": [
            "heuristic_jd_parser",
            "parsed_from_markdown",
        ],
    }

    if override:
        spec_data = _deep_merge(spec_data, override)
        spec_data["source_notes"] = list(spec_data.get("source_notes", [])) + ["override_applied"]

    spec_data["risk_rules"]["non_technical_penalty_titles"] = spec_data["negative_titles"]
    spec_data["risk_rules"]["retrieval_terms"] = (
        spec_data["required_skill_clusters"].get("retrieval", [])
        + spec_data["required_skill_clusters"].get("infra", [])
    )

    return RoleSpec(
        role_family=spec_data["role_family"],
        target_titles=spec_data["target_titles"],
        adjacent_titles=spec_data["adjacent_titles"],
        negative_titles=spec_data["negative_titles"],
        required_skill_clusters=spec_data["required_skill_clusters"],
        adjacent_skill_clusters=spec_data["adjacent_skill_clusters"],
        preferred_industries=spec_data["preferred_industries"],
        discouraged_backgrounds=spec_data["discouraged_backgrounds"],
        seniority_range=tuple(spec_data["seniority_range"]),
        location_policy=spec_data["location_policy"],
        behavioral_policy=spec_data["behavioral_policy"],
        risk_rules=spec_data["risk_rules"],
        weights=spec_data["weights"],
        source_notes=spec_data.get("source_notes", []),
    )


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in REPLACE_ON_OVERRIDE_KEYS:
            merged[key] = value
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged
