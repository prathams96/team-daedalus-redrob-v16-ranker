from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class RoleSpec:
    role_family: str
    target_titles: list[str]
    adjacent_titles: list[str]
    negative_titles: list[str]
    required_skill_clusters: dict[str, list[str]]
    adjacent_skill_clusters: dict[str, list[str]]
    preferred_industries: list[str]
    discouraged_backgrounds: list[str]
    seniority_range: tuple[float, float]
    location_policy: dict[str, Any]
    behavioral_policy: dict[str, Any]
    risk_rules: dict[str, Any]
    weights: dict[str, float]
    source_notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class CareerEntry:
    title: str
    title_norm: str
    company: str
    industry: str
    description: str
    duration_months: float
    is_current: bool


@dataclass(slots=True)
class NormalizedCandidate:
    candidate_id: str
    raw: dict[str, Any]
    profile_text: str
    evidence_text: str
    summary: str
    current_title: str
    current_title_norm: str
    current_company: str
    current_industry: str
    location: str
    country: str
    years_of_experience: float
    skills: list[str]
    skills_norm: list[str]
    skill_records: list[dict[str, Any]]
    career_history: list[CareerEntry]
    education: list[dict[str, Any]]
    behavioral_signals: dict[str, Any]
    profile_completeness: float


@dataclass(slots=True)
class FeatureVector:
    candidate_id: str
    hard_fit_score: float
    systems_depth_score: float
    career_quality_score: float
    availability_score: float
    outreach_readiness_score: float
    is_outreach_eligible: bool
    is_active: bool
    is_verified: bool
    is_interested: bool
    behavior_multiplier: float
    risk_penalty: float
    title_match: float
    adjacent_title_match: float
    negative_title_penalty: float
    title_specificity_score: float
    required_cluster_coverage_score: float
    required_cluster_depth_score: float
    history_cluster_support_score: float
    ownership_language_score: float
    cluster_delivery_score: float
    generic_engineering_score: float
    retrieval_strength: float
    production_retrieval_score: float
    recruiter_domain_score: float
    llm_strength: float
    search_infra_strength: float
    evaluation_strength: float
    product_background_score: float
    consulting_penalty: float
    non_technical_penalty: float
    consistency_penalty: float
    skill_inflation_penalty: float
    generic_ranking_penalty: float
    semantic_hint_text: str
    positives: list[str] = field(default_factory=list)
    concerns: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ScoredCandidate:
    candidate_id: str
    normalized_candidate: NormalizedCandidate
    features: FeatureVector
    stage_a_score: float
    semantic_score: float
    cross_encoder_score: float
    prototype_reranker_score: float
    pairwise_reranker_score: float
    feature_calibrator_score: float
    auxiliary_gate_score: float
    shortlist_refinement_score: float
    behavior_multiplier: float
    risk_penalty: float
    final_score: float
    reasoning_facts: dict[str, Any] = field(default_factory=dict)
