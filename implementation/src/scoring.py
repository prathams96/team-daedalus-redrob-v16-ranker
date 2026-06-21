from __future__ import annotations

from src.text_utils import clamp
from src.types import FeatureVector, RoleSpec


def compute_stage_a_score(features: FeatureVector, spec: RoleSpec) -> float:
    weights = spec.weights
    base = (
        weights["hard_fit"] * features.hard_fit_score
        + weights["systems_depth"] * features.systems_depth_score
        + weights["career_quality"] * features.career_quality_score
        + weights["availability"] * features.availability_score
    )
    multiplied = base * features.behavior_multiplier
    return clamp(multiplied - features.risk_penalty, 0.0, 1.5)


def compute_shortlist_refinement_score(features: FeatureVector, spec: RoleSpec | None = None) -> float:
    generic_cluster_scale = 1.0 if spec is None else float(spec.weights.get("refinement_cluster_scale", 1.0))
    generic_engineering_scale = 1.0 if spec is None else float(spec.weights.get("engineering_cluster_scale", 1.0))
    retrieval_scale = 1.0 if spec is None else float(spec.weights.get("retrieval_signal_scale", 1.0))
    score = 0.0
    score += 0.08 * features.required_cluster_coverage_score * generic_cluster_scale
    score += 0.08 * features.required_cluster_depth_score * generic_cluster_scale
    score += 0.06 * features.generic_engineering_score * generic_engineering_scale
    score += 0.18 * features.retrieval_strength * retrieval_scale
    score += 0.18 * features.production_retrieval_score
    score += 0.08 * features.recruiter_domain_score
    score += 0.14 * features.search_infra_strength
    score += 0.10 * features.evaluation_strength
    score += 0.16 * features.title_specificity_score
    score += 0.10 * features.product_background_score
    score += 0.10 * features.title_match
    score += 0.05 * features.adjacent_title_match
    score -= 0.18 * features.consulting_penalty
    score -= 0.22 * features.non_technical_penalty
    score -= 0.15 * features.consistency_penalty
    score -= 0.15 * features.skill_inflation_penalty
    score -= 0.08 * features.generic_ranking_penalty
    if features.availability_score < 0.70:
        score -= 0.06
    if features.evidence["behavior"]["notice_period_days"] >= 90:
        score -= 0.05
    if features.production_retrieval_score >= 0.65:
        score += 0.05
    if features.recruiter_domain_score >= 0.45:
        score += 0.05
    if features.required_cluster_coverage_score >= 0.75 and features.required_cluster_depth_score >= 0.45:
        score += 0.05
    if features.generic_engineering_score >= 0.65:
        score += 0.04
    if features.retrieval_strength > features.llm_strength:
        score += 0.08
    elif features.llm_strength > 0.7 and features.retrieval_strength < 0.3:
        score -= 0.08
    return clamp(score, 0.0, 1.0)
