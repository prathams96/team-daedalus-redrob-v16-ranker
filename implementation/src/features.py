from __future__ import annotations

import datetime as dt
from typing import Iterable

from src.normalizer import days_since
from src.text_utils import clamp, contains_any, count_phrase_hits, join_nonempty, normalize_text, smooth_peak
from src.types import FeatureVector, NormalizedCandidate, RoleSpec

PRODUCT_INDUSTRIES = {"software", "saas", "fintech", "e-commerce", "ai/ml", "healthtech ai", "food delivery", "conversational ai", "edtech"}
CONSULTING_COMPANIES = {
    "tcs",
    "infosys",
    "wipro",
    "accenture",
    "cognizant",
    "capgemini",
    "mindtree",
    "hcl",
    "tech mahindra",
}
TECHNICAL_TITLE_HINTS = [
    "engineer",
    "scientist",
    "developer",
    "architect",
    "research",
    "ml",
    "ai",
    "search",
    "relevance",
    "data",
]
JUNIORITY_PENALTY_HINTS = ["junior", "intern", "trainee", "entry level"]
RESEARCH_TITLE_HINTS = ["research engineer", "research scientist", "ai research engineer", "scientist"]
DIRECT_RETRIEVAL_TITLE_HINTS = [
    "search engineer",
    "recommendation systems engineer",
    "relevance engineer",
    "retrieval engineer",
]
SECONDARY_RETRIEVAL_TITLE_HINTS = [
    "nlp engineer",
    "ai engineer",
    "machine learning engineer",
    "ml engineer",
    "applied scientist",
    "applied ml engineer",
]
PRODUCTION_RETRIEVAL_TERMS = [
    "ranking pipeline",
    "search product",
    "recommendation system",
    "recommendations-heavy",
    "dense retrieval",
    "learning-to-rank",
    "xgboost",
    "a/b test",
    "a/b testing",
    "ndcg",
    "mrr",
    "recruiter engagement",
    "offline evaluation",
    "online evaluation",
    "index versioning",
    "embedding versioning",
    "rollback",
    "live engagement",
    "vector search",
    "semantic search",
]
WEAK_RETRIEVAL_TERMS = [
    "customer support chatbot",
    "ticketing system",
    "bleu",
    "rouge",
    "knowledge base",
    "internal feedback analytics dashboard",
    "small datasets",
    "platform team handled deployment",
    "client demos",
    "prompt chains",
]
RECRUITER_DOMAIN_TERMS = [
    "candidate-jd matching",
    "candidate jd matching",
    "candidate corpus",
    "candidate sourcing",
    "recruiter-facing",
    "recruiter labels",
    "recruiter engagement",
    "recruiter-feedback",
    "recruiter feedback",
    "time-to-shortlist",
    "talent intelligence",
    "shortlist",
    "behavioral-signal integration",
]
GENERIC_RANKING_TERMS = [
    "content recommendation system",
    "discovery feed",
    "time spent per session",
    "7-day retention",
    "revenue-per-search",
    "customer support chatbot",
    "ticket resolution time",
    "churn prediction",
]
OWNERSHIP_TERMS = [
    "built",
    "owned",
    "led",
    "launched",
    "deployed",
    "shipped",
    "implemented",
    "designed",
    "scaled",
    "optimized",
    "productionized",
    "operated",
    "rollout",
    "rollouts",
    "migration",
    "migrations",
]


def _flatten_clusters(clusters: dict[str, list[str]]) -> list[str]:
    merged: list[str] = []
    for values in clusters.values():
        merged.extend(values)
    return merged


def _count_norm_hits(values: Iterable[str], phrases: list[str]) -> int:
    joined = " ".join(values)
    return count_phrase_hits(joined, phrases)


def _cluster_score(title_text: str, skills_text: str, history_text: str, combined_text: str, phrases: list[str]) -> float:
    if not phrases:
        return 0.0
    title_hits = count_phrase_hits(title_text, phrases)
    skill_hits = count_phrase_hits(skills_text, phrases)
    history_hits = count_phrase_hits(history_text, phrases)
    combined_hits = count_phrase_hits(combined_text, phrases)
    return clamp(
        (
            0.40 * min(history_hits, 3)
            + 0.28 * min(skill_hits, 3)
            + 0.18 * min(title_hits, 2)
            + 0.14 * min(combined_hits, 4)
        ) / 2.4,
        0.0,
        1.0,
    )


def _history_cluster_score(title_text: str, history_text: str, phrases: list[str]) -> float:
    if not phrases:
        return 0.0
    title_hits = count_phrase_hits(title_text, phrases)
    history_hits = count_phrase_hits(history_text, phrases)
    return clamp(
        (
            0.76 * min(history_hits, 4)
            + 0.24 * min(title_hits, 2)
        ) / 2.8,
        0.0,
        1.0,
    )


def _generic_title_specificity_score(title_text: str, target_titles: list[str], adjacent_titles: list[str]) -> float:
    if contains_any(title_text, target_titles):
        return 1.0
    if contains_any(title_text, adjacent_titles):
        return 0.55

    title_tokens = set(title_text.split())
    best_target_overlap = 0.0
    best_adjacent_overlap = 0.0
    for target in target_titles:
        target_tokens = set(target.split())
        if target_tokens:
            best_target_overlap = max(best_target_overlap, len(title_tokens & target_tokens) / len(target_tokens))
    for adjacent in adjacent_titles:
        adjacent_tokens = set(adjacent.split())
        if adjacent_tokens:
            best_adjacent_overlap = max(best_adjacent_overlap, len(title_tokens & adjacent_tokens) / len(adjacent_tokens))

    if best_target_overlap >= 0.66:
        return 0.85
    if best_adjacent_overlap >= 0.66:
        return 0.45
    if best_target_overlap >= 0.34:
        return 0.60
    if best_adjacent_overlap >= 0.34:
        return 0.30
    return 0.0


def _application_intent_score(applications_submitted_30d: float) -> float:
    if applications_submitted_30d <= 0:
        return 0.0
    if applications_submitted_30d == 1:
        return 0.50
    if applications_submitted_30d <= 8:
        return 1.0
    if applications_submitted_30d <= 12:
        return 0.85
    return 0.65


def _offer_closeability_score(offer_acceptance_rate: float) -> float:
    if offer_acceptance_rate < 0:
        return 0.50
    if offer_acceptance_rate < 0.20:
        return 0.20
    if offer_acceptance_rate < 0.35:
        return 0.45
    if offer_acceptance_rate < 0.60:
        return 0.75
    return 1.0


def build_feature_vector(candidate: NormalizedCandidate, spec: RoleSpec, reference_date: dt.date) -> FeatureVector:
    title_text = candidate.current_title_norm
    skills_text = " ".join(candidate.skills_norm)
    history_text = " ".join(join_nonempty([entry.title, entry.industry, entry.description]) for entry in candidate.career_history)
    combined_text = join_nonempty([candidate.profile_text, skills_text, history_text])

    target_titles = [normalize_text(t) for t in spec.target_titles]
    adjacent_titles = [normalize_text(t) for t in spec.adjacent_titles]
    negative_titles = [normalize_text(t) for t in spec.negative_titles]
    retrieval_terms = _flatten_clusters(spec.required_skill_clusters)
    adjacent_terms = _flatten_clusters(spec.adjacent_skill_clusters)
    infra_terms = spec.required_skill_clusters.get("infra", [])
    eval_terms = spec.required_skill_clusters.get("evaluation", [])

    title_match = 1.0 if contains_any(title_text, target_titles) else 0.0
    adjacent_title_match = 1.0 if contains_any(title_text, adjacent_titles) else 0.0
    negative_title_penalty = 0.35 if contains_any(title_text, negative_titles) else 0.0

    cluster_scores = {
        cluster_name: _cluster_score(title_text, skills_text, history_text, combined_text, phrases)
        for cluster_name, phrases in spec.required_skill_clusters.items()
    }
    history_cluster_scores = {
        cluster_name: _history_cluster_score(title_text, history_text, phrases)
        for cluster_name, phrases in spec.required_skill_clusters.items()
    }
    required_cluster_coverage_score = clamp(
        sum(1 for score in cluster_scores.values() if score >= 0.15) / max(len(cluster_scores), 1),
        0.0,
        1.0,
    )
    required_cluster_depth_score = clamp(
        sum(cluster_scores.values()) / max(len(cluster_scores), 1),
        0.0,
        1.0,
    )
    history_cluster_support_score = clamp(
        sum(history_cluster_scores.values()) / max(len(history_cluster_scores), 1),
        0.0,
        1.0,
    )
    top_cluster_scores = sorted(cluster_scores.values(), reverse=True)
    top_cluster_strength = clamp(sum(top_cluster_scores[:2]) / max(min(2, len(top_cluster_scores)), 1), 0.0, 1.0)
    generic_cluster_scale = float(spec.weights.get("hard_fit_cluster_scale", 1.0))
    systems_cluster_scale = float(spec.weights.get("systems_cluster_scale", generic_cluster_scale))
    generic_engineering_scale = float(spec.weights.get("engineering_cluster_scale", 1.0))
    retrieval_scale = float(spec.weights.get("retrieval_signal_scale", 1.0))

    retrieval_hits = count_phrase_hits(combined_text, retrieval_terms)
    llm_hits = count_phrase_hits(combined_text, spec.adjacent_skill_clusters.get("llm_adjacent", []))
    infra_hits = count_phrase_hits(combined_text, infra_terms)
    eval_hits = count_phrase_hits(combined_text, eval_terms)
    data_platform_hits = count_phrase_hits(combined_text, spec.adjacent_skill_clusters.get("data_platform", []))
    skill_hits = count_phrase_hits(skills_text, retrieval_terms)
    history_hits = count_phrase_hits(history_text, retrieval_terms)
    title_retrieval_hits = count_phrase_hits(title_text, retrieval_terms)
    production_history_hits = count_phrase_hits(history_text, PRODUCTION_RETRIEVAL_TERMS)
    weak_history_hits = count_phrase_hits(history_text, WEAK_RETRIEVAL_TERMS)
    recruiter_domain_hits = count_phrase_hits(history_text, RECRUITER_DOMAIN_TERMS)
    generic_ranking_hits = count_phrase_hits(history_text, GENERIC_RANKING_TERMS)
    ownership_history_hits = count_phrase_hits(history_text, OWNERSHIP_TERMS)
    ownership_profile_hits = count_phrase_hits(candidate.profile_text, OWNERSHIP_TERMS)

    retrieval_strength = clamp(
        0.70 * cluster_scores.get("retrieval", 0.0)
        + 0.20 * top_cluster_strength
        + 0.10 * clamp(min(data_platform_hits, 3) / 3.0, 0.0, 1.0),
        0.0,
        1.0,
    )
    production_retrieval_score = clamp(
        (0.65 * min(production_history_hits, 5) + 0.20 * min(eval_hits, 3) + 0.15 * min(infra_hits, 4)) / 3.8,
        0.0,
        1.0,
    )
    recruiter_domain_score = clamp((0.8 * min(recruiter_domain_hits, 4) + 0.2 * min(title_retrieval_hits, 2)) / 2.6, 0.0, 1.0)
    llm_strength = clamp(llm_hits / 5.0, 0.0, 1.0)
    search_infra_strength = clamp(0.75 * cluster_scores.get("infra", 0.0) + 0.25 * clamp(infra_hits / 4.0, 0.0, 1.0), 0.0, 1.0)
    evaluation_strength = clamp(0.75 * cluster_scores.get("evaluation", 0.0) + 0.25 * clamp(eval_hits / 3.0, 0.0, 1.0), 0.0, 1.0)
    title_specificity_score = _generic_title_specificity_score(title_text, target_titles, adjacent_titles)
    if contains_any(title_text, DIRECT_RETRIEVAL_TITLE_HINTS):
        title_specificity_score = max(title_specificity_score, 1.0)
    elif contains_any(title_text, SECONDARY_RETRIEVAL_TITLE_HINTS):
        title_specificity_score = max(title_specificity_score, 0.8)
    elif contains_any(title_text, ["data scientist", "senior data scientist"]):
        title_specificity_score = max(title_specificity_score, 0.55)
    if contains_any(title_text, RESEARCH_TITLE_HINTS) and not contains_any(title_text, DIRECT_RETRIEVAL_TITLE_HINTS):
        title_specificity_score = max(0.0, title_specificity_score - 0.15)

    product_history_hits = 0
    consulting_history_hits = 0
    for entry in candidate.career_history:
        if entry.industry in PRODUCT_INDUSTRIES:
            product_history_hits += 1
        if normalize_text(entry.company) in CONSULTING_COMPANIES or entry.industry == "it services":
            consulting_history_hits += 1
    current_company_norm = normalize_text(candidate.current_company)
    if current_company_norm in CONSULTING_COMPANIES:
        consulting_history_hits += 1

    product_background_score = clamp((product_history_hits + (candidate.current_industry in PRODUCT_INDUSTRIES)) / 3.0, 0.0, 1.0)
    consulting_penalty = 0.22 if consulting_history_hits >= max(2, len(candidate.career_history)) and product_history_hits == 0 else 0.0
    if consulting_history_hits and product_history_hits:
        consulting_penalty = min(consulting_penalty, 0.10)

    years_fit = smooth_peak(candidate.years_of_experience, spec.seniority_range[0], spec.seniority_range[1], spread=2.0)
    if candidate.years_of_experience and candidate.years_of_experience < spec.seniority_range[0]:
        years_fit = clamp(years_fit - 0.18, 0.0, 1.0)
    if candidate.years_of_experience and candidate.years_of_experience > spec.seniority_range[1] + 0.5:
        years_fit = clamp(years_fit - 0.08, 0.0, 1.0)
    python_or_backend = 1.0 if contains_any(combined_text, ["python", "backend", "microservices", "api", "production"]) else 0.0
    engineering_cluster_score = cluster_scores.get("engineering", 0.0)
    generic_engineering_score = clamp(
        0.45 * python_or_backend
        + 0.25 * engineering_cluster_score
        + 0.15 * cluster_scores.get("platform", 0.0)
        + 0.15 * cluster_scores.get("serving", 0.0),
        0.0,
        1.0,
    )
    ownership_language_score = clamp(
        (0.80 * min(ownership_history_hits, 6) + 0.20 * min(ownership_profile_hits, 4)) / 4.8,
        0.0,
        1.0,
    )
    cluster_delivery_score = clamp(
        0.34 * history_cluster_support_score
        + 0.24 * ownership_language_score
        + 0.18 * generic_engineering_score
        + 0.14 * required_cluster_depth_score
        + 0.10 * product_background_score,
        0.0,
        1.0,
    )

    technical_history_count = sum(
        1
        for entry in candidate.career_history
        if contains_any(entry.title_norm, TECHNICAL_TITLE_HINTS) or contains_any(entry.description, ["python", "ml", "search", "backend", "model", "retrieval"])
    )
    technical_progression = clamp(technical_history_count / max(1.0, min(3.0, len(candidate.career_history))), 0.0, 1.0)

    summary_quality = clamp(len(candidate.summary.split()) / 80.0, 0.0, 1.0)
    career_quality_score = (
        0.35 * technical_progression
        + 0.25 * product_background_score
        + 0.20 * summary_quality
        + 0.20 * clamp(candidate.profile_completeness / 100.0, 0.0, 1.0)
    )

    open_to_work = bool(candidate.behavioral_signals.get("open_to_work_flag"))
    recruiter_response_rate = float(candidate.behavioral_signals.get("recruiter_response_rate") or 0.0)
    response_time_hours = float(candidate.behavioral_signals.get("avg_response_time_hours") or 0.0)
    notice_days = float(candidate.behavioral_signals.get("notice_period_days") or 0.0)
    interview_completion_rate = float(candidate.behavioral_signals.get("interview_completion_rate") or 0.0)
    willing_to_relocate = bool(candidate.behavioral_signals.get("willing_to_relocate"))
    preferred_work_mode = normalize_text(str(candidate.behavioral_signals.get("preferred_work_mode") or ""))
    applications_submitted_30d = float(candidate.behavioral_signals.get("applications_submitted_30d") or 0.0)
    offer_acceptance_rate = float(candidate.behavioral_signals.get("offer_acceptance_rate", -1) or -1.0)
    verified_email = bool(candidate.behavioral_signals.get("verified_email"))
    verified_phone = bool(candidate.behavioral_signals.get("verified_phone"))
    linkedin_connected = bool(candidate.behavioral_signals.get("linkedin_connected"))
    last_active_days = days_since(candidate.behavioral_signals.get("last_active_date"), reference_date)
    last_active_score = 0.5
    if last_active_days is not None:
        last_active_score = clamp(1.0 - (last_active_days / 180.0), 0.0, 1.0)
    is_active = last_active_days is not None and last_active_days <= 120
    active_confidence = 0.0
    if last_active_days is not None:
        active_confidence = 1.0 if last_active_days <= 60 else (0.65 if last_active_days <= 120 else 0.0)

    application_intent_score = _application_intent_score(applications_submitted_30d)
    offer_closeability_score = _offer_closeability_score(offer_acceptance_rate)
    is_verified = verified_email and (verified_phone or linkedin_connected)
    identity_trust_score = clamp(
        0.45 * (1.0 if verified_email else 0.0)
        + 0.35 * (1.0 if verified_phone else 0.0)
        + 0.20 * (1.0 if linkedin_connected else 0.0),
        0.0,
        1.0,
    )
    has_positive_offer_signal = offer_acceptance_rate >= 0.35
    is_interested = (
        open_to_work
        or applications_submitted_30d >= 2
        or recruiter_response_rate >= 0.45
        or has_positive_offer_signal
    )
    interest_score = max(
        1.0 if open_to_work else 0.0,
        application_intent_score,
        clamp(recruiter_response_rate / 0.65, 0.0, 1.0),
        offer_closeability_score if offer_acceptance_rate >= 0 else 0.50,
    )
    outreach_readiness_score = clamp(
        0.38 * active_confidence
        + 0.34 * interest_score
        + 0.20 * identity_trust_score
        + 0.08 * offer_closeability_score,
        0.0,
        1.0,
    )
    is_outreach_eligible = is_active and is_verified and is_interested

    relocation_fit = 1.0
    preferred_cities = [normalize_text(city) for city in spec.location_policy.get("preferred_cities", [])]
    location_norm = normalize_text(candidate.location)
    if preferred_cities and not any(city in location_norm for city in preferred_cities):
        relocation_fit = 0.65 if willing_to_relocate else 0.35

    work_mode_bonus = 1.0 if not spec.location_policy.get("hybrid_preferred") or preferred_work_mode in {"hybrid", "flexible", ""} else 0.75
    notice_score = clamp(1.0 - (notice_days / 180.0), 0.0, 1.0)
    response_time_score = clamp(1.0 - (response_time_hours / 240.0), 0.0, 1.0)

    availability_score = (
        0.22 * (1.0 if open_to_work else 0.45)
        + 0.20 * recruiter_response_rate
        + 0.18 * last_active_score
        + 0.12 * response_time_score
        + 0.10 * interview_completion_rate
        + 0.10 * notice_score
        + 0.08 * relocation_fit
    )
    availability_score *= work_mode_bonus
    availability_score = 0.90 * availability_score + 0.10 * outreach_readiness_score

    behavior_multiplier = spec.behavioral_policy.get("base_multiplier", 1.0)
    behavior_multiplier += (availability_score - 0.5) * 0.28
    behavior_multiplier = clamp(
        behavior_multiplier,
        spec.behavioral_policy.get("min_multiplier", 0.82),
        spec.behavioral_policy.get("max_multiplier", 1.18),
    )

    non_technical_penalty = 0.0
    ai_skill_density = count_phrase_hits(skills_text, retrieval_terms + adjacent_terms)
    if negative_title_penalty and ai_skill_density >= int(spec.risk_rules.get("high_ai_skill_threshold", 4)):
        non_technical_penalty = 0.30

    consistency_penalty = 0.0
    short_advanced_skills = 0
    for skill in candidate.skill_records:
        proficiency = normalize_text(str(skill.get("proficiency") or ""))
        duration = float(skill.get("duration_months") or 0.0)
        name = normalize_text(str(skill.get("name") or ""))
        if proficiency in {"advanced", "expert"} and duration <= spec.risk_rules.get("short_skill_months_threshold", 8):
            if contains_any(name, retrieval_terms + adjacent_terms + spec.risk_rules.get("cv_terms", [])):
                short_advanced_skills += 1
    if short_advanced_skills >= 3:
        consistency_penalty += 0.18
    if candidate.years_of_experience >= 8 and negative_title_penalty and ai_skill_density >= 4:
        consistency_penalty += 0.10
    if contains_any(title_text, JUNIORITY_PENALTY_HINTS):
        consistency_penalty += 0.14
    if contains_any(title_text, RESEARCH_TITLE_HINTS) and retrieval_strength < 0.65:
        consistency_penalty += 0.08
    skill_inflation_penalty = 0.0
    if retrieval_strength >= 0.75 and production_retrieval_score < 0.35:
        skill_inflation_penalty += 0.10
    if weak_history_hits >= 2 and production_retrieval_score < 0.45:
        skill_inflation_penalty += 0.10
    if skill_hits >= 4 and history_hits <= 1:
        skill_inflation_penalty += 0.08
    generic_ranking_penalty = 0.0
    if generic_ranking_hits >= 2 and recruiter_domain_score < 0.20:
        generic_ranking_penalty += 0.03
    if production_retrieval_score >= 0.60 and recruiter_domain_score >= 0.35:
        generic_ranking_penalty = max(0.0, generic_ranking_penalty - 0.04)

    cv_heavy = count_phrase_hits(combined_text, spec.risk_rules.get("cv_terms", []))
    retrieval_without_ir = retrieval_hits == 0 and cv_heavy >= 2
    if retrieval_without_ir:
        consistency_penalty += 0.12

    hard_fit_score = (
        0.20 * title_match
        + 0.08 * adjacent_title_match
        + 0.18 * title_specificity_score
        + 0.16 * years_fit
        + 0.08 * required_cluster_coverage_score * generic_cluster_scale
        + 0.08 * top_cluster_strength * generic_cluster_scale
        + 0.14 * retrieval_strength * retrieval_scale
        + 0.06 * production_retrieval_score
        + 0.04 * recruiter_domain_score
        + 0.06 * generic_engineering_score * generic_engineering_scale
        + 0.10 * product_background_score
        - negative_title_penalty
        - consulting_penalty
    )
    hard_fit_score = clamp(hard_fit_score, 0.0, 1.0)

    systems_depth_score = clamp(
        0.12 * required_cluster_depth_score * systems_cluster_scale
        + 0.14 * top_cluster_strength * systems_cluster_scale
        + 0.12 * generic_engineering_score * generic_engineering_scale
        + 0.14 * retrieval_strength * retrieval_scale
        + 0.16 * production_retrieval_score
        + 0.08 * recruiter_domain_score
        + 0.16 * search_infra_strength
        + 0.14 * evaluation_strength
        + 0.10 * title_specificity_score,
        0.0,
        1.0,
    )

    positives: list[str] = []
    concerns: list[str] = []
    if retrieval_strength >= 0.65:
        positives.append("clear retrieval/search/recommendation evidence")
    elif llm_strength >= 0.65:
        positives.append("strong LLM-adjacent experience")
    if required_cluster_coverage_score >= 0.65:
        positives.append("multiple required JD skill clusters show up in experience")
    if generic_engineering_score >= 0.60:
        positives.append("production engineering signals align well with the role")
    if cluster_delivery_score >= 0.52:
        positives.append("career descriptions show delivered ownership in required skill areas")
    if production_retrieval_score >= 0.55:
        positives.append("career history shows shipped ranking/search ownership")
    if recruiter_domain_score >= 0.35:
        positives.append("experience is especially close to recruiter/candidate-matching search")
    if search_infra_strength >= 0.50:
        positives.append("search/vector infrastructure exposure")
    if evaluation_strength >= 0.34:
        positives.append("ranking or evaluation-system evidence")
    if title_specificity_score >= 0.95:
        positives.append("title is directly aligned to search/recommendation ownership")
    if title_match:
        positives.append(f"current title aligns with the role ({candidate.current_title})")
    elif adjacent_title_match:
        positives.append(f"adjacent technical title with transferable fit ({candidate.current_title})")
    if candidate.years_of_experience:
        positives.append(f"{candidate.years_of_experience:.1f} years of experience")
    if availability_score >= 0.72:
        positives.append("strong current hiring availability signals")
    if is_outreach_eligible:
        positives.append("passes outreach readiness gate")

    if consulting_penalty:
        concerns.append("career is weighted toward IT services / consulting")
    if non_technical_penalty:
        concerns.append("current job family looks non-technical relative to claimed AI skills")
    if notice_days >= 90:
        concerns.append(f"long notice period ({int(notice_days)} days)")
    if recruiter_response_rate <= 0.20:
        concerns.append("low recruiter response rate")
    if last_active_days is not None and last_active_days > 120:
        concerns.append("stale recent activity")
    if not is_active:
        concerns.append("not recently active enough for outreach")
    if not is_verified:
        concerns.append("identity/contact verification is incomplete")
    if not is_interested:
        concerns.append("interest signals are too weak for outreach")
    if applications_submitted_30d > 12 and recruiter_response_rate < 0.30 and offer_acceptance_rate >= 0 and offer_acceptance_rate < 0.20:
        concerns.append("high application volume pairs with weak response/closeability signals")
    if retrieval_without_ir:
        concerns.append("background leans toward CV/speech without enough IR/search evidence")
    if contains_any(title_text, JUNIORITY_PENALTY_HINTS):
        concerns.append("current title reads junior for a senior-level mandate")
    if candidate.years_of_experience and candidate.years_of_experience < spec.seniority_range[0]:
        concerns.append("years of experience sit below the preferred seniority band")
    if contains_any(title_text, RESEARCH_TITLE_HINTS) and retrieval_strength < 0.65:
        concerns.append("profile leans more research-heavy than shipping-heavy")
    if skill_inflation_penalty >= 0.10:
        concerns.append("retrieval fit seems driven more by listed skills than by shipped career evidence")
    if ownership_language_score < 0.12 and required_cluster_depth_score >= 0.55:
        concerns.append("required skills appear, but delivery/ownership evidence is lighter than ideal")
    if generic_ranking_penalty >= 0.06:
        concerns.append("ranking experience looks more generic than recruiter-search specific")
    if required_cluster_coverage_score < 0.35:
        concerns.append("coverage across the JD's required skill clusters looks thin")

    total_risk_penalty = clamp(
        non_technical_penalty + consulting_penalty + consistency_penalty + skill_inflation_penalty + generic_ranking_penalty,
        0.0,
        0.60,
    )

    semantic_hint_text = join_nonempty(
        [
            candidate.current_title,
            candidate.current_industry,
            " ".join(candidate.skills[:20]),
            " ".join(entry.description for entry in candidate.career_history[:3]),
        ]
    )

    return FeatureVector(
        candidate_id=candidate.candidate_id,
        hard_fit_score=hard_fit_score,
        systems_depth_score=systems_depth_score,
        career_quality_score=clamp(career_quality_score, 0.0, 1.0),
        availability_score=clamp(availability_score, 0.0, 1.0),
        outreach_readiness_score=outreach_readiness_score,
        is_outreach_eligible=is_outreach_eligible,
        is_active=is_active,
        is_verified=is_verified,
        is_interested=is_interested,
        behavior_multiplier=behavior_multiplier,
        risk_penalty=total_risk_penalty,
        title_match=title_match,
        adjacent_title_match=adjacent_title_match,
        negative_title_penalty=negative_title_penalty,
        title_specificity_score=title_specificity_score,
        required_cluster_coverage_score=required_cluster_coverage_score,
        required_cluster_depth_score=required_cluster_depth_score,
        history_cluster_support_score=history_cluster_support_score,
        ownership_language_score=ownership_language_score,
        cluster_delivery_score=cluster_delivery_score,
        generic_engineering_score=generic_engineering_score,
        retrieval_strength=retrieval_strength,
        production_retrieval_score=production_retrieval_score,
        recruiter_domain_score=recruiter_domain_score,
        llm_strength=llm_strength,
        search_infra_strength=search_infra_strength,
        evaluation_strength=evaluation_strength,
        product_background_score=product_background_score,
        consulting_penalty=consulting_penalty,
        non_technical_penalty=non_technical_penalty,
        consistency_penalty=consistency_penalty,
        skill_inflation_penalty=skill_inflation_penalty,
        generic_ranking_penalty=generic_ranking_penalty,
        semantic_hint_text=semantic_hint_text,
        positives=positives,
        concerns=concerns,
        evidence={
            "title": candidate.current_title,
            "company": candidate.current_company,
            "industry": candidate.current_industry,
            "years_of_experience": candidate.years_of_experience,
            "availability_score": round(availability_score, 4),
            "outreach_readiness_score": round(outreach_readiness_score, 4),
            "is_outreach_eligible": is_outreach_eligible,
            "is_active": is_active,
            "is_verified": is_verified,
            "is_interested": is_interested,
            "retrieval_strength": round(retrieval_strength, 4),
            "production_retrieval_score": round(production_retrieval_score, 4),
            "recruiter_domain_score": round(recruiter_domain_score, 4),
            "llm_strength": round(llm_strength, 4),
            "search_infra_strength": round(search_infra_strength, 4),
            "evaluation_strength": round(evaluation_strength, 4),
            "required_cluster_coverage_score": round(required_cluster_coverage_score, 4),
            "required_cluster_depth_score": round(required_cluster_depth_score, 4),
            "history_cluster_support_score": round(history_cluster_support_score, 4),
            "ownership_language_score": round(ownership_language_score, 4),
            "cluster_delivery_score": round(cluster_delivery_score, 4),
            "generic_engineering_score": round(generic_engineering_score, 4),
            "title_specificity_score": round(title_specificity_score, 4),
            "skill_inflation_penalty": round(skill_inflation_penalty, 4),
            "generic_ranking_penalty": round(generic_ranking_penalty, 4),
            "cluster_scores": {key: round(float(value), 4) for key, value in cluster_scores.items()},
            "skills": candidate.skills[:12],
            "concerns": concerns[:],
            "positives": positives[:],
            "behavior": {
                "open_to_work_flag": open_to_work,
                "recruiter_response_rate": recruiter_response_rate,
                "last_active_days": last_active_days,
                "notice_period_days": notice_days,
                "interview_completion_rate": interview_completion_rate,
                "applications_submitted_30d": applications_submitted_30d,
                "application_intent_score": round(application_intent_score, 4),
                "offer_acceptance_rate": offer_acceptance_rate,
                "offer_closeability_score": round(offer_closeability_score, 4),
                "verified_email": verified_email,
                "verified_phone": verified_phone,
                "linkedin_connected": linkedin_connected,
                "identity_trust_score": round(identity_trust_score, 4),
                "outreach_readiness_score": round(outreach_readiness_score, 4),
                "is_outreach_eligible": is_outreach_eligible,
                "is_active": is_active,
                "is_verified": is_verified,
                "is_interested": is_interested,
            },
        },
    )
