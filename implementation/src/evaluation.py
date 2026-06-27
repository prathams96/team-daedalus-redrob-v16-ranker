from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config_loader import load_config_file
from src.jd_parser import parse_jd
from src.pipeline import rerank_shortlist, shortlist_candidates
from src.text_utils import clamp, contains_any, count_phrase_hits
from src.types import RoleSpec, ScoredCandidate


@dataclass(slots=True)
class RolePack:
    name: str
    jd_path: str
    config_path: str


def discover_role_packs(roles_dir: str) -> list[RolePack]:
    root = Path(roles_dir)
    packs: list[RolePack] = []
    for jd_path in sorted(root.glob("*.md")):
        config_path = jd_path.with_suffix(".yaml")
        if not config_path.exists():
            config_path = jd_path.with_suffix(".json")
        if not config_path.exists():
            continue
        packs.append(
            RolePack(
                name=jd_path.stem,
                jd_path=str(jd_path),
                config_path=str(config_path),
            )
        )
    return packs


def evaluate_role_pack(
    *,
    candidates_path: str,
    role_pack: RolePack,
    shortlist_k: int,
    top_k: int,
    cross_encoder_top_k: int,
    model_cache_dir: str | None,
    disable_aux_rerankers: bool = False,
) -> dict[str, Any]:
    override = load_config_file(role_pack.config_path)
    spec = parse_jd(role_pack.jd_path, override=override)
    candidates = shortlist_candidates(
        candidates_path=candidates_path,
        spec=spec,
        shortlist_k=shortlist_k,
    )
    jd_text = Path(role_pack.jd_path).read_text(encoding="utf-8")
    reranked = rerank_shortlist(
        candidates=candidates,
        jd_text=jd_text,
        spec=spec,
        model_cache_dir=model_cache_dir,
        cross_encoder_top_k=cross_encoder_top_k,
        disable_aux_rerankers=disable_aux_rerankers,
    )
    summary = summarize_role_results(spec, reranked, top_k=top_k)
    return {
        "role_pack": role_pack.name,
        "jd_path": role_pack.jd_path,
        "config_path": role_pack.config_path,
        "summary": summary,
    }


def summarize_role_results(spec: RoleSpec, ranked: list[ScoredCandidate], top_k: int) -> dict[str, Any]:
    rows = ranked[:top_k]
    if not rows:
        return {
            "top_k": top_k,
            "role_alignment_proxy": 0.0,
            "top_titles": [],
        }

    cluster_doc_rates: dict[str, float] = {}
    cluster_hit_averages: dict[str, float] = {}
    cluster_counts_per_candidate = [_cluster_hit_count(candidate, spec) for candidate in rows]
    required_cluster_threshold = 1 if len(spec.required_skill_clusters) <= 2 else 2

    for cluster_name, phrases in spec.required_skill_clusters.items():
        hits = [count_phrase_hits(candidate.features.semantic_hint_text, phrases) for candidate in rows]
        cluster_doc_rates[cluster_name] = round(sum(1 for value in hits if value > 0) / len(rows), 4)
        cluster_hit_averages[cluster_name] = round(float(sum(min(value, 3) / 3.0 for value in hits) / len(rows)), 4)

    proxy_fit_rate = sum(
        1
        for candidate, cluster_count in zip(rows, cluster_counts_per_candidate)
        if _is_proxy_fit(candidate, cluster_count, required_cluster_threshold)
    ) / len(rows)
    strong_fit_rate = sum(
        1
        for candidate, cluster_count in zip(rows, cluster_counts_per_candidate)
        if _is_strong_proxy_fit(candidate, cluster_count, required_cluster_threshold)
    ) / len(rows)

    avg_cluster_doc_rate = sum(cluster_doc_rates.values()) / max(len(cluster_doc_rates), 1)
    avg_cluster_hit_average = sum(cluster_hit_averages.values()) / max(len(cluster_hit_averages), 1)
    title_match_rate = sum(candidate.features.title_match for candidate in rows) / len(rows)
    adjacent_title_rate = sum(candidate.features.adjacent_title_match for candidate in rows) / len(rows)
    negative_title_rate = sum(1 for candidate in rows if candidate.features.negative_title_penalty > 0) / len(rows)
    avg_risk_penalty = sum(candidate.features.risk_penalty for candidate in rows) / len(rows)
    avg_availability = sum(candidate.features.availability_score for candidate in rows) / len(rows)

    role_alignment_proxy = clamp(
        0.28 * proxy_fit_rate
        + 0.24 * strong_fit_rate
        + 0.18 * avg_cluster_doc_rate
        + 0.12 * avg_cluster_hit_average
        + 0.08 * title_match_rate
        + 0.06 * adjacent_title_rate
        + 0.04 * avg_availability
        - 0.10 * negative_title_rate
        - 0.10 * avg_risk_penalty,
        0.0,
        1.0,
    )

    top_titles = Counter(candidate.normalized_candidate.current_title for candidate in rows[: min(15, len(rows))]).most_common(5)
    return {
        "top_k": top_k,
        "title_match_rate": round(float(title_match_rate), 4),
        "adjacent_title_rate": round(float(adjacent_title_rate), 4),
        "negative_title_rate": round(float(negative_title_rate), 4),
        "proxy_fit_rate": round(float(proxy_fit_rate), 4),
        "strong_fit_rate": round(float(strong_fit_rate), 4),
        "avg_cluster_doc_rate": round(float(avg_cluster_doc_rate), 4),
        "avg_cluster_hit_average": round(float(avg_cluster_hit_average), 4),
        "avg_availability_score": round(float(avg_availability), 4),
        "avg_risk_penalty": round(float(avg_risk_penalty), 4),
        "avg_final_score": round(float(sum(candidate.final_score for candidate in rows) / len(rows)), 4),
        "avg_stage_a_score": round(float(sum(candidate.stage_a_score for candidate in rows) / len(rows)), 4),
        "avg_semantic_score": round(float(sum(candidate.semantic_score for candidate in rows) / len(rows)), 4),
        "avg_cross_encoder_score": round(float(sum(candidate.cross_encoder_score for candidate in rows) / len(rows)), 4),
        "avg_prototype_reranker_score": round(float(sum(candidate.prototype_reranker_score for candidate in rows) / len(rows)), 4),
        "avg_pairwise_reranker_score": round(float(sum(candidate.pairwise_reranker_score for candidate in rows) / len(rows)), 4),
        "avg_feature_calibrator_score": round(float(sum(candidate.feature_calibrator_score for candidate in rows) / len(rows)), 4),
        "role_alignment_proxy": round(float(role_alignment_proxy), 4),
        "cluster_doc_rates": cluster_doc_rates,
        "cluster_hit_averages": cluster_hit_averages,
        "top_titles": top_titles,
        "top_candidates": [
            {
                "rank": index,
                "candidate_id": candidate.candidate_id,
                "title": candidate.normalized_candidate.current_title,
                "company": candidate.normalized_candidate.current_company,
                "score": round(float(candidate.final_score), 6),
            }
            for index, candidate in enumerate(rows[:10], start=1)
        ],
    }


def aggregate_role_evaluations(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        return {"roles": 0}
    summaries = [result["summary"] for result in results]
    return {
        "roles": len(results),
        "avg_role_alignment_proxy": round(float(sum(summary["role_alignment_proxy"] for summary in summaries) / len(summaries)), 4),
        "avg_proxy_fit_rate": round(float(sum(summary["proxy_fit_rate"] for summary in summaries) / len(summaries)), 4),
        "avg_strong_fit_rate": round(float(sum(summary["strong_fit_rate"] for summary in summaries) / len(summaries)), 4),
        "avg_cluster_doc_rate": round(float(sum(summary["avg_cluster_doc_rate"] for summary in summaries) / len(summaries)), 4),
        "avg_negative_title_rate": round(float(sum(summary["negative_title_rate"] for summary in summaries) / len(summaries)), 4),
        "avg_risk_penalty": round(float(sum(summary["avg_risk_penalty"] for summary in summaries) / len(summaries)), 4),
    }


def _cluster_hit_count(candidate: ScoredCandidate, spec: RoleSpec) -> int:
    return sum(
        1
        for phrases in spec.required_skill_clusters.values()
        if count_phrase_hits(candidate.features.semantic_hint_text, phrases) > 0
    )


def _is_proxy_fit(candidate: ScoredCandidate, cluster_count: int, required_cluster_threshold: int) -> bool:
    return (
        (candidate.features.title_match > 0 or candidate.features.adjacent_title_match > 0)
        and cluster_count >= required_cluster_threshold
        and candidate.features.risk_penalty <= 0.25
    )


def _is_strong_proxy_fit(candidate: ScoredCandidate, cluster_count: int, required_cluster_threshold: int) -> bool:
    return (
        candidate.features.title_match > 0
        and cluster_count >= required_cluster_threshold
        and candidate.features.risk_penalty <= 0.18
        and candidate.features.negative_title_penalty <= 0
    )
