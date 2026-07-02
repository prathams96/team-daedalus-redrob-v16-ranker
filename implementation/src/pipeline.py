from __future__ import annotations

import argparse
import datetime as dt
import heapq
import json
import statistics
from pathlib import Path
from typing import Any

from src.config_loader import load_config_file
from src.feature_calibrator import FeatureCalibratedReranker
from src.features import build_feature_vector
from src.jd_parser import parse_jd
from src.normalizer import normalize_candidate
from src.pairwise_reranker import PairwisePreferenceReranker
from src.prototype_reranker import PrototypeLatentReranker
from src.scoring import compute_shortlist_refinement_score, compute_stage_a_score
from src.semantic import HybridSemanticReranker
from src.submission import sort_final_candidates, validate_submission_csv, write_submission
from src.text_utils import clamp
from src.types import RoleSpec, ScoredCandidate


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rank candidates for the Redrob hackathon.")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl")
    parser.add_argument("--jd", required=True, help="Path to job_description.md")
    parser.add_argument("--out", required=True, help="Path to output CSV")
    parser.add_argument("--config", default="", help="Optional YAML or JSON override config")
    parser.add_argument("--shortlist-k", type=int, default=1000, help="Shortlist size for Stage B reranking")
    parser.add_argument("--cross-encoder-top-k", type=int, default=100, help="Top-N shortlist slice for final cross-encoder reranking")
    parser.add_argument("--debug-topk", default="", help="Optional path to write shortlist debug JSON")
    parser.add_argument("--model-cache-dir", default="", help="Optional local model cache directory")
    parser.add_argument(
        "--reference-date",
        default="2026-07-02",
        help="ISO date used for recency features; fixed by default so submission reproduction is deterministic",
    )
    parser.add_argument(
        "--disable-aux-rerankers",
        action="store_true",
        help="Skip pseudo-label prototype, pairwise, and feature-calibrator rerankers for ablation runs",
    )
    parser.add_argument(
        "--validator",
        default=str(Path(__file__).resolve().parents[2] / "validate_submission.py"),
        help="Path to validator script",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    override = load_config_file(args.config) if args.config else {}
    spec = parse_jd(args.jd, override=override)
    candidates = shortlist_candidates(
        candidates_path=args.candidates,
        spec=spec,
        shortlist_k=args.shortlist_k,
        reference_date=dt.date.fromisoformat(args.reference_date),
    )
    reranked = rerank_shortlist(
        candidates=candidates,
        jd_text=Path(args.jd).read_text(encoding="utf-8"),
        spec=spec,
        model_cache_dir=args.model_cache_dir or None,
        cross_encoder_top_k=args.cross_encoder_top_k,
        disable_aux_rerankers=args.disable_aux_rerankers,
    )
    write_submission(args.out, sort_final_candidates(reranked)[:100])
    errors = validate_submission_csv(args.validator, args.out)
    if errors:
        raise SystemExit("Submission validation failed:\n- " + "\n- ".join(errors))
    if args.debug_topk:
        dump_debug_topk(args.debug_topk, reranked)
    print(f"Wrote valid submission to {args.out}")


def shortlist_candidates(
    candidates_path: str,
    spec: RoleSpec,
    shortlist_k: int,
    reference_date: dt.date | None = None,
) -> list[ScoredCandidate]:
    if reference_date is None:
        reference_date = dt.date.fromisoformat("2026-07-02")
    heap: list[tuple[float, str, ScoredCandidate]] = []
    with open(candidates_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            normalized = normalize_candidate(raw)
            features = build_feature_vector(normalized, spec, reference_date)
            stage_a_score = compute_stage_a_score(features, spec)
            scored = ScoredCandidate(
                candidate_id=normalized.candidate_id,
                normalized_candidate=normalized,
                features=features,
                stage_a_score=stage_a_score,
                semantic_score=0.0,
                cross_encoder_score=0.0,
                prototype_reranker_score=0.0,
                pairwise_reranker_score=0.0,
                feature_calibrator_score=0.0,
                auxiliary_gate_score=1.0,
                shortlist_refinement_score=0.0,
                behavior_multiplier=features.behavior_multiplier,
                risk_penalty=features.risk_penalty,
                final_score=stage_a_score,
                reasoning_facts=features.evidence.copy(),
            )
            item = (stage_a_score, normalized.candidate_id, scored)
            if len(heap) < shortlist_k:
                heapq.heappush(heap, item)
            else:
                if item[0] > heap[0][0] or (item[0] == heap[0][0] and item[1] < heap[0][1]):
                    heapq.heapreplace(heap, item)
    return [item[2] for item in sorted(heap, key=lambda row: (-row[0], row[1]))]


def rerank_shortlist(
    candidates: list[ScoredCandidate],
    jd_text: str,
    spec: RoleSpec,
    model_cache_dir: str | None,
    cross_encoder_top_k: int,
    disable_aux_rerankers: bool = False,
) -> list[ScoredCandidate]:
    reranker = HybridSemanticReranker(spec, model_cache_dir=model_cache_dir)
    semantic_scores = reranker.score(jd_text, candidates)
    stage_a_values = [candidate.stage_a_score for candidate in candidates]
    stage_a_min = min(stage_a_values) if stage_a_values else 0.0
    stage_a_max = max(stage_a_values) if stage_a_values else 1.0
    stage_a_span = max(stage_a_max - stage_a_min, 1e-9)
    weights = spec.weights
    prelim_weight_sum = max(
        weights["stage_b_stage_a"] + weights["stage_b_semantic"] + weights["stage_b_refinement"],
        1e-9,
    )

    for candidate, semantic_score in zip(candidates, semantic_scores):
        candidate.semantic_score = semantic_score
        candidate.shortlist_refinement_score = compute_shortlist_refinement_score(candidate.features, spec)
        normalized_stage_a = clamp((candidate.stage_a_score - stage_a_min) / stage_a_span, 0.0, 1.0)
        candidate.final_score = (
            weights["stage_b_stage_a"] * normalized_stage_a
            + weights["stage_b_semantic"] * candidate.semantic_score
            + weights["stage_b_refinement"] * candidate.shortlist_refinement_score
        ) / prelim_weight_sum

    prelim_sorted = sorted(candidates, key=lambda row: (-round(row.final_score, 8), row.candidate_id))
    top_cross_candidates = prelim_sorted[: min(cross_encoder_top_k, len(prelim_sorted))]
    cross_scores = reranker.cross_encoder_scores(jd_text, top_cross_candidates)
    cross_score_by_id = {candidate.candidate_id: score for candidate, score in zip(top_cross_candidates, cross_scores)}
    cross_scale = float(weights.get("stage_b_cross_encoder_scale", 1.0))

    for candidate in prelim_sorted:
        candidate.cross_encoder_score = cross_score_by_id.get(candidate.candidate_id, candidate.semantic_score)

    prototype_scale = float(weights.get("stage_b_prototype_scale", 1.0))
    if disable_aux_rerankers:
        prototype_scale = 0.0
        for candidate in prelim_sorted:
            candidate.prototype_reranker_score = 0.0
    else:
        prototype_reranker = PrototypeLatentReranker(spec)
        prototype_result = prototype_reranker.score(prelim_sorted)
        for candidate, prototype_score in zip(prelim_sorted, prototype_result.scores):
            candidate.prototype_reranker_score = prototype_score

    pairwise_scale = float(weights.get("stage_b_pairwise_scale", 1.0))
    if disable_aux_rerankers:
        pairwise_scale = 0.0
        for candidate in prelim_sorted:
            candidate.pairwise_reranker_score = 0.0
    else:
        pairwise_reranker = PairwisePreferenceReranker(spec)
        pairwise_result = pairwise_reranker.score(prelim_sorted)
        for candidate, pairwise_score in zip(prelim_sorted, pairwise_result.scores):
            candidate.pairwise_reranker_score = pairwise_score

    feature_calibrator_scale = float(weights.get("stage_b_feature_calibrator_scale", 1.0))
    if disable_aux_rerankers:
        feature_calibrator_scale = 0.0
        for candidate in prelim_sorted:
            candidate.feature_calibrator_score = 0.0
    else:
        feature_calibrator = FeatureCalibratedReranker(spec)
        feature_calibrator_result = feature_calibrator.score(prelim_sorted)
        feature_calibrator_scale = feature_calibrator_scale if feature_calibrator_result.enabled else 0.0
        for candidate, calibrator_score in zip(prelim_sorted, feature_calibrator_result.scores):
            candidate.feature_calibrator_score = calibrator_score

    auxiliary_profiles = _build_auxiliary_profiles(prelim_sorted, include_aux_rerankers=not disable_aux_rerankers)
    for candidate in prelim_sorted:
        normalized_stage_a = clamp((candidate.stage_a_score - stage_a_min) / stage_a_span, 0.0, 1.0)
        candidate.auxiliary_gate_score = _auxiliary_gate(
            candidate,
            normalized_stage_a,
            spec,
            auxiliary_profiles.get(candidate.candidate_id, {}),
        )
        candidate.final_score = _normalized_stage_b_score(
            spec,
            normalized_stage_a=normalized_stage_a,
            semantic_score=candidate.semantic_score,
            shortlist_refinement_score=candidate.shortlist_refinement_score,
            cross_encoder_score=candidate.cross_encoder_score,
            prototype_reranker_score=candidate.prototype_reranker_score,
            pairwise_reranker_score=candidate.pairwise_reranker_score,
            feature_calibrator_score=candidate.feature_calibrator_score,
            auxiliary_gate_score=candidate.auxiliary_gate_score,
            cross_scale=cross_scale,
            prototype_scale=prototype_scale,
            pairwise_scale=pairwise_scale,
            feature_calibrator_scale=feature_calibrator_scale,
        )
    return sort_final_candidates(prelim_sorted)


def _normalized_stage_b_score(
    spec: RoleSpec,
    *,
    normalized_stage_a: float,
    semantic_score: float,
    shortlist_refinement_score: float,
    cross_encoder_score: float,
    prototype_reranker_score: float,
    pairwise_reranker_score: float,
    feature_calibrator_score: float,
    auxiliary_gate_score: float,
    cross_scale: float,
    prototype_scale: float,
    pairwise_scale: float,
    feature_calibrator_scale: float,
) -> float:
    weights = spec.weights
    components = [
        (float(weights["stage_b_stage_a"]), normalized_stage_a),
        (float(weights["stage_b_semantic"]), semantic_score),
        (float(weights["stage_b_refinement"]), shortlist_refinement_score),
        (auxiliary_gate_score * float(weights.get("stage_b_cross_encoder", 0.0)) * cross_scale, cross_encoder_score),
        (
            auxiliary_gate_score * float(weights.get("stage_b_prototype_reranker", 0.0)) * prototype_scale,
            prototype_reranker_score,
        ),
        (
            auxiliary_gate_score * float(weights.get("stage_b_pairwise_reranker", 0.0)) * pairwise_scale,
            pairwise_reranker_score,
        ),
        (
            auxiliary_gate_score * float(weights.get("stage_b_feature_calibrator", 0.0)) * feature_calibrator_scale,
            feature_calibrator_score,
        ),
    ]
    numerator = sum(weight * score for weight, score in components if weight > 0)
    denominator = sum(weight for weight, _score in components if weight > 0)
    return clamp(numerator / max(denominator, 1e-9), 0.0, 1.0)


def dump_debug_topk(path: str, candidates: list[ScoredCandidate]) -> None:
    rows: list[dict[str, Any]] = []
    for rank, candidate in enumerate(candidates[:100], start=1):
        rows.append(
            {
                "rank": rank,
                "candidate_id": candidate.candidate_id,
                "stage_a_score": round(float(candidate.stage_a_score), 6),
                "semantic_score": round(float(candidate.semantic_score), 6),
                "cross_encoder_score": round(float(candidate.cross_encoder_score), 6),
                "prototype_reranker_score": round(float(candidate.prototype_reranker_score), 6),
                "pairwise_reranker_score": round(float(candidate.pairwise_reranker_score), 6),
                "feature_calibrator_score": round(float(candidate.feature_calibrator_score), 6),
                "auxiliary_gate_score": round(float(candidate.auxiliary_gate_score), 6),
                "shortlist_refinement_score": round(float(candidate.shortlist_refinement_score), 6),
                "final_score": round(float(candidate.final_score), 6),
                "positives": candidate.features.positives,
                "concerns": candidate.features.concerns,
                "evidence": candidate.features.evidence,
            }
        )
    Path(path).write_text(json.dumps(rows, indent=2), encoding="utf-8")


def _auxiliary_gate(
    candidate: ScoredCandidate,
    normalized_stage_a: float,
    spec: RoleSpec,
    auxiliary_profile: dict[str, float],
) -> float:
    weights = spec.weights
    retrieval_component = clamp(
        float(weights.get("aux_retrieval_scale", 1.0))
        * (0.70 * candidate.features.production_retrieval_score + 0.30 * candidate.features.recruiter_domain_score),
        0.0,
        1.0,
    )
    cluster_component = clamp(
        float(weights.get("aux_cluster_scale", 1.0))
        * (0.55 * candidate.features.required_cluster_coverage_score + 0.45 * candidate.features.required_cluster_depth_score),
        0.0,
        1.0,
    )
    engineering_component = clamp(
        float(weights.get("aux_engineering_scale", 1.0)) * candidate.features.generic_engineering_score,
        0.0,
        1.0,
    )
    classic_strength = clamp(
        0.36 * normalized_stage_a
        + 0.20 * candidate.shortlist_refinement_score
        + 0.12 * candidate.features.title_specificity_score
        + 0.12 * max(retrieval_component, cluster_component)
        + 0.10 * engineering_component
        + 0.10 * candidate.features.title_match,
        0.0,
        1.0,
    )
    agreement_values = list(auxiliary_profile.values())
    agreement = _score_agreement(agreement_values, float(weights.get("aux_gate_dispersion_scale", 0.22)))
    gate_signal = (
        float(weights.get("aux_gate_agreement_weight", 0.60)) * agreement
        + float(weights.get("aux_gate_ambiguity_weight", 0.40)) * (1.0 - classic_strength)
    )
    minimum = float(weights.get("aux_gate_min", 0.45))
    maximum = float(weights.get("aux_gate_max", 1.0))
    return clamp(minimum + (maximum - minimum) * gate_signal, minimum, maximum)


def _score_agreement(values: list[float], dispersion_scale: float) -> float:
    if not values:
        return 0.0
    dispersion = statistics.pstdev(float(value) for value in values)
    return clamp(1.0 - (dispersion / max(dispersion_scale, 1e-9)), 0.0, 1.0)


def _build_auxiliary_profiles(
    candidates: list[ScoredCandidate],
    *,
    include_aux_rerankers: bool = True,
) -> dict[str, dict[str, float]]:
    profiles = {candidate.candidate_id: {} for candidate in candidates}
    score_keys = {
        "semantic_rank": "semantic_score",
        "cross_rank": "cross_encoder_score",
    }
    if include_aux_rerankers:
        score_keys.update(
            {
                "prototype_rank": "prototype_reranker_score",
                "pairwise_rank": "pairwise_reranker_score",
                "feature_calibrator_rank": "feature_calibrator_score",
            }
        )
    for profile_key, score_attr in score_keys.items():
        for candidate_id, normalized_rank in _normalized_rank_map(candidates, score_attr).items():
            profiles[candidate_id][profile_key] = normalized_rank
    return profiles


def _normalized_rank_map(candidates: list[ScoredCandidate], score_attr: str) -> dict[str, float]:
    if not candidates:
        return {}
    ordered = sorted(
        candidates,
        key=lambda candidate: (-float(getattr(candidate, score_attr)), candidate.candidate_id),
    )
    if len(ordered) == 1:
        return {ordered[0].candidate_id: 1.0}
    denominator = max(len(ordered) - 1, 1)
    return {
        candidate.candidate_id: 1.0 - (index / denominator)
        for index, candidate in enumerate(ordered)
    }
