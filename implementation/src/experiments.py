from __future__ import annotations

import copy
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

from src.config_loader import load_config_file
from src.jd_parser import parse_jd
from src.pipeline import rerank_shortlist, shortlist_candidates
from src.types import ScoredCandidate

ANCHOR_LABELS = ("Strong Fit", "Borderline", "Clear No", "Honeypot/Trap")
RELEVANCE_BY_LABEL = {
    "Strong Fit": 3.0,
    "Borderline": 1.0,
    "Clear No": 0.0,
    "Honeypot/Trap": -1.0,
}


def compare_aux_reranker_ablation(
    *,
    candidates_path: str,
    jd_path: str,
    config_path: str,
    shortlist_k: int,
    cross_encoder_top_k: int,
    model_cache_dir: str | None,
    top_k: int = 100,
) -> dict[str, Any]:
    spec = parse_jd(jd_path, override=load_config_file(config_path) if config_path else {})
    jd_text = Path(jd_path).read_text(encoding="utf-8")

    start = time.perf_counter()
    shortlisted = shortlist_candidates(candidates_path, spec, shortlist_k)
    shortlist_seconds = time.perf_counter() - start

    baseline_start = time.perf_counter()
    baseline = rerank_shortlist(
        candidates=copy.deepcopy(shortlisted),
        jd_text=jd_text,
        spec=spec,
        model_cache_dir=model_cache_dir,
        cross_encoder_top_k=cross_encoder_top_k,
        disable_aux_rerankers=False,
    )
    baseline_seconds = time.perf_counter() - baseline_start

    ablation_start = time.perf_counter()
    ablation = rerank_shortlist(
        candidates=copy.deepcopy(shortlisted),
        jd_text=jd_text,
        spec=spec,
        model_cache_dir=model_cache_dir,
        cross_encoder_top_k=cross_encoder_top_k,
        disable_aux_rerankers=True,
    )
    ablation_seconds = time.perf_counter() - ablation_start

    return compare_ranked_lists(
        baseline=baseline,
        ablation=ablation,
        top_k=top_k,
        timings={
            "shortlist_seconds": shortlist_seconds,
            "baseline_rerank_seconds": baseline_seconds,
            "ablation_rerank_seconds": ablation_seconds,
            "baseline_total_seconds": shortlist_seconds + baseline_seconds,
            "ablation_total_seconds": shortlist_seconds + ablation_seconds,
        },
    )


def compare_ranked_lists(
    *,
    baseline: list[ScoredCandidate],
    ablation: list[ScoredCandidate],
    top_k: int = 100,
    timings: dict[str, float] | None = None,
) -> dict[str, Any]:
    baseline_top = baseline[:top_k]
    ablation_top = ablation[:top_k]
    baseline_ranks = _rank_map(baseline_top)
    ablation_ranks = _rank_map(ablation_top)
    overlap_ids = sorted(set(baseline_ranks) & set(ablation_ranks))
    top_10_baseline = {candidate.candidate_id for candidate in baseline[:10]}
    top_10_ablation = {candidate.candidate_id for candidate in ablation[:10]}

    return {
        "top_k": top_k,
        "overlap_at_k": round(len(overlap_ids) / max(top_k, 1), 4),
        "overlap_count": len(overlap_ids),
        "rank_correlation_on_overlap": round(_spearman_overlap(baseline_ranks, ablation_ranks, overlap_ids), 4),
        "top_10_added": sorted(top_10_ablation - top_10_baseline),
        "top_10_removed": sorted(top_10_baseline - top_10_ablation),
        "top_movers": _top_movers(baseline, ablation, top_k=top_k, limit=20),
        "component_averages": {
            "baseline": _component_averages(baseline_top),
            "ablation": _component_averages(ablation_top),
        },
        "trap_risk_proxies": {
            "baseline": _trap_risk_proxy(baseline_top),
            "ablation": _trap_risk_proxy(ablation_top),
        },
        "timings": {key: round(value, 3) for key, value in (timings or {}).items()},
        "top_candidates": {
            "baseline": _top_candidate_summary(baseline_top[:10]),
            "ablation": _top_candidate_summary(ablation_top[:10]),
        },
    }


def export_anchor_set(
    *,
    candidates_path: str,
    jd_path: str,
    config_path: str,
    out_path: str,
    labels_out_path: str,
    shortlist_k: int,
    cross_encoder_top_k: int,
    model_cache_dir: str | None,
    size: int = 200,
) -> dict[str, Any]:
    spec = parse_jd(jd_path, override=load_config_file(config_path) if config_path else {})
    jd_text = Path(jd_path).read_text(encoding="utf-8")
    shortlisted = shortlist_candidates(candidates_path, spec, shortlist_k)
    ranked = rerank_shortlist(
        candidates=shortlisted,
        jd_text=jd_text,
        spec=spec,
        model_cache_dir=model_cache_dir,
        cross_encoder_top_k=cross_encoder_top_k,
        disable_aux_rerankers=False,
    )

    bucket_sizes = _anchor_bucket_sizes(size)
    selected: list[tuple[str, int, ScoredCandidate]] = []
    seen: set[str] = set()

    _append_rank_slice(selected, seen, "top_100", ranked, 1, 100, bucket_sizes["top_100"])
    _append_rank_slice(selected, seen, "ranks_101_500", ranked, 101, 500, bucket_sizes["ranks_101_500"])
    _append_rank_slice(selected, seen, "ranks_501_1000", ranked, 501, 1000, bucket_sizes["ranks_501_1000"])
    _append_trap_candidates(selected, seen, ranked, bucket_sizes["trap_keyword"])

    if len(selected) < size:
        for rank, candidate in enumerate(ranked, start=1):
            if candidate.candidate_id in seen:
                continue
            selected.append(("backfill", rank, candidate))
            seen.add(candidate.candidate_id)
            if len(selected) >= size:
                break

    selected = selected[:size]
    _write_anchor_review_csv(out_path, selected)
    _write_anchor_labels_csv(labels_out_path, selected)
    return {
        "size": len(selected),
        "review_path": out_path,
        "labels_path": labels_out_path,
        "bucket_counts": _count_buckets(selected),
    }


def evaluate_anchor_labels(
    *,
    ranked_path: str,
    labels_path: str,
    out_path: str | None = None,
) -> dict[str, Any]:
    ranked = load_ranked_ids(ranked_path)
    labels = load_anchor_labels(labels_path)
    ranked_labeled = [(candidate_id, rank) for candidate_id, rank in ranked if candidate_id in labels]

    metrics = {
        "ranked_path": ranked_path,
        "labels_path": labels_path,
        "label_counts": _label_counts(labels),
        "labeled_candidates_in_ranking": len(ranked_labeled),
        "coverage_at_100": round(_coverage_at_k(ranked, labels, 100), 4),
        "strong_fit_precision_at_10": round(_precision_at_k(ranked, labels, 10, {"Strong Fit"}), 4),
        "strong_or_borderline_precision_at_50": round(
            _precision_at_k(ranked, labels, 50, {"Strong Fit", "Borderline"}),
            4,
        ),
        "strong_or_borderline_precision_at_100": round(
            _precision_at_k(ranked, labels, 100, {"Strong Fit", "Borderline"}),
            4,
        ),
        "honeypot_trap_count_at_100": _count_label_at_k(ranked, labels, 100, "Honeypot/Trap"),
        "ndcg_at_10": round(_ndcg_at_k(ranked, labels, 10), 4),
        "ndcg_at_50": round(_ndcg_at_k(ranked, labels, 50), 4),
        "ndcg_at_100": round(_ndcg_at_k(ranked, labels, 100), 4),
    }
    if out_path:
        Path(out_path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def load_ranked_ids(path: str) -> list[tuple[str, int]]:
    if path.endswith(".json"):
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(rows, dict):
            rows = rows.get("rows") or rows.get("ranked") or rows.get("candidates") or []
        return [
            (str(row["candidate_id"]), int(row.get("rank", index)))
            for index, row in enumerate(rows, start=1)
            if isinstance(row, dict) and row.get("candidate_id")
        ]

    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [
            (str(row["candidate_id"]), int(row.get("rank") or index))
            for index, row in enumerate(reader, start=1)
            if row.get("candidate_id")
        ]


def load_anchor_labels(path: str) -> dict[str, str]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        labels: dict[str, str] = {}
        for row in reader:
            candidate_id = str(row.get("candidate_id") or "")
            label = str(row.get("label") or "").strip()
            if candidate_id and label in ANCHOR_LABELS:
                labels[candidate_id] = label
        return labels


def _rank_map(candidates: list[ScoredCandidate]) -> dict[str, int]:
    return {candidate.candidate_id: index for index, candidate in enumerate(candidates, start=1)}


def _spearman_overlap(baseline_ranks: dict[str, int], ablation_ranks: dict[str, int], overlap_ids: list[str]) -> float:
    if len(overlap_ids) < 2:
        return 1.0 if overlap_ids else 0.0
    xs = [baseline_ranks[candidate_id] for candidate_id in overlap_ids]
    ys = [ablation_ranks[candidate_id] for candidate_id in overlap_ids]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    denom_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    denom_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    return numerator / max(denom_x * denom_y, 1e-9)


def _top_movers(
    baseline: list[ScoredCandidate],
    ablation: list[ScoredCandidate],
    *,
    top_k: int,
    limit: int,
) -> list[dict[str, Any]]:
    missing_rank = top_k + 1
    baseline_ranks = _rank_map(baseline[:top_k])
    ablation_ranks = _rank_map(ablation[:top_k])
    candidates_by_id = {candidate.candidate_id: candidate for candidate in baseline[:top_k] + ablation[:top_k]}
    movers = []
    for candidate_id in sorted(set(baseline_ranks) | set(ablation_ranks)):
        before = baseline_ranks.get(candidate_id, missing_rank)
        after = ablation_ranks.get(candidate_id, missing_rank)
        delta = before - after
        if delta == 0:
            continue
        candidate = candidates_by_id[candidate_id]
        movers.append(
            {
                "candidate_id": candidate_id,
                "baseline_rank": before if before != missing_rank else None,
                "ablation_rank": after if after != missing_rank else None,
                "rank_delta_positive_is_up": delta,
                "title": candidate.normalized_candidate.current_title,
                "company": candidate.normalized_candidate.current_company,
            }
        )
    return sorted(movers, key=lambda row: (-abs(int(row["rank_delta_positive_is_up"])), row["candidate_id"]))[:limit]


def _component_averages(candidates: list[ScoredCandidate]) -> dict[str, float]:
    if not candidates:
        return {}
    fields = [
        "final_score",
        "stage_a_score",
        "semantic_score",
        "cross_encoder_score",
        "prototype_reranker_score",
        "pairwise_reranker_score",
        "feature_calibrator_score",
        "auxiliary_gate_score",
        "shortlist_refinement_score",
    ]
    return {
        field: round(sum(float(getattr(candidate, field)) for candidate in candidates) / len(candidates), 4)
        for field in fields
    }


def _trap_risk_proxy(candidates: list[ScoredCandidate]) -> dict[str, float]:
    if not candidates:
        return {}
    high_risk = sum(1 for candidate in candidates if candidate.features.risk_penalty >= 0.25)
    skill_inflated = sum(1 for candidate in candidates if candidate.features.skill_inflation_penalty > 0)
    consistency_risk = sum(1 for candidate in candidates if candidate.features.consistency_penalty > 0)
    non_technical = sum(1 for candidate in candidates if candidate.features.non_technical_penalty > 0)
    return {
        "high_risk_rate": round(high_risk / len(candidates), 4),
        "skill_inflation_rate": round(skill_inflated / len(candidates), 4),
        "consistency_risk_rate": round(consistency_risk / len(candidates), 4),
        "non_technical_rate": round(non_technical / len(candidates), 4),
        "avg_risk_penalty": round(sum(candidate.features.risk_penalty for candidate in candidates) / len(candidates), 4),
    }


def _top_candidate_summary(candidates: list[ScoredCandidate]) -> list[dict[str, Any]]:
    return [
        {
            "rank": index,
            "candidate_id": candidate.candidate_id,
            "title": candidate.normalized_candidate.current_title,
            "company": candidate.normalized_candidate.current_company,
            "score": round(float(candidate.final_score), 6),
        }
        for index, candidate in enumerate(candidates, start=1)
    ]


def _anchor_bucket_sizes(size: int) -> dict[str, int]:
    top_100 = round(size * 0.30)
    ranks_101_500 = round(size * 0.30)
    ranks_501_1000 = round(size * 0.25)
    trap_keyword = size - top_100 - ranks_101_500 - ranks_501_1000
    return {
        "top_100": top_100,
        "ranks_101_500": ranks_101_500,
        "ranks_501_1000": ranks_501_1000,
        "trap_keyword": trap_keyword,
    }


def _append_rank_slice(
    selected: list[tuple[str, int, ScoredCandidate]],
    seen: set[str],
    bucket: str,
    ranked: list[ScoredCandidate],
    start_rank: int,
    end_rank: int,
    count: int,
) -> None:
    for rank, candidate in enumerate(ranked[start_rank - 1 : end_rank], start=start_rank):
        if candidate.candidate_id in seen:
            continue
        selected.append((bucket, rank, candidate))
        seen.add(candidate.candidate_id)
        if sum(1 for row in selected if row[0] == bucket) >= count:
            break


def _append_trap_candidates(
    selected: list[tuple[str, int, ScoredCandidate]],
    seen: set[str],
    ranked: list[ScoredCandidate],
    count: int,
) -> None:
    ranked_with_positions = list(enumerate(ranked, start=1))
    trap_like = sorted(
        ranked_with_positions,
        key=lambda row: (
            -row[1].features.risk_penalty,
            -row[1].features.skill_inflation_penalty,
            -row[1].features.consistency_penalty,
            -row[1].features.non_technical_penalty,
            row[0],
        ),
    )
    for rank, candidate in trap_like:
        if candidate.candidate_id in seen:
            continue
        if (
            candidate.features.risk_penalty < 0.12
            and candidate.features.skill_inflation_penalty <= 0
            and candidate.features.consistency_penalty <= 0
            and candidate.features.non_technical_penalty <= 0
        ):
            continue
        selected.append(("trap_keyword", rank, candidate))
        seen.add(candidate.candidate_id)
        if sum(1 for row in selected if row[0] == "trap_keyword") >= count:
            break


def _write_anchor_review_csv(path: str, selected: list[tuple[str, int, ScoredCandidate]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "candidate_id",
                "suggested_rank",
                "sampling_bucket",
                "title",
                "company",
                "years_experience",
                "final_score",
                "stage_a_score",
                "semantic_score",
                "risk_penalty",
                "positives",
                "concerns",
                "semantic_hint_text",
            ],
        )
        writer.writeheader()
        for bucket, rank, candidate in selected:
            writer.writerow(
                {
                    "candidate_id": candidate.candidate_id,
                    "suggested_rank": rank,
                    "sampling_bucket": bucket,
                    "title": candidate.normalized_candidate.current_title,
                    "company": candidate.normalized_candidate.current_company,
                    "years_experience": candidate.normalized_candidate.years_of_experience,
                    "final_score": f"{candidate.final_score:.6f}",
                    "stage_a_score": f"{candidate.stage_a_score:.6f}",
                    "semantic_score": f"{candidate.semantic_score:.6f}",
                    "risk_penalty": f"{candidate.risk_penalty:.6f}",
                    "positives": " | ".join(candidate.features.positives),
                    "concerns": " | ".join(candidate.features.concerns),
                    "semantic_hint_text": candidate.features.semantic_hint_text[:1200],
                }
            )


def _write_anchor_labels_csv(path: str, selected: list[tuple[str, int, ScoredCandidate]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["candidate_id", "label", "notes"])
        writer.writeheader()
        for _bucket, _rank, candidate in selected:
            writer.writerow({"candidate_id": candidate.candidate_id, "label": "", "notes": ""})


def _count_buckets(selected: list[tuple[str, int, ScoredCandidate]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for bucket, _rank, _candidate in selected:
        counts[bucket] = counts.get(bucket, 0) + 1
    return counts


def _label_counts(labels: dict[str, str]) -> dict[str, int]:
    return {label: sum(1 for value in labels.values() if value == label) for label in ANCHOR_LABELS}


def _coverage_at_k(ranked: list[tuple[str, int]], labels: dict[str, str], k: int) -> float:
    top_ids = [candidate_id for candidate_id, _rank in ranked[:k]]
    return sum(1 for candidate_id in top_ids if candidate_id in labels) / max(min(k, len(top_ids)), 1)


def _precision_at_k(ranked: list[tuple[str, int]], labels: dict[str, str], k: int, positive_labels: set[str]) -> float:
    top_labeled = [candidate_id for candidate_id, _rank in ranked[:k] if candidate_id in labels]
    if not top_labeled:
        return 0.0
    positives = sum(1 for candidate_id in top_labeled if labels[candidate_id] in positive_labels)
    return positives / len(top_labeled)


def _count_label_at_k(ranked: list[tuple[str, int]], labels: dict[str, str], k: int, label: str) -> int:
    return sum(1 for candidate_id, _rank in ranked[:k] if labels.get(candidate_id) == label)


def _ndcg_at_k(ranked: list[tuple[str, int]], labels: dict[str, str], k: int) -> float:
    gains = [max(RELEVANCE_BY_LABEL.get(labels.get(candidate_id, ""), 0.0), 0.0) for candidate_id, _rank in ranked[:k]]
    dcg = _discounted_gain(gains)
    ideal_gains = sorted((max(RELEVANCE_BY_LABEL[label], 0.0) for label in labels.values()), reverse=True)[:k]
    ideal = _discounted_gain(ideal_gains)
    return dcg / max(ideal, 1e-9)


def _discounted_gain(gains: list[float]) -> float:
    return sum((2**gain - 1.0) / math.log2(index + 2) for index, gain in enumerate(gains))
