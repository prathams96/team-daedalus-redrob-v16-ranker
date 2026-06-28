from __future__ import annotations

from dataclasses import dataclass

from src.text_utils import clamp
from src.types import RoleSpec, ScoredCandidate


def _maybe_import_sklearn():
    try:
        from sklearn.ensemble import RandomForestClassifier  # type: ignore

        return RandomForestClassifier
    except Exception:
        return None


@dataclass(slots=True)
class FeatureCalibratorResult:
    scores: list[float]
    enabled: bool
    details: dict[str, float]


class FeatureCalibratedReranker:
    """Learn shortlist fit interactions from role-aware pseudo labels over structured features."""

    def __init__(self, spec: RoleSpec) -> None:
        self.spec = spec
        self.random_forest = _maybe_import_sklearn()

    def score(self, candidates: list[ScoredCandidate]) -> FeatureCalibratorResult:
        if not candidates or self.random_forest is None:
            return FeatureCalibratorResult(
                scores=[candidate.pairwise_reranker_score for candidate in candidates],
                enabled=False,
                details={"enabled": 0.0},
            )

        feature_rows = [self._feature_row(candidate) for candidate in candidates]
        teacher_scores = self._teacher_scores(candidates)
        positive_indices, negative_indices = self._seed_indices(candidates, teacher_scores)
        if len(positive_indices) < 12 or len(negative_indices) < 30:
            return FeatureCalibratorResult(
                scores=[candidate.pairwise_reranker_score for candidate in candidates],
                enabled=False,
                details={
                    "enabled": 0.0,
                    "positive_seeds": float(len(positive_indices)),
                    "negative_seeds": float(len(negative_indices)),
                },
            )

        train_x = [feature_rows[idx] for idx in positive_indices + negative_indices]
        train_y = [1] * len(positive_indices) + [0] * len(negative_indices)
        train_w = [self._sample_weight(teacher_scores[idx], 1) for idx in positive_indices] + [
            self._sample_weight(teacher_scores[idx], 0) for idx in negative_indices
        ]

        model = self.random_forest(
            n_estimators=180,
            max_depth=6,
            min_samples_leaf=4,
            random_state=42,
            class_weight="balanced_subsample",
            n_jobs=1,
        )
        model.fit(train_x, train_y, sample_weight=train_w)
        probabilities = model.predict_proba(feature_rows)[:, 1]

        scores: list[float] = []
        for probability, candidate in zip(probabilities, candidates):
            cluster_component = self._cluster_component(candidate)
            delivery_component = self._delivery_component(candidate)
            retrieval_component = self._retrieval_component(candidate)
            ensemble_support = max(
                candidate.prototype_reranker_score,
                candidate.pairwise_reranker_score,
                candidate.cross_encoder_score,
            )
            score = clamp(
                0.56 * float(probability)
                + 0.16 * delivery_component
                + 0.12 * cluster_component
                + 0.08 * retrieval_component
                + 0.08 * ensemble_support,
                0.0,
                1.0,
            )
            scores.append(score)

        return FeatureCalibratorResult(
            scores=scores,
            enabled=True,
            details={
                "enabled": 1.0,
                "positive_seeds": float(len(positive_indices)),
                "negative_seeds": float(len(negative_indices)),
            },
        )

    def _teacher_scores(self, candidates: list[ScoredCandidate]) -> list[float]:
        stage_a_values = [candidate.stage_a_score for candidate in candidates]
        stage_a_min = min(stage_a_values) if stage_a_values else 0.0
        stage_a_max = max(stage_a_values) if stage_a_values else 1.0
        stage_a_span = max(stage_a_max - stage_a_min, 1e-9)
        scores: list[float] = []
        for candidate in candidates:
            normalized_stage_a = (candidate.stage_a_score - stage_a_min) / stage_a_span
            cluster_component = self._cluster_component(candidate)
            delivery_component = self._delivery_component(candidate)
            retrieval_component = self._retrieval_component(candidate)
            score = (
                0.22 * normalized_stage_a
                + 0.12 * candidate.semantic_score
                + 0.10 * candidate.cross_encoder_score
                + 0.10 * candidate.prototype_reranker_score
                + 0.10 * candidate.pairwise_reranker_score
                + 0.10 * candidate.shortlist_refinement_score
                + 0.12 * cluster_component
                + 0.09 * delivery_component
                + 0.05 * retrieval_component
            )
            scores.append(clamp(score, 0.0, 1.0))
        return scores

    def _seed_indices(
        self,
        candidates: list[ScoredCandidate],
        teacher_scores: list[float],
    ) -> tuple[list[int], list[int]]:
        ordered = sorted(teacher_scores)
        if not ordered:
            return [], []

        def percentile(p: float) -> float:
            idx = min(len(ordered) - 1, max(0, int(p * (len(ordered) - 1))))
            return float(ordered[idx])

        positive_cutoff = percentile(0.82)
        negative_cutoff = percentile(0.32)
        positive_indices: list[int] = []
        negative_indices: list[int] = []

        for idx, (candidate, teacher_score) in enumerate(zip(candidates, teacher_scores)):
            features = candidate.features
            cluster_component = self._cluster_component(candidate)
            delivery_component = self._delivery_component(candidate)
            retrieval_component = self._retrieval_component(candidate)
            support_signal = max(cluster_component, delivery_component, retrieval_component)
            ensemble_support = max(
                candidate.cross_encoder_score,
                candidate.prototype_reranker_score,
                candidate.pairwise_reranker_score,
            )

            if (
                teacher_score >= positive_cutoff
                and support_signal >= 0.30
                and delivery_component >= 0.24
                and ensemble_support >= 0.28
                and features.risk_penalty <= 0.20
            ):
                positive_indices.append(idx)
                continue

            if (
                teacher_score <= negative_cutoff
                or features.non_technical_penalty >= 0.18
                or (features.risk_penalty >= 0.25 and delivery_component < 0.28)
                or (features.skill_inflation_penalty >= 0.12 and delivery_component < 0.30)
                or (features.generic_ranking_penalty >= 0.06 and retrieval_component < 0.22)
            ):
                negative_indices.append(idx)

        return positive_indices, negative_indices

    def _sample_weight(self, teacher_score: float, label: int) -> float:
        confidence = abs(teacher_score - 0.5)
        base = 1.0 + 1.6 * confidence
        return base + (0.1 if label == 1 else 0.0)

    def _feature_row(self, candidate: ScoredCandidate) -> list[float]:
        features = candidate.features
        delivery_component = self._delivery_component(candidate)
        cluster_component = self._cluster_component(candidate)
        retrieval_component = self._retrieval_component(candidate)
        return [
            candidate.stage_a_score,
            candidate.semantic_score,
            candidate.cross_encoder_score,
            candidate.prototype_reranker_score,
            candidate.pairwise_reranker_score,
            candidate.shortlist_refinement_score,
            features.hard_fit_score,
            features.systems_depth_score,
            features.career_quality_score,
            features.availability_score,
            features.outreach_readiness_score,
            1.0 if features.is_outreach_eligible else 0.0,
            1.0 if features.is_active else 0.0,
            1.0 if features.is_verified else 0.0,
            1.0 if features.is_interested else 0.0,
            features.title_match,
            features.adjacent_title_match,
            features.title_specificity_score,
            features.required_cluster_coverage_score,
            features.required_cluster_depth_score,
            features.history_cluster_support_score,
            features.ownership_language_score,
            features.cluster_delivery_score,
            features.generic_engineering_score,
            features.retrieval_strength,
            features.production_retrieval_score,
            features.recruiter_domain_score,
            features.search_infra_strength,
            features.evaluation_strength,
            features.product_background_score,
            features.llm_strength,
            features.behavior_multiplier,
            features.risk_penalty,
            features.consulting_penalty,
            features.non_technical_penalty,
            features.consistency_penalty,
            features.skill_inflation_penalty,
            features.generic_ranking_penalty,
            cluster_component,
            delivery_component,
            retrieval_component,
            features.cluster_delivery_score * max(features.title_specificity_score, 0.1),
            features.history_cluster_support_score * max(features.generic_engineering_score, 0.1),
            features.production_retrieval_score * max(features.recruiter_domain_score, 0.1),
            features.required_cluster_depth_score * max(features.ownership_language_score, 0.1),
            max(candidate.prototype_reranker_score, candidate.pairwise_reranker_score) * max(delivery_component, 0.1),
        ]

    def _cluster_component(self, candidate: ScoredCandidate) -> float:
        scale = float(self.spec.weights.get("aux_cluster_scale", 1.0))
        score = (
            0.40 * candidate.features.required_cluster_coverage_score
            + 0.30 * candidate.features.required_cluster_depth_score
            + 0.30 * candidate.features.history_cluster_support_score
        )
        return clamp(scale * score, 0.0, 1.0)

    def _delivery_component(self, candidate: ScoredCandidate) -> float:
        scale = float(self.spec.weights.get("aux_engineering_scale", 1.0))
        score = (
            0.45 * candidate.features.cluster_delivery_score
            + 0.25 * candidate.features.ownership_language_score
            + 0.20 * candidate.features.generic_engineering_score
            + 0.10 * candidate.features.product_background_score
        )
        return clamp(scale * score, 0.0, 1.0)

    def _retrieval_component(self, candidate: ScoredCandidate) -> float:
        scale = float(self.spec.weights.get("aux_retrieval_scale", 1.0))
        score = (
            0.50 * candidate.features.production_retrieval_score
            + 0.20 * candidate.features.recruiter_domain_score
            + 0.20 * candidate.features.retrieval_strength
            + 0.10 * candidate.features.search_infra_strength
        )
        return clamp(scale * score, 0.0, 1.0)
