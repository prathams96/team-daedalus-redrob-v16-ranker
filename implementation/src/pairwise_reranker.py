from __future__ import annotations

from dataclasses import dataclass

from src.text_utils import clamp
from src.types import RoleSpec, ScoredCandidate


def _maybe_import_sklearn():
    try:
        from sklearn.linear_model import LogisticRegression  # type: ignore
        from sklearn.pipeline import Pipeline  # type: ignore
        from sklearn.preprocessing import StandardScaler  # type: ignore

        return LogisticRegression, Pipeline, StandardScaler
    except Exception:
        return None, None, None


@dataclass(slots=True)
class PairwiseRerankerResult:
    scores: list[float]
    enabled: bool
    details: dict[str, float]


class PairwisePreferenceReranker:
    """Learn JD-specific pairwise shortlist preferences from pseudo-labeled candidate pairs."""

    def __init__(self, spec: RoleSpec) -> None:
        self.spec = spec
        logistic_regression, pipeline_cls, standard_scaler = _maybe_import_sklearn()
        self.logistic_regression = logistic_regression
        self.pipeline_cls = pipeline_cls
        self.standard_scaler = standard_scaler

    def score(self, candidates: list[ScoredCandidate]) -> PairwiseRerankerResult:
        if not candidates or self.logistic_regression is None or self.pipeline_cls is None or self.standard_scaler is None:
            return PairwiseRerankerResult(
                scores=[candidate.final_score for candidate in candidates],
                enabled=False,
                details={"enabled": 0.0},
            )

        teacher_scores = self._teacher_scores(candidates)
        feature_rows = [self._feature_row(candidate) for candidate in candidates]
        positive_indices, negative_indices = self._seed_indices(candidates, teacher_scores)
        pair_x, pair_y = self._build_pair_dataset(feature_rows, positive_indices, negative_indices)
        if len(pair_x) < 80 or len(set(pair_y)) < 2:
            return PairwiseRerankerResult(
                scores=[candidate.final_score for candidate in candidates],
                enabled=False,
                details={
                    "enabled": 0.0,
                    "pair_count": float(len(pair_x)),
                    "positive_seeds": float(len(positive_indices)),
                    "negative_seeds": float(len(negative_indices)),
                },
            )

        model = self.pipeline_cls(
            [
                ("scale", self.standard_scaler()),
                (
                    "logreg",
                    self.logistic_regression(
                        max_iter=500,
                        class_weight="balanced",
                        solver="lbfgs",
                        random_state=42,
                    ),
                ),
            ]
        )
        model.fit(pair_x, pair_y)

        positive_anchors = [feature_rows[idx] for idx in positive_indices[:12]]
        negative_anchors = [feature_rows[idx] for idx in negative_indices[:20]]
        anchor_scores = self._anchor_scores(model, feature_rows, positive_anchors, negative_anchors)
        normalized_scores = self._minmax(anchor_scores)
        scores: list[float] = []
        for normalized_score, candidate in zip(normalized_scores, candidates):
            blended = clamp(
                0.65 * normalized_score
                + 0.20 * self._prototype_component(candidate)
                + 0.15 * self._agreement_component(candidate),
                0.0,
                1.0,
            )
            scores.append(blended)

        return PairwiseRerankerResult(
            scores=scores,
            enabled=True,
            details={
                "enabled": 1.0,
                "pair_count": float(len(pair_x)),
                "positive_seeds": float(len(positive_indices)),
                "negative_seeds": float(len(negative_indices)),
                "positive_anchors": float(len(positive_anchors)),
                "negative_anchors": float(len(negative_anchors)),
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
            retrieval_component = self._retrieval_component(candidate)
            cluster_component = self._cluster_component(candidate)
            engineering_component = self._engineering_component(candidate)
            teacher = (
                0.28 * normalized_stage_a
                + 0.18 * candidate.semantic_score
                + 0.14 * self._agreement_component(candidate)
                + 0.12 * self._prototype_component(candidate)
                + 0.08 * candidate.shortlist_refinement_score
                + 0.10 * retrieval_component
                + 0.06 * cluster_component
                + 0.04 * engineering_component
            )
            scores.append(clamp(teacher, 0.0, 1.0))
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
        negative_cutoff = percentile(0.34)
        positive_indices: list[int] = []
        negative_indices: list[int] = []

        for idx, (candidate, teacher_score) in enumerate(zip(candidates, teacher_scores)):
            features = candidate.features
            support_signal = max(
                self._retrieval_component(candidate),
                self._cluster_component(candidate),
                self._engineering_component(candidate),
            )
            if (
                teacher_score >= positive_cutoff
                and support_signal >= 0.28
                and features.risk_penalty <= 0.20
                and max(self._prototype_component(candidate), self._agreement_component(candidate)) >= 0.28
            ):
                positive_indices.append(idx)
                continue

            if (
                teacher_score <= negative_cutoff
                or features.non_technical_penalty >= 0.18
                or (features.risk_penalty >= 0.25 and support_signal < 0.30)
                or (features.generic_ranking_penalty >= 0.16 and self._retrieval_component(candidate) < 0.25)
            ):
                negative_indices.append(idx)

        return positive_indices, negative_indices

    def _build_pair_dataset(
        self,
        feature_rows: list[list[float]],
        positive_indices: list[int],
        negative_indices: list[int],
    ) -> tuple[list[list[float]], list[int]]:
        pair_x: list[list[float]] = []
        pair_y: list[int] = []
        positive_slice = positive_indices[:40]
        negative_slice = negative_indices[:60]
        for pos_idx in positive_slice:
            for neg_idx in negative_slice:
                positive_row = feature_rows[pos_idx]
                negative_row = feature_rows[neg_idx]
                forward = [positive - negative for positive, negative in zip(positive_row, negative_row)]
                backward = [negative - positive for positive, negative in zip(positive_row, negative_row)]
                pair_x.append(forward)
                pair_y.append(1)
                pair_x.append(backward)
                pair_y.append(0)
        return pair_x, pair_y

    def _feature_row(self, candidate: ScoredCandidate) -> list[float]:
        features = candidate.features
        return [
            candidate.stage_a_score,
            candidate.semantic_score,
            candidate.agreement_score,
            candidate.prototype_reranker_score,
            candidate.shortlist_refinement_score,
            features.hard_fit_score,
            features.systems_depth_score,
            features.career_quality_score,
            features.availability_score,
            features.title_match,
            features.adjacent_title_match,
            features.title_specificity_score,
            features.required_cluster_coverage_score,
            features.required_cluster_depth_score,
            features.generic_engineering_score,
            features.retrieval_strength,
            features.production_retrieval_score,
            features.recruiter_domain_score,
            features.llm_strength,
            features.search_infra_strength,
            features.evaluation_strength,
            features.product_background_score,
            features.behavior_multiplier,
            features.risk_penalty,
            features.consulting_penalty,
            features.non_technical_penalty,
            features.consistency_penalty,
            features.skill_inflation_penalty,
            features.generic_ranking_penalty,
            features.production_retrieval_score * max(features.title_specificity_score, 0.1),
            self._agreement_component(candidate) * max(self._prototype_component(candidate), 0.1),
            candidate.semantic_score * max(features.production_retrieval_score, 0.1),
            features.required_cluster_depth_score * max(features.generic_engineering_score, 0.1),
        ]

    def _anchor_scores(
        self,
        model,
        feature_rows: list[list[float]],
        positive_anchors: list[list[float]],
        negative_anchors: list[list[float]],
    ) -> list[float]:
        scores: list[float] = []
        for row in feature_rows:
            wins_against_negative = self._mean_pair_probability(model, row, negative_anchors)
            wins_against_positive = self._mean_pair_probability(model, row, positive_anchors)
            score = 0.70 * wins_against_negative + 0.30 * wins_against_positive
            scores.append(float(score))
        return scores

    def _mean_pair_probability(self, model, row: list[float], anchors: list[list[float]]) -> float:
        if not anchors:
            return 0.5
        diffs = [
            [value - anchor_value for value, anchor_value in zip(row, anchor)]
            for anchor in anchors
        ]
        probabilities = model.predict_proba(diffs)[:, 1]
        return float(sum(float(probability) for probability in probabilities) / len(probabilities))

    def _minmax(self, values: list[float]) -> list[float]:
        if not values:
            return []
        minimum = min(values)
        maximum = max(values)
        span = max(maximum - minimum, 1e-9)
        return [clamp((value - minimum) / span, 0.0, 1.0) for value in values]

    def _retrieval_component(self, candidate: ScoredCandidate) -> float:
        scale = float(self.spec.weights.get("aux_retrieval_scale", 1.0))
        score = (
            0.70 * candidate.features.production_retrieval_score
            + 0.30 * candidate.features.recruiter_domain_score
        )
        return clamp(scale * score, 0.0, 1.0)

    def _cluster_component(self, candidate: ScoredCandidate) -> float:
        scale = float(self.spec.weights.get("aux_cluster_scale", 1.0))
        score = (
            0.55 * candidate.features.required_cluster_coverage_score
            + 0.45 * candidate.features.required_cluster_depth_score
        )
        return clamp(scale * score, 0.0, 1.0)

    def _engineering_component(self, candidate: ScoredCandidate) -> float:
        scale = float(self.spec.weights.get("aux_engineering_scale", 1.0))
        return clamp(scale * candidate.features.generic_engineering_score, 0.0, 1.0)

    def _prototype_component(self, candidate: ScoredCandidate) -> float:
        scale = float(self.spec.weights.get("stage_b_prototype_scale", 1.0))
        return clamp(scale * candidate.prototype_reranker_score, 0.0, 1.0)

    def _agreement_component(self, candidate: ScoredCandidate) -> float:
        scale = float(self.spec.weights.get("stage_b_agreement_scale", 1.0))
        return clamp(scale * candidate.agreement_score, 0.0, 1.0)
