from __future__ import annotations

from dataclasses import dataclass

from src.text_utils import clamp
from src.types import RoleSpec, ScoredCandidate


def _maybe_import_sklearn():
    try:
        from sklearn.decomposition import TruncatedSVD  # type: ignore
        from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
        from sklearn.neighbors import NearestNeighbors  # type: ignore
        from sklearn.preprocessing import normalize  # type: ignore

        return TfidfVectorizer, TruncatedSVD, NearestNeighbors, normalize
    except Exception:
        return None, None, None, None


@dataclass(slots=True)
class PrototypeRerankerResult:
    scores: list[float]
    enabled: bool
    details: dict[str, float]


class PrototypeLatentReranker:
    """Build JD-specific shortlist prototypes from pseudo-positive and pseudo-negative candidates."""

    def __init__(self, spec: RoleSpec) -> None:
        self.spec = spec
        vectorizer_cls, svd_cls, neighbors_cls, normalize_fn = _maybe_import_sklearn()
        self.vectorizer_cls = vectorizer_cls
        self.svd_cls = svd_cls
        self.neighbors_cls = neighbors_cls
        self.normalize_fn = normalize_fn

    def score(self, candidates: list[ScoredCandidate]) -> PrototypeRerankerResult:
        if (
            not candidates
            or self.vectorizer_cls is None
            or self.svd_cls is None
            or self.neighbors_cls is None
            or self.normalize_fn is None
        ):
            return PrototypeRerankerResult(
                scores=[candidate.final_score for candidate in candidates],
                enabled=False,
                details={"enabled": 0.0},
            )

        texts = [candidate.features.semantic_hint_text for candidate in candidates]
        vectorizer = self.vectorizer_cls(ngram_range=(1, 2), min_df=1, max_features=6000)
        matrix = vectorizer.fit_transform(texts)
        latent_matrix = self._latent_matrix(matrix)

        teacher_scores = self._teacher_scores(candidates)
        positive_indices, negative_indices = self._seed_indices(candidates, teacher_scores)
        if len(positive_indices) < 8 or len(negative_indices) < 12:
            return PrototypeRerankerResult(
                scores=[candidate.final_score for candidate in candidates],
                enabled=False,
                details={
                    "enabled": 0.0,
                    "positive_seeds": float(len(positive_indices)),
                    "negative_seeds": float(len(negative_indices)),
                },
            )

        positive_matrix = latent_matrix[positive_indices]
        negative_matrix = latent_matrix[negative_indices]
        positive_centroid = self.normalize_fn(positive_matrix.mean(axis=0, keepdims=True))[0]
        negative_centroid = self.normalize_fn(negative_matrix.mean(axis=0, keepdims=True))[0]

        positive_margin = latent_matrix @ positive_centroid
        negative_margin = latent_matrix @ negative_centroid
        margin_scores = positive_margin - 0.55 * negative_margin
        density_scores = self._density_scores(latent_matrix, positive_matrix)

        normalized_margin = self._minmax(margin_scores.tolist())
        normalized_density = self._minmax(density_scores)

        scores: list[float] = []
        for idx, candidate in enumerate(candidates):
            retrieval_component = self._retrieval_component(candidate)
            cluster_component = self._cluster_component(candidate)
            engineering_component = self._engineering_component(candidate)
            feature_alignment = clamp(
                0.28 * retrieval_component
                + 0.22 * cluster_component
                + 0.15 * engineering_component
                + 0.15 * candidate.features.title_specificity_score
                + 0.15 * candidate.cross_encoder_score
                + 0.10 * candidate.semantic_score,
                0.0,
                1.0,
            )
            score = (
                0.42 * normalized_margin[idx]
                + 0.33 * normalized_density[idx]
                + 0.25 * feature_alignment
            )
            scores.append(clamp(score, 0.0, 1.0))

        return PrototypeRerankerResult(
            scores=scores,
            enabled=True,
            details={
                "enabled": 1.0,
                "positive_seeds": float(len(positive_indices)),
                "negative_seeds": float(len(negative_indices)),
            },
        )

    def _latent_matrix(self, matrix):
        feature_count = matrix.shape[1]
        sample_count = matrix.shape[0]
        n_components = min(48, sample_count - 1, feature_count - 1)
        if n_components >= 8:
            svd = self.svd_cls(n_components=n_components, random_state=42)
            reduced = svd.fit_transform(matrix)
            return self.normalize_fn(reduced)
        return self.normalize_fn(matrix)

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
                0.30 * normalized_stage_a
                + 0.20 * candidate.semantic_score
                + 0.16 * candidate.cross_encoder_score
                + 0.08 * candidate.shortlist_refinement_score
                + 0.12 * retrieval_component
                + 0.08 * cluster_component
                + 0.06 * engineering_component
            )
            scores.append(clamp(teacher, 0.0, 1.0))
        return scores

    def _seed_indices(
        self,
        candidates: list[ScoredCandidate],
        teacher_scores: list[float],
    ) -> tuple[list[int], list[int]]:
        positive_cutoff, negative_cutoff = self._cutoffs(teacher_scores)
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
                and support_signal >= 0.30
                and features.risk_penalty <= 0.20
                and max(candidate.semantic_score, candidate.cross_encoder_score) >= 0.28
            ):
                positive_indices.append(idx)
                continue

            if (
                teacher_score <= negative_cutoff
                or features.non_technical_penalty >= 0.18
                or (features.risk_penalty >= 0.25 and support_signal < 0.30)
                or (features.generic_ranking_penalty >= 0.16 and self._retrieval_component(candidate) < 0.30)
            ):
                negative_indices.append(idx)

        return positive_indices, negative_indices

    def _cutoffs(self, teacher_scores: list[float]) -> tuple[float, float]:
        ordered = sorted(teacher_scores)

        def percentile(p: float) -> float:
            if not ordered:
                return 0.0
            idx = min(len(ordered) - 1, max(0, int(p * (len(ordered) - 1))))
            return float(ordered[idx])

        return percentile(0.84), percentile(0.36)

    def _density_scores(self, latent_matrix, positive_matrix) -> list[float]:
        neighbor_count = min(6, max(2, len(positive_matrix)))
        neighbors = self.neighbors_cls(metric="cosine", n_neighbors=neighbor_count)
        neighbors.fit(positive_matrix)
        distances, _ = neighbors.kneighbors(latent_matrix)
        return [clamp(1.0 - float(distance_row.mean()), 0.0, 1.0) for distance_row in distances]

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
