from __future__ import annotations

import os
from typing import Iterable

from src.text_utils import clamp, cosine_counter, count_phrase_hits, normalize_text, overlap_ratio, tokenize
from src.types import RoleSpec, ScoredCandidate


def _build_must_have_text(spec: RoleSpec) -> str:
    parts: list[str] = []
    for values in spec.required_skill_clusters.values():
        parts.extend(values)
    return " ".join(parts)


def _maybe_import_sklearn():
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
        from sklearn.metrics.pairwise import cosine_similarity  # type: ignore

        return TfidfVectorizer, cosine_similarity
    except Exception:
        return None, None


class HybridSemanticReranker:
    def __init__(self, spec: RoleSpec, model_cache_dir: str | None = None) -> None:
        self.spec = spec
        self.model_cache_dir = model_cache_dir
        self.jd_text = ""
        self.must_have_text = _build_must_have_text(spec)
        self.vectorizer = None
        self.cosine_similarity = None
        self.embedding_model = None
        self._load_backends()

    def _load_backends(self) -> None:
        tfidf, cosine_similarity = _maybe_import_sklearn()
        if tfidf and cosine_similarity:
            self.vectorizer = tfidf(ngram_range=(1, 2), min_df=1, max_features=5000)
            self.cosine_similarity = cosine_similarity

        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            model_kwargs = {}
            if self.model_cache_dir:
                os.makedirs(self.model_cache_dir, exist_ok=True)
                model_kwargs["cache_folder"] = self.model_cache_dir
            model_kwargs["local_files_only"] = True
            self.embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", **model_kwargs)
        except Exception:
            self.embedding_model = None

    def score(self, jd_text: str, candidates: list[ScoredCandidate]) -> list[float]:
        self.jd_text = jd_text
        lexical_scores = self._lexical_scores(jd_text, candidates)
        embedding_scores = self._embedding_scores(jd_text, candidates)
        scores: list[float] = []
        for idx, candidate in enumerate(candidates):
            conflict_penalty = self._disqualifier_conflict_penalty(candidate)
            score = 0.55 * lexical_scores[idx] + 0.45 * embedding_scores[idx] - conflict_penalty
            scores.append(clamp(score, 0.0, 1.0))
        return scores

    def _lexical_scores(self, jd_text: str, candidates: list[ScoredCandidate]) -> list[float]:
        texts = [jd_text, self.must_have_text] + [candidate.features.semantic_hint_text for candidate in candidates]
        if self.vectorizer and self.cosine_similarity:
            matrix = self.vectorizer.fit_transform(texts)
            jd_vector = matrix[0]
            must_have_vector = matrix[1]
            candidate_matrix = matrix[2:]
            jd_scores = self.cosine_similarity(candidate_matrix, jd_vector).ravel()
            must_scores = self.cosine_similarity(candidate_matrix, must_have_vector).ravel()
            return [clamp(0.6 * float(a) + 0.4 * float(b), 0.0, 1.0) for a, b in zip(jd_scores, must_scores)]

        jd_tokens = tokenize(jd_text)
        must_tokens = tokenize(self.must_have_text)
        from collections import Counter

        jd_counter = Counter(jd_tokens)
        must_counter = Counter(must_tokens)
        scores: list[float] = []
        for candidate in candidates:
            candidate_tokens = tokenize(candidate.features.semantic_hint_text)
            candidate_counter = Counter(candidate_tokens)
            lexical = 0.6 * cosine_counter(jd_counter, candidate_counter) + 0.4 * cosine_counter(must_counter, candidate_counter)
            lexical += 0.15 * overlap_ratio(jd_tokens, candidate_tokens)
            scores.append(clamp(lexical, 0.0, 1.0))
        return scores

    def _embedding_scores(self, jd_text: str, candidates: list[ScoredCandidate]) -> list[float]:
        if self.embedding_model is None:
            return self._fallback_embedding_scores(jd_text, candidates)
        texts = [jd_text, self.must_have_text] + [candidate.features.semantic_hint_text for candidate in candidates]
        embeddings = self.embedding_model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        jd_embedding = embeddings[0]
        must_embedding = embeddings[1]
        candidate_embeddings = embeddings[2:]
        import numpy as np  # type: ignore

        jd_scores = np.clip(candidate_embeddings @ jd_embedding, 0.0, 1.0)
        must_scores = np.clip(candidate_embeddings @ must_embedding, 0.0, 1.0)
        return [clamp(0.6 * float(a) + 0.4 * float(b), 0.0, 1.0) for a, b in zip(jd_scores, must_scores)]

    def _fallback_embedding_scores(self, jd_text: str, candidates: list[ScoredCandidate]) -> list[float]:
        jd_tokens = tokenize(jd_text)
        must_tokens = tokenize(self.must_have_text)
        scores: list[float] = []
        for candidate in candidates:
            candidate_tokens = tokenize(candidate.features.semantic_hint_text)
            score = 0.6 * overlap_ratio(jd_tokens, candidate_tokens) + 0.4 * overlap_ratio(must_tokens, candidate_tokens)
            scores.append(clamp(score, 0.0, 1.0))
        return scores

    def _disqualifier_conflict_penalty(self, candidate: ScoredCandidate) -> float:
        title = normalize_text(candidate.normalized_candidate.current_title)
        negative_hits = count_phrase_hits(title, self.spec.negative_titles)
        if negative_hits and candidate.features.retrieval_strength < 0.35:
            return 0.18
        return 0.0
