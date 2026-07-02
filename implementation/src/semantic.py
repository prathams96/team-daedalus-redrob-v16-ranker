from __future__ import annotations

import math
import os
from typing import Iterable

from src.text_utils import clamp, cosine_counter, count_phrase_hits, normalize_text, overlap_ratio, tokenize
from src.types import RoleSpec, ScoredCandidate


def _build_must_have_text(spec: RoleSpec) -> str:
    parts: list[str] = []
    for values in spec.required_skill_clusters.values():
        parts.extend(values)
    return " ".join(parts)


def _build_cluster_texts(spec: RoleSpec) -> dict[str, str]:
    return {
        key: " ".join(values)
        for key, values in spec.required_skill_clusters.items()
    }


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
        self.cluster_texts = _build_cluster_texts(spec)
        self.cluster_keys = list(self.cluster_texts.keys())
        self.target_title_text = " ".join(spec.target_titles)
        self.adjacent_title_text = " ".join(spec.adjacent_titles)
        self.vectorizer = None
        self.cosine_similarity = None
        self.embedding_model = None
        self.cross_encoder_model = None
        self._load_backends()

    def _load_backends(self) -> None:
        tfidf, cosine_similarity = _maybe_import_sklearn()
        if tfidf and cosine_similarity:
            self.vectorizer = tfidf(ngram_range=(1, 2), min_df=1, max_features=5000)
            self.cosine_similarity = cosine_similarity

        if os.environ.get("REDROB_DISABLE_TRANSFORMERS") == "1":
            return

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

        try:
            from sentence_transformers import CrossEncoder  # type: ignore

            model_kwargs = {}
            if self.model_cache_dir:
                os.makedirs(self.model_cache_dir, exist_ok=True)
                model_kwargs["cache_dir"] = self.model_cache_dir
            model_kwargs["local_files_only"] = True
            self.cross_encoder_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", **model_kwargs)
        except Exception:
            self.cross_encoder_model = None

    def score(self, jd_text: str, candidates: list[ScoredCandidate]) -> list[float]:
        self.jd_text = jd_text
        lexical_scores = self._lexical_scores(jd_text, candidates)
        embedding_scores = self._embedding_scores(jd_text, candidates)
        section_scores = self._section_scores(jd_text, candidates)
        lexical_weight = float(self.spec.weights.get("semantic_lexical", 0.22))
        embedding_weight = float(self.spec.weights.get("semantic_embedding", 0.33))
        section_weight = float(self.spec.weights.get("semantic_section", 0.45))
        scores: list[float] = []
        for idx, candidate in enumerate(candidates):
            conflict_penalty = self._disqualifier_conflict_penalty(candidate)
            score = (
                lexical_weight * lexical_scores[idx]
                + embedding_weight * embedding_scores[idx]
                + section_weight * section_scores[idx]
                - conflict_penalty
            )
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

    def _section_scores(self, jd_text: str, candidates: list[ScoredCandidate]) -> list[float]:
        if self.embedding_model is None:
            return self._fallback_section_scores(jd_text, candidates)

        import numpy as np  # type: ignore

        query_texts = [
            jd_text,
            self.must_have_text,
            self.target_title_text,
            self.adjacent_title_text,
        ] + [self.cluster_texts[key] for key in self.cluster_keys]
        candidate_sections = []
        for candidate in candidates:
            candidate_sections.extend(self._candidate_section_texts(candidate))

        embeddings = self.embedding_model.encode(query_texts + candidate_sections, convert_to_numpy=True, normalize_embeddings=True)
        query_embeddings = embeddings[: len(query_texts)]
        section_embeddings = embeddings[len(query_texts) :]

        jd_emb = query_embeddings[0]
        must_emb = query_embeddings[1]
        target_title_emb = query_embeddings[2]
        adjacent_title_emb = query_embeddings[3]
        cluster_embeddings = query_embeddings[4:]
        title_weight = float(self.spec.weights.get("semantic_title_weight", 0.22))
        skill_weight = float(self.spec.weights.get("semantic_skill_weight", 0.26))
        history_weight = float(self.spec.weights.get("semantic_history_weight", 0.34))
        summary_weight = float(self.spec.weights.get("semantic_summary_weight", 0.18))

        scores: list[float] = []
        for idx in range(len(candidates)):
            start = idx * 6
            title_emb, skills_emb, summary_emb, history_emb, recent_emb, profile_emb = section_embeddings[start : start + 6]
            title_score = max(float(title_emb @ target_title_emb), 0.75 * float(title_emb @ adjacent_title_emb))
            cluster_skill_score = self._aggregate_cluster_similarity(skills_emb, cluster_embeddings)
            cluster_history_score = self._aggregate_cluster_similarity(recent_emb, cluster_embeddings)
            skill_score = 0.70 * cluster_skill_score + 0.30 * float(skills_emb @ must_emb)
            history_score = (
                0.40 * float(history_emb @ jd_emb)
                + 0.25 * float(history_emb @ must_emb)
                + 0.35 * cluster_history_score
            )
            summary_score = 0.60 * float(summary_emb @ jd_emb) + 0.40 * float(profile_emb @ must_emb)
            score = (
                title_weight * clamp(title_score, 0.0, 1.0)
                + skill_weight * clamp(skill_score, 0.0, 1.0)
                + history_weight * clamp(history_score, 0.0, 1.0)
                + summary_weight * clamp(summary_score, 0.0, 1.0)
            )
            scores.append(clamp(score, 0.0, 1.0))
        return scores

    def cross_encoder_scores(self, jd_text: str, candidates: list[ScoredCandidate]) -> list[float]:
        if not candidates:
            return []
        if self.cross_encoder_model is None:
            return [candidate.semantic_score for candidate in candidates]
        pairs = [(jd_text, self._candidate_pair_text(candidate)) for candidate in candidates]
        raw_scores = self.cross_encoder_model.predict(pairs, batch_size=16, show_progress_bar=False)
        return self._normalize_cross_encoder_scores(list(raw_scores), candidates)

    def _candidate_section_texts(self, candidate: ScoredCandidate) -> list[str]:
        normalized = candidate.normalized_candidate
        title_text = " ".join(
            filter(
                None,
                [
                    normalized.current_title,
                    normalized.current_company,
                    normalized.current_industry,
                ],
            )
        )
        skills_text = " ".join(normalized.skills[:20])
        summary_text = normalized.summary or normalized.profile_text
        history_text = " ".join(entry.description for entry in normalized.career_history[:3])
        recent_roles_text = " ".join(
            f"{entry.title} {entry.company} {entry.industry}"
            for entry in normalized.career_history[:3]
        )
        profile_text = normalized.profile_text
        return [
            title_text,
            skills_text,
            summary_text,
            history_text,
            recent_roles_text,
            profile_text,
        ]

    def _candidate_pair_text(self, candidate: ScoredCandidate) -> str:
        normalized = candidate.normalized_candidate
        sections = self._candidate_section_texts(candidate)
        history_blurb = " ".join(entry.description[:350] for entry in normalized.career_history[:2])
        return "\n".join(
            [
                f"Title: {sections[0]}",
                f"Skills: {sections[1]}",
                f"Summary: {sections[2][:500]}",
                f"Recent roles: {sections[4][:400]}",
                f"Career evidence: {history_blurb[:900]}",
            ]
        )

    def _fallback_embedding_scores(self, jd_text: str, candidates: list[ScoredCandidate]) -> list[float]:
        jd_tokens = tokenize(jd_text)
        must_tokens = tokenize(self.must_have_text)
        scores: list[float] = []
        for candidate in candidates:
            candidate_tokens = tokenize(candidate.features.semantic_hint_text)
            score = 0.6 * overlap_ratio(jd_tokens, candidate_tokens) + 0.4 * overlap_ratio(must_tokens, candidate_tokens)
            scores.append(clamp(score, 0.0, 1.0))
        return scores

    def _fallback_section_scores(self, jd_text: str, candidates: list[ScoredCandidate]) -> list[float]:
        jd_tokens = tokenize(jd_text)
        must_tokens = tokenize(self.must_have_text)
        target_title_tokens = tokenize(self.target_title_text)
        cluster_tokens = [tokenize(self.cluster_texts.get(key, "")) for key in self.cluster_keys]
        title_weight = float(self.spec.weights.get("semantic_title_weight", 0.22))
        skill_weight = float(self.spec.weights.get("semantic_skill_weight", 0.26))
        history_weight = float(self.spec.weights.get("semantic_history_weight", 0.34))
        summary_weight = float(self.spec.weights.get("semantic_summary_weight", 0.18))

        scores: list[float] = []
        for candidate in candidates:
            title_text, skills_text, summary_text, history_text, recent_roles_text, profile_text = self._candidate_section_texts(candidate)
            title_score = 0.7 * overlap_ratio(target_title_tokens, tokenize(title_text)) + 0.3 * overlap_ratio(jd_tokens, tokenize(title_text))
            cluster_skill_score = self._aggregate_cluster_token_overlap(tokenize(skills_text), cluster_tokens)
            cluster_history_score = self._aggregate_cluster_token_overlap(tokenize(recent_roles_text), cluster_tokens)
            skill_score = 0.70 * cluster_skill_score + 0.30 * overlap_ratio(must_tokens, tokenize(skills_text))
            history_score = (
                0.40 * overlap_ratio(jd_tokens, tokenize(history_text))
                + 0.25 * overlap_ratio(must_tokens, tokenize(history_text))
                + 0.35 * cluster_history_score
            )
            summary_score = 0.6 * overlap_ratio(jd_tokens, tokenize(summary_text)) + 0.4 * overlap_ratio(must_tokens, tokenize(profile_text))
            score = (
                title_weight * clamp(title_score, 0.0, 1.0)
                + skill_weight * clamp(skill_score, 0.0, 1.0)
                + history_weight * clamp(history_score, 0.0, 1.0)
                + summary_weight * clamp(summary_score, 0.0, 1.0)
            )
            scores.append(clamp(score, 0.0, 1.0))
        return scores

    def _aggregate_cluster_similarity(self, section_embedding, cluster_embeddings) -> float:
        if len(cluster_embeddings) == 0:
            return 0.0
        similarities = [float(section_embedding @ cluster_embedding) for cluster_embedding in cluster_embeddings]
        if not similarities:
            return 0.0
        similarities = sorted(similarities, reverse=True)
        top_k = similarities[: min(2, len(similarities))]
        return clamp(0.65 * (sum(top_k) / len(top_k)) + 0.35 * (sum(similarities) / len(similarities)), 0.0, 1.0)

    def _aggregate_cluster_token_overlap(self, section_tokens: list[str], cluster_tokens: list[list[str]]) -> float:
        if not cluster_tokens:
            return 0.0
        overlaps = [overlap_ratio(tokens, section_tokens) for tokens in cluster_tokens if tokens]
        if not overlaps:
            return 0.0
        overlaps = sorted(overlaps, reverse=True)
        top_k = overlaps[: min(2, len(overlaps))]
        return clamp(0.65 * (sum(top_k) / len(top_k)) + 0.35 * (sum(overlaps) / len(overlaps)), 0.0, 1.0)

    def _normalize_cross_encoder_scores(self, raw_scores: list[float], candidates: list[ScoredCandidate]) -> list[float]:
        if not raw_scores:
            return []
        minimum = min(raw_scores)
        maximum = max(raw_scores)
        span = maximum - minimum
        if span < 1e-9:
            return [candidate.semantic_score for candidate in candidates]
        normalized = [(score - minimum) / span for score in raw_scores]
        blended: list[float] = []
        for score, candidate in zip(normalized, candidates):
            blended.append(clamp(0.55 * score + 0.45 * candidate.semantic_score, 0.0, 1.0))
        return blended

    def _disqualifier_conflict_penalty(self, candidate: ScoredCandidate) -> float:
        title = normalize_text(candidate.normalized_candidate.current_title)
        negative_hits = count_phrase_hits(title, self.spec.negative_titles)
        if negative_hits and candidate.features.retrieval_strength < 0.35:
            return 0.18
        return 0.0
