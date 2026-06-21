from __future__ import annotations

from src.types import ScoredCandidate


def generate_reasoning(candidate: ScoredCandidate, rank: int) -> str:
    evidence = candidate.features.evidence
    positives = candidate.features.positives[:]
    concerns = candidate.features.concerns[:]
    title = evidence.get("title") or candidate.normalized_candidate.current_title or "Candidate"
    years = evidence.get("years_of_experience") or candidate.normalized_candidate.years_of_experience

    primary = _pick_primary_positive(positives, title, years)
    secondary = _pick_secondary_positive(positives, primary)
    concern = concerns[0] if concerns else ""

    if rank <= 10:
        sentence_one = f"{title} appears to be a strong match because of {primary}"
        sentence_two = (
            f"{_sentence_case(secondary)}."
            if secondary else
            "The profile lines up well with the JD's retrieval, ranking, and product-engineering intent."
        )
        if concern:
            sentence_two = f"{sentence_two.rstrip('.')} while keeping in mind {concern}."
        return _clean_reasoning(sentence_one, sentence_two)

    if rank <= 50:
        sentence_one = f"{title} shows solid fit through {primary}"
        sentence_two = (
            f"{_sentence_case(secondary)}."
            if secondary else
            "The profile has meaningful alignment to the role's search and ML-systems needs."
        )
        if concern:
            sentence_two = f"{sentence_two.rstrip('.')} One watchout is {concern}."
        return _clean_reasoning(sentence_one, sentence_two)

    sentence_one = f"{title} stays in the shortlist because of {primary}"
    sentence_two = (
        f"{_sentence_case(secondary)}."
        if secondary else
        "There is still some role alignment."
    )
    if concern:
        sentence_two = f"{sentence_two.rstrip('.')} The main concern is {concern}."
    return _clean_reasoning(sentence_one, sentence_two)


def _pick_primary_positive(positives: list[str], title: str, years: float) -> str:
    preferred_order = [
        "clear retrieval/search/recommendation evidence",
        "search/vector infrastructure exposure",
        "ranking or evaluation-system evidence",
        "current title aligns with the role",
        "adjacent technical title with transferable fit",
        "years of experience",
        "strong current hiring availability signals",
    ]
    for preferred in preferred_order:
        for positive in positives:
            if preferred in positive:
                return positive
    if positives:
        return positives[0]
    if years:
        return f"{years:.1f} years of experience and a relevant technical profile"
    return f"a technical title fit ({title})"


def _pick_secondary_positive(positives: list[str], primary: str) -> str:
    preferred_order = [
        "ranking or evaluation-system evidence",
        "current title aligns with the role",
        "adjacent technical title with transferable fit",
        "years of experience",
        "search/vector infrastructure exposure",
        "strong current hiring availability signals",
        "strong LLM-adjacent experience",
    ]
    for preferred in preferred_order:
        for positive in positives:
            if positive != primary and preferred in positive:
                return positive
    for positive in positives[1:]:
        if positive != primary:
            return positive
    return ""


def _clean_reasoning(sentence_one: str, sentence_two: str) -> str:
    one = sentence_one.strip()
    two = sentence_two.strip()
    if not one.endswith("."):
        one += "."
    if not two.endswith("."):
        two += "."
    return f"{one} {two}"


def _sentence_case(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    return text[0].upper() + text[1:]
