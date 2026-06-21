from __future__ import annotations

import datetime as dt
from typing import Any

from src.text_utils import join_nonempty, normalize_text
from src.types import CareerEntry, NormalizedCandidate


def parse_date(value: str | None) -> dt.date | None:
    if not value:
        return None
    try:
        return dt.date.fromisoformat(value)
    except ValueError:
        return None


def days_since(value: str | None, reference_date: dt.date) -> int | None:
    parsed = parse_date(value)
    if not parsed:
        return None
    return (reference_date - parsed).days


def normalize_candidate(raw: dict[str, Any]) -> NormalizedCandidate:
    profile = raw.get("profile", {})
    skills = raw.get("skills", [])
    career_history_raw = raw.get("career_history", [])
    redrob = raw.get("redrob_signals", {})
    education = raw.get("education", [])

    current_title = str(profile.get("current_title") or "")
    current_company = str(profile.get("current_company") or "")
    current_industry = str(profile.get("current_industry") or "")
    summary = str(profile.get("summary") or "")
    headline = str(profile.get("headline") or "")
    location = str(profile.get("location") or "")
    country = str(profile.get("country") or "")

    career_history: list[CareerEntry] = []
    evidence_parts: list[str] = [headline, summary]
    for item in career_history_raw[:5]:
        title = str(item.get("title") or "")
        company = str(item.get("company") or "")
        industry = str(item.get("industry") or "")
        description = str(item.get("description") or "")
        duration = float(item.get("duration_months") or 0.0)
        entry = CareerEntry(
            title=title,
            title_norm=normalize_text(title),
            company=company,
            industry=industry,
            description=description,
            duration_months=duration,
            is_current=bool(item.get("is_current")),
        )
        career_history.append(entry)
        evidence_parts.append(join_nonempty([title, company, industry, description]))

    skill_names = [str(item.get("name") or "") for item in skills if item.get("name")]
    evidence_parts.append(" ".join(skill_names[:30]))

    profile_text = join_nonempty([headline, summary, current_title, current_company, current_industry])
    evidence_text = join_nonempty(evidence_parts)

    return NormalizedCandidate(
        candidate_id=str(raw.get("candidate_id")),
        raw=raw,
        profile_text=profile_text,
        evidence_text=evidence_text,
        summary=summary,
        current_title=current_title,
        current_title_norm=normalize_text(current_title),
        current_company=current_company,
        current_industry=normalize_text(current_industry),
        location=location,
        country=normalize_text(country),
        years_of_experience=float(profile.get("years_of_experience") or 0.0),
        skills=skill_names,
        skills_norm=[normalize_text(name) for name in skill_names],
        skill_records=skills,
        career_history=career_history,
        education=education,
        behavioral_signals=redrob,
        profile_completeness=float(redrob.get("profile_completeness_score") or 0.0),
    )
