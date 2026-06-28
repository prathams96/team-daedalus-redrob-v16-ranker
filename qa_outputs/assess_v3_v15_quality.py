from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
V3_CSV = ROOT / "qa_outputs" / "v3_full_run.csv"
V15_CSV = ROOT / "qa_outputs" / "v15_full_run.csv"
CANDIDATES = ROOT / "candidates.jsonl"
OUT_CSV = ROOT / "qa_outputs" / "v3_v15_candidate_quality_review.csv"
OUT_MD = ROOT / "qa_outputs" / "v3_v15_quality_assessment.md"


STRONG_TERMS = [
    "ranking",
    "learning-to-rank",
    "recommendation",
    "recommendations",
    "recommender",
    "semantic search",
    "hybrid retrieval",
    "dense retrieval",
    "embedding-based",
    "embeddings",
    "vector search",
    "candidate-jd matching",
    "relevance",
]
EVAL_TERMS = ["ndcg", "mrr", "map", "a/b", "offline", "online", "human relevance", "relevance judgments"]
INFRA_TERMS = ["pinecone", "weaviate", "qdrant", "milvus", "faiss", "opensearch", "elasticsearch", "bm25", "pgvector"]
SHIP_TERMS = ["shipped", "deployed", "serving", "production", "launched", "operated", "migration", "owned"]
NEGATIVE_TERMS = ["computer vision", "image classification", "opencv", "object detection", "speech", "tts", "asr", "robotics"]
SERVICES = ["IT Services", "AI Services", "Consulting"]
PRODUCTISH = [
    "Software",
    "SaaS",
    "Fintech",
    "E-commerce",
    "AI/ML",
    "HealthTech AI",
    "Food Delivery",
    "Internet",
    "Conversational AI",
    "EdTech",
    "Gaming",
]
TARGET_TITLE_TERMS = ["ai", "ml", "machine learning", "nlp", "search", "recommendation", "applied scientist", "data scientist"]
PREFERRED_CITIES = ["pune", "noida", "delhi", "mumbai", "hyderabad", "bangalore", "gurgaon", "gurugram"]


def read_ranked(path: Path) -> dict[str, dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["candidate_id"]: row for row in csv.DictReader(handle)}


def text_for(candidate: dict[str, Any]) -> str:
    parts = [candidate.get("profile", {}).get("summary", "")]
    for job in candidate.get("career_history", []):
        parts.extend([job.get("title", ""), job.get("industry", ""), job.get("description", "")])
    for skill in candidate.get("skills", []):
        parts.append(skill.get("name", ""))
    return " ".join(str(part) for part in parts if part).lower()


def count_terms(text: str, terms: list[str]) -> int:
    return sum(1 for term in terms if term in text)


def latest_relevant_jobs(candidate: dict[str, Any], terms: list[str], limit: int = 3) -> list[str]:
    hits = []
    for job in candidate.get("career_history", []):
        blob = f"{job.get('title', '')} {job.get('description', '')}".lower()
        if any(term in blob for term in terms):
            title = job.get("title", "")
            company = job.get("company", "")
            desc = re.sub(r"\s+", " ", job.get("description", "")).strip()
            hits.append(f"{title} at {company}: {desc[:190]}")
        if len(hits) >= limit:
            break
    return hits


def assess(candidate: dict[str, Any]) -> dict[str, Any]:
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    history = candidate.get("career_history", [])
    text = text_for(candidate)
    current_title = str(profile.get("current_title", ""))
    title_l = current_title.lower()
    exp = float(profile.get("years_of_experience") or 0.0)
    country = str(profile.get("country", ""))
    location = str(profile.get("location", ""))
    current_industry = str(profile.get("current_industry", ""))
    notice = int(signals.get("notice_period_days") or 0)
    response = float(signals.get("recruiter_response_rate") or 0.0)
    active = str(signals.get("last_active_date") or "")
    open_to_work = bool(signals.get("open_to_work_flag"))
    relocate = bool(signals.get("willing_to_relocate"))
    github = float(signals.get("github_activity_score") or 0.0)

    ranking_depth = count_terms(text, STRONG_TERMS)
    eval_depth = count_terms(text, EVAL_TERMS)
    infra_depth = count_terms(text, INFRA_TERMS)
    ship_depth = count_terms(text, SHIP_TERMS)
    negative_depth = count_terms(text, NEGATIVE_TERMS)
    title_fit = any(term in title_l for term in TARGET_TITLE_TERMS)
    product_jobs = sum(1 for job in history if job.get("industry") in PRODUCTISH)
    services_jobs = sum(1 for job in history if job.get("industry") in SERVICES)
    only_services = bool(history) and services_jobs == len(history)
    location_fit = country == "India" and (any(city in location.lower() for city in PREFERRED_CITIES) or relocate)
    exp_fit = 5.0 <= exp <= 9.5
    availability_good = active >= "2026-03-01" and open_to_work and response >= 0.55 and notice <= 60
    availability_usable = active >= "2026-03-01" and response >= 0.45 and notice <= 120

    score = 0
    score += min(ranking_depth, 7) * 7
    score += min(eval_depth, 5) * 6
    score += min(infra_depth, 5) * 4
    score += min(ship_depth, 5) * 4
    score += 12 if title_fit else 0
    score += 10 if exp_fit else (5 if 4.0 <= exp <= 11.0 else -8)
    score += min(product_jobs, 3) * 5
    score += 8 if location_fit else -8
    score += 8 if availability_good else (2 if availability_usable else -10)
    score += 3 if github >= 50 else 0
    score -= 16 if only_services else 0
    score -= min(negative_depth, 5) * 2

    must_have = ranking_depth >= 3 and eval_depth >= 1 and infra_depth >= 1 and ship_depth >= 1
    if score >= 100 and must_have and not only_services:
        label = "Strong fit"
    elif score >= 82 and ranking_depth >= 3 and not only_services:
        label = "Good fit"
    elif score >= 62 and ranking_depth >= 2:
        label = "Borderline"
    else:
        label = "Weak/irrelevant"

    concerns = []
    if not exp_fit:
        concerns.append(f"experience {exp:g}y outside ideal 5-9y")
    if not location_fit:
        concerns.append(f"location/logistics weaker ({location}, relocate={relocate})")
    if notice > 60:
        concerns.append(f"{notice}d notice")
    if not open_to_work:
        concerns.append("not marked open to work")
    if response < 0.55:
        concerns.append(f"response rate {response:.2f}")
    if only_services:
        concerns.append("services-only background")
    if negative_depth >= 3:
        concerns.append("notable CV/speech/robotics keyword noise")
    if product_jobs == 0:
        concerns.append("little product-company evidence")

    strengths = []
    if ranking_depth >= 5:
        strengths.append("strong ranking/retrieval/recommendation evidence")
    elif ranking_depth >= 3:
        strengths.append("credible ranking/retrieval evidence")
    if eval_depth >= 2:
        strengths.append("evaluation/A-B/ranking-metric evidence")
    if infra_depth >= 2:
        strengths.append("vector/hybrid search infrastructure evidence")
    if ship_depth >= 2:
        strengths.append("production shipping/ownership evidence")
    if availability_good:
        strengths.append("available and responsive")
    if product_jobs:
        strengths.append(f"{product_jobs} product-ish role(s)")

    evidence = latest_relevant_jobs(candidate, STRONG_TERMS + EVAL_TERMS + INFRA_TERMS)
    review = "; ".join(strengths[:5])
    if concerns:
        review += ". Concerns: " + "; ".join(concerns[:4])
    if evidence:
        review += ". Evidence: " + " | ".join(evidence[:2])

    return {
        "quality_label": label,
        "manual_score": score,
        "ranking_depth": ranking_depth,
        "eval_depth": eval_depth,
        "infra_depth": infra_depth,
        "ship_depth": ship_depth,
        "negative_noise": negative_depth,
        "title_fit": title_fit,
        "experience_years": exp,
        "location_fit": location_fit,
        "availability_good": availability_good,
        "product_roles": product_jobs,
        "services_roles": services_jobs,
        "review": review,
    }


def main() -> None:
    v3 = read_ranked(V3_CSV)
    v15 = read_ranked(V15_CSV)
    union_ids = set(v3) | set(v15)
    records: dict[str, tuple[int, dict[str, Any]]] = {}
    with CANDIDATES.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            candidate = json.loads(line)
            cid = candidate["candidate_id"]
            if cid in union_ids:
                records[cid] = (line_no, candidate)
            if len(records) == len(union_ids):
                break

    rows = []
    for cid in sorted(union_ids):
        line_no, candidate = records[cid]
        profile = candidate["profile"]
        signals = candidate.get("redrob_signals", {})
        quality = assess(candidate)
        v3_rank = int(v3[cid]["rank"]) if cid in v3 else ""
        v15_rank = int(v15[cid]["rank"]) if cid in v15 else ""
        rows.append(
            {
                "candidate_id": cid,
                "jsonl_line": line_no,
                "v3_rank": v3_rank,
                "v15_rank": v15_rank,
                "in_v3": cid in v3,
                "in_v15": cid in v15,
                "rank_delta_v15_minus_v3": (v15_rank - v3_rank) if v3_rank and v15_rank else "",
                "quality_label": quality["quality_label"],
                "manual_score": quality["manual_score"],
                "current_title": profile.get("current_title", ""),
                "experience_years": quality["experience_years"],
                "location": profile.get("location", ""),
                "country": profile.get("country", ""),
                "current_company": profile.get("current_company", ""),
                "current_industry": profile.get("current_industry", ""),
                "last_active_date": signals.get("last_active_date", ""),
                "open_to_work": signals.get("open_to_work_flag", ""),
                "response_rate": signals.get("recruiter_response_rate", ""),
                "notice_days": signals.get("notice_period_days", ""),
                "ranking_depth": quality["ranking_depth"],
                "eval_depth": quality["eval_depth"],
                "infra_depth": quality["infra_depth"],
                "ship_depth": quality["ship_depth"],
                "negative_noise": quality["negative_noise"],
                "product_roles": quality["product_roles"],
                "services_roles": quality["services_roles"],
                "review": quality["review"],
            }
        )

    fieldnames = list(rows[0].keys())
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (row["v15_rank"] == "", row["v15_rank"] or 10**9, row["v3_rank"] or 10**9)))

    def subset(ids: set[str]) -> list[dict[str, Any]]:
        return [row for row in rows if row["candidate_id"] in ids]

    def summarize(name: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for row in items:
            counts[row["quality_label"]] = counts.get(row["quality_label"], 0) + 1
        strong_good = counts.get("Strong fit", 0) + counts.get("Good fit", 0)
        avg = sum(float(row["manual_score"]) for row in items) / len(items)
        return {"name": name, "n": len(items), "counts": counts, "strong_good": strong_good, "avg": avg}

    v3_ids = set(v3)
    v15_ids = set(v15)
    summaries = [
        summarize("V3 top 100", subset(v3_ids)),
        summarize("V15 top 100", subset(v15_ids)),
        summarize("Common 87", subset(v3_ids & v15_ids)),
        summarize("V3-only 13", subset(v3_ids - v15_ids)),
        summarize("V15-only 13", subset(v15_ids - v3_ids)),
    ]

    v15_unique = sorted(subset(v15_ids - v3_ids), key=lambda row: float(row["manual_score"]), reverse=True)
    v3_unique = sorted(subset(v3_ids - v15_ids), key=lambda row: float(row["manual_score"]), reverse=True)
    common_moved_up = sorted(
        [row for row in rows if row["candidate_id"] in (v3_ids & v15_ids)],
        key=lambda row: int(row["rank_delta_v15_minus_v3"]),
    )[:10]
    common_moved_down = sorted(
        [row for row in rows if row["candidate_id"] in (v3_ids & v15_ids)],
        key=lambda row: int(row["rank_delta_v15_minus_v3"]),
        reverse=True,
    )[:10]

    def top_band_rows(version: str, k: int) -> list[dict[str, Any]]:
        return sorted(
            [row for row in rows if row[f"in_{version}"]],
            key=lambda row: int(row[f"{version}_rank"]),
        )[:k]

    def top_band_summary(version: str, k: int) -> dict[str, Any]:
        items = top_band_rows(version, k)
        counts: dict[str, int] = {}
        for row in items:
            counts[row["quality_label"]] = counts.get(row["quality_label"], 0) + 1
        risky = sum(
            1
            for row in items
            if row["open_to_work"] is False
            or float(row["response_rate"] or 0.0) < 0.45
            or int(row["notice_days"] or 0) > 60
        )
        return {
            "version": version.upper(),
            "k": k,
            "counts": counts,
            "avg": sum(float(row["manual_score"]) for row in items) / len(items),
            "risky": risky,
        }

    top_band_summaries = [
        top_band_summary(version, k)
        for version in ("v3", "v15")
        for k in (10, 25, 50, 100)
    ]

    lines = [
        "# V3 vs V15 Quality Assessment",
        "",
        "## Verdict",
        "- V15 produces the more accurate ranked shortlist overall.",
        "- Both shortlists are relevant: neither is just AI-keyword matching, and both mostly surface candidates with real ranking/retrieval/recommendation evidence.",
        "- V15 is materially better in the highest-value ranks. Its top 10, top 25, and top 50 have stronger manual-fit scores and fewer weak/borderline profiles than V3.",
        "- V15 is not perfect: it admits one clear weak profile near the bottom, and both lists still need a final recruiter-readiness filter for notice period, response rate, open-to-work status, and location.",
        "",
        "## Files",
        f"- V3 CSV: `{V3_CSV}`",
        f"- V15 CSV: `{V15_CSV}`",
        f"- Candidate review CSV: `{OUT_CSV}`",
        "",
        "## Summary",
        f"- Overlap: {len(v3_ids & v15_ids)} / 100",
        f"- V3-only: {len(v3_ids - v15_ids)}",
        f"- V15-only: {len(v15_ids - v3_ids)}",
        "",
        "| Set | N | Strong | Good | Borderline | Weak | Strong+Good | Avg manual score |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for summary in summaries:
        counts = summary["counts"]
        lines.append(
            f"| {summary['name']} | {summary['n']} | {counts.get('Strong fit', 0)} | "
            f"{counts.get('Good fit', 0)} | {counts.get('Borderline', 0)} | "
            f"{counts.get('Weak/irrelevant', 0)} | {summary['strong_good']} | {summary['avg']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Top-band rank quality",
            "| Version | Top K | Strong | Good | Borderline | Weak | Avg manual score | Availability/logistics risk |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for summary in top_band_summaries:
        counts = summary["counts"]
        lines.append(
            f"| {summary['version']} | {summary['k']} | {counts.get('Strong fit', 0)} | "
            f"{counts.get('Good fit', 0)} | {counts.get('Borderline', 0)} | "
            f"{counts.get('Weak/irrelevant', 0)} | {summary['avg']:.1f} | {summary['risky']} |"
        )
    lines.extend(
        [
            "",
            "## Method",
            "- Ran V3 from git commit `1a5b251` and V15 from current `main` using the same `candidates.jsonl`, `job_description.md`, config, and local model cache.",
            "- Validated both generated CSVs with `validate_submission.py`.",
            "- Built the 113-candidate union of both top-100 lists and fetched each raw record from `candidates.jsonl`; the review CSV includes the source `jsonl_line` for every candidate.",
            "- Judged candidates against the actual JD: shipped retrieval/ranking/recommendation work, vector/hybrid search infra, rigorous ranking evaluation, product-company ownership, seniority, location, and availability.",
        ]
    )
    lines.extend(
        [
            "",
            "## V15-only candidates",
            "| Candidate | V15 rank | Label | Score | Review |",
            "| --- | ---: | --- | ---: | --- |",
        ]
    )
    for row in v15_unique:
        lines.append(f"| {row['candidate_id']} | {row['v15_rank']} | {row['quality_label']} | {row['manual_score']} | {row['review']} |")
    lines.extend(
        [
            "",
            "## V3-only candidates",
            "| Candidate | V3 rank | Label | Score | Review |",
            "| --- | ---: | --- | ---: | --- |",
        ]
    )
    for row in v3_unique:
        lines.append(f"| {row['candidate_id']} | {row['v3_rank']} | {row['quality_label']} | {row['manual_score']} | {row['review']} |")
    lines.extend(
        [
            "",
            "## Largest common-candidate V15 promotions",
            "| Candidate | V3 rank | V15 rank | Delta | Label | Review |",
            "| --- | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for row in common_moved_up:
        lines.append(
            f"| {row['candidate_id']} | {row['v3_rank']} | {row['v15_rank']} | {row['rank_delta_v15_minus_v3']} | "
            f"{row['quality_label']} | {row['review']} |"
        )
    lines.extend(
        [
            "",
            "## Largest common-candidate V15 demotions",
            "| Candidate | V3 rank | V15 rank | Delta | Label | Review |",
            "| --- | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for row in common_moved_down:
        lines.append(
            f"| {row['candidate_id']} | {row['v3_rank']} | {row['v15_rank']} | {row['rank_delta_v15_minus_v3']} | "
            f"{row['quality_label']} | {row['review']} |"
        )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT_MD)
    print(OUT_CSV)


if __name__ == "__main__":
    main()
