from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

from src.reasoning import generate_reasoning
from src.text_utils import clamp
from src.types import ScoredCandidate


def submission_score(candidate: ScoredCandidate) -> float:
    score = clamp(float(candidate.final_score), 0.0, 1.0)
    if candidate.features.is_outreach_eligible:
        return score
    return clamp(score * 0.25, 0.0, 0.249999)


def sort_final_candidates(candidates: list[ScoredCandidate]) -> list[ScoredCandidate]:
    return sorted(
        candidates,
        key=lambda c: (
            -round(submission_score(c), 8),
            c.candidate_id,
        ),
    )


def write_submission(out_path: str, candidates: list[ScoredCandidate]) -> None:
    ordered = sort_final_candidates(candidates)[:100]
    with open(out_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, candidate in enumerate(ordered, start=1):
            writer.writerow(
                [
                    candidate.candidate_id,
                    rank,
                    f"{submission_score(candidate):.6f}",
                    generate_reasoning(candidate, rank),
                ]
            )


def validate_submission_csv(validator_path: str, csv_path: str) -> list[str]:
    path = Path(validator_path)
    spec = importlib.util.spec_from_file_location("submission_validator", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load validator from {validator_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.validate_submission(csv_path)
