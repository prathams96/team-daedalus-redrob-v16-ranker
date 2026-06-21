from __future__ import annotations

import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\+\#\.\-/]*")
SPACE_RE = re.compile(r"\s+")


def normalize_text(value: str | None) -> str:
    if not value:
        return ""
    lowered = value.lower().replace("&", " and ")
    lowered = re.sub(r"[^a-z0-9\+\#\.\-/\s]", " ", lowered)
    return SPACE_RE.sub(" ", lowered).strip()


def tokenize(value: str | None) -> list[str]:
    return TOKEN_RE.findall(normalize_text(value))


def join_nonempty(parts: list[str]) -> str:
    return " ".join(part.strip() for part in parts if part and part.strip())


def contains_any(text: str, phrases: list[str]) -> bool:
    norm = f" {normalize_text(text)} "
    for phrase in phrases:
        p = normalize_text(phrase)
        if p and f" {p} " in norm:
            return True
    return False


def count_phrase_hits(text: str, phrases: list[str]) -> int:
    norm = f" {normalize_text(text)} "
    hits = 0
    for phrase in phrases:
        p = normalize_text(phrase)
        if p and f" {p} " in norm:
            hits += 1
    return hits


def overlap_ratio(tokens_a: list[str], tokens_b: list[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    return len(set_a & set_b) / max(1, len(set_a | set_b))


def cosine_counter(counter_a: Counter[str], counter_b: Counter[str]) -> float:
    if not counter_a or not counter_b:
        return 0.0
    common = set(counter_a) & set(counter_b)
    numerator = sum(counter_a[t] * counter_b[t] for t in common)
    denom_a = math.sqrt(sum(v * v for v in counter_a.values()))
    denom_b = math.sqrt(sum(v * v for v in counter_b.values()))
    if not denom_a or not denom_b:
        return 0.0
    return numerator / (denom_a * denom_b)


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def smooth_peak(value: float, low: float, high: float, spread: float = 3.0) -> float:
    if value <= 0:
        return 0.0
    if low <= value <= high:
        return 1.0
    if value < low:
        return clamp(1.0 - ((low - value) / spread), 0.0, 1.0)
    return clamp(1.0 - ((value - high) / spread), 0.0, 1.0)
