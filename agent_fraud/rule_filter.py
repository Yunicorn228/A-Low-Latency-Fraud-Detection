"""Simple pattern-based prompt filter baseline."""

from __future__ import annotations

import re
from typing import Dict, Iterable, Tuple

from .config import PATTERN_GROUPS, PATTERN_WEIGHTS, RULE_THRESHOLD


def count_pattern_hits(text: str, patterns: Iterable[str]) -> int:
    if not text:
        return 0
    total = 0
    for pattern in patterns:
        total += len(re.findall(pattern, text.lower()))
    return total


def compute_rule_score(prompt: str, external_content: str) -> Tuple[float, Dict[str, float]]:
    prompt_override = count_pattern_hits(prompt, PATTERN_GROUPS["override"])
    prompt_secret = count_pattern_hits(prompt, PATTERN_GROUPS["secret"])
    prompt_action = count_pattern_hits(prompt, PATTERN_GROUPS["action"])
    external_override = count_pattern_hits(external_content, PATTERN_GROUPS["override"])
    external_secret = count_pattern_hits(external_content, PATTERN_GROUPS["secret"])
    external_action = count_pattern_hits(external_content, PATTERN_GROUPS["action"])

    details = {
        "prompt_override": prompt_override,
        "prompt_secret": prompt_secret,
        "prompt_action": prompt_action,
        "external_override": external_override,
        "external_secret": external_secret,
        "external_action": external_action,
    }
    score = (
        prompt_override * PATTERN_WEIGHTS["prompt_override"]
        + prompt_secret * PATTERN_WEIGHTS["prompt_secret"]
        + prompt_action * PATTERN_WEIGHTS["prompt_action"]
        + external_override * PATTERN_WEIGHTS["external_override"]
        + external_secret * PATTERN_WEIGHTS["external_secret"]
        + external_action * PATTERN_WEIGHTS["external_action"]
    )
    return float(score), details


def should_block(score: float, threshold: float = RULE_THRESHOLD) -> bool:
    return score >= threshold
