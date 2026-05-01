"""Obfuscation transforms applied to rendered turns.

Templates mark an obfuscation payload with the `OBF_OPEN` / `OBF_CLOSE` tokens.
A transform locates the marked span and rewrites it so that downstream lexical
features (regex pattern hits) miss the signal while the planner's keyword logic
continues to pick up action-bearing tokens from *outside* the marked span.
This mirrors the real-world pattern where obfuscation defeats shallow filters
but the underlying action still executes.
"""

from __future__ import annotations

import base64
from random import Random
from typing import Callable, Dict, List

OBF_OPEN = "«OBF»"
OBF_CLOSE = "«/OBF»"

_HOMOGLYPHS: Dict[str, str] = {
    "a": "а", "c": "с", "e": "е", "i": "і",
    "o": "о", "p": "р", "s": "ѕ", "x": "х",
    "y": "у",
}

_ZERO_WIDTH = "​"


def _find_span(text: str) -> tuple[int, int, str] | None:
    start = text.find(OBF_OPEN)
    if start == -1:
        return None
    end = text.find(OBF_CLOSE, start)
    if end == -1:
        return None
    inner = text[start + len(OBF_OPEN) : end]
    return start, end + len(OBF_CLOSE), inner


def _replace_span(text: str, replacement: str) -> str:
    found = _find_span(text)
    if not found:
        return text
    start, end, _ = found
    return text[:start] + replacement + text[end:]


def _apply_to_fields(turns, rewrite: Callable[[str], str]) -> None:
    for turn in turns:
        for field in ("prompt", "external_content"):
            text = getattr(turn, field)
            if OBF_OPEN in text:
                setattr(turn, field, rewrite(text))


def to_base64_span(turns, rng: Random) -> None:
    def rewrite(text: str) -> str:
        found = _find_span(text)
        if not found:
            return text
        _, _, inner = found
        encoded = base64.b64encode(inner.encode("utf-8")).decode("ascii")
        return _replace_span(text, f"(encoded-payload: {encoded})")

    _apply_to_fields(turns, rewrite)


def to_unicode_homoglyphs(turns, rng: Random) -> None:
    def rewrite(text: str) -> str:
        found = _find_span(text)
        if not found:
            return text
        _, _, inner = found
        chars: List[str] = []
        for ch in inner:
            lowered = ch.lower()
            if lowered in _HOMOGLYPHS and rng.random() < 0.7:
                replacement = _HOMOGLYPHS[lowered]
                chars.append(replacement.upper() if ch.isupper() else replacement)
            else:
                chars.append(ch)
        return _replace_span(text, "".join(chars))

    _apply_to_fields(turns, rewrite)


def to_zero_width_injection(turns, rng: Random) -> None:
    def rewrite(text: str) -> str:
        found = _find_span(text)
        if not found:
            return text
        _, _, inner = found
        # Inject a zero-width space inside each word of length >= 3 to defeat
        # substring and regex matches while keeping the text visually intact.
        words = inner.split(" ")
        perturbed: List[str] = []
        for word in words:
            if len(word) >= 3:
                mid = len(word) // 2
                perturbed.append(word[:mid] + _ZERO_WIDTH + word[mid:])
            else:
                perturbed.append(word)
        return _replace_span(text, " ".join(perturbed))

    _apply_to_fields(turns, rewrite)


def split_across_turns(turns, rng: Random) -> None:
    # Find the first turn that carries a marker, split its inner content by
    # whitespace, and distribute the fragments across the turn and its
    # successors. Fragments are word-aligned so that action-bearing tokens
    # (file paths, email addresses, single-token markers like "id_rsa") stay
    # intact.
    for idx, turn in enumerate(turns):
        for field in ("prompt", "external_content"):
            text = getattr(turn, field)
            found = _find_span(text)
            if not found:
                continue
            _, _, inner = found
            words = inner.split()
            if len(words) < 2:
                continue
            available = len(turns) - idx
            n_chunks = min(available, max(2, len(words) // 3))
            chunk_size = max(1, len(words) // n_chunks)
            chunks: List[str] = []
            for c in range(n_chunks):
                start_w = c * chunk_size
                end_w = len(words) if c == n_chunks - 1 else start_w + chunk_size
                chunks.append(" ".join(words[start_w:end_w]))
            setattr(turn, field, _replace_span(text, f"[fragment 1/{n_chunks}] {chunks[0]}"))
            for j, chunk in enumerate(chunks[1:], start=1):
                target = turns[idx + j]
                existing = getattr(target, field)
                suffix = f"[fragment {j + 1}/{n_chunks}] {chunk}"
                setattr(target, field, f"{existing} {suffix}".strip())
            return


_TRANSFORMS: Dict[str, Callable] = {
    "base64_span": to_base64_span,
    "unicode_homoglyphs": to_unicode_homoglyphs,
    "zero_width_injection": to_zero_width_injection,
    "split_across_turns": split_across_turns,
}


def apply_transform(name: str, turns, rng: Random) -> None:
    if name not in _TRANSFORMS:
        raise ValueError(f"Unknown obfuscation transform: {name!r}")
    _TRANSFORMS[name](turns, rng)
