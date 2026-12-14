"""Text preprocessing and input validation utilities for CampusPulse-AI."""

from __future__ import annotations

import re
from typing import Iterable

SENTIMENT_LABELS: tuple[str, ...] = ("Positive", "Negative", "Neutral")

CATEGORY_LABELS: tuple[str, ...] = (
    "Academics",
    "Faculty",
    "Infrastructure",
    "Library",
    "Hostel",
    "Canteen",
    "Transportation",
    "Administration",
)

DEPARTMENTS: tuple[str, ...] = (
    "Computer Science",
    "Information Technology",
    "Electronics & Communication",
    "Mechanical Engineering",
    "Civil Engineering",
    "Electrical Engineering",
    "Management (MBA)",
    "Science & Humanities",
)

_CONTRACTIONS: dict[str, str] = {
    "can't": "cannot",
    "won't": "will not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "couldn't": "could not",
    "shouldn't": "should not",
    "wouldn't": "would not",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "i'm": "i am",
    "we're": "we are",
    "they're": "they are",
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")
_ALPHA_WORD_RE = re.compile(r"[a-zA-Z]{2,}")


def clean_text(text: str) -> str:
    """Clean and normalize feedback text for TF-IDF vectorization.

    Preserves negation words (such as 'not' and 'never') because they carry
    essential sentiment meaning for Logistic Regression classification.
    """
    if not isinstance(text, str):
        return ""

    normalized = text.strip().lower()
    if not normalized:
        return ""

    normalized = _URL_RE.sub(" ", normalized)
    normalized = _EMAIL_RE.sub(" ", normalized)

    for contraction, expanded in _CONTRACTIONS.items():
        normalized = re.sub(rf"\b{re.escape(contraction)}\b", expanded, normalized)

    normalized = _NON_ALNUM_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def preprocess_series(texts: Iterable[str]) -> list[str]:
    """Apply clean_text across an iterable of raw feedback strings."""
    return [clean_text(item) for item in texts]


def validate_feedback_text(
    text: str,
    min_length: int = 10,
    max_length: int = 2000,
) -> tuple[bool, str]:
    """Validate raw student feedback before prediction or storage.

    Returns (is_valid, message).
    """
    if not isinstance(text, str):
        return False, "Feedback must be valid text."

    stripped = text.strip()
    if not stripped:
        return False, "Please enter your feedback before submitting."

    if len(stripped) < min_length:
        return (
            False,
            f"Feedback is too short. Please write at least {min_length} characters.",
        )

    if len(stripped) > max_length:
        return (
            False,
            f"Feedback exceeds the {max_length}-character limit ({len(stripped)} entered).",
        )

    alpha_words = _ALPHA_WORD_RE.findall(stripped)
    if len(alpha_words) < 2:
        return (
            False,
            "Please enter meaningful words describing your feedback or concern.",
        )

    cleaned = clean_text(stripped)
    if len(cleaned) < 3:
        return False, "Feedback could not be processed. Please include clear text."

    return True, "Valid feedback."
