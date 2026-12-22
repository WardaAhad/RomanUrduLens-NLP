"""Shared text preprocessing pipeline for RomanUrduLens.

This module exposes a single ``clean_text`` function used identically across
training, evaluation, explainability, and Flask app inference so that
preprocessing can never drift between offline and live predictions.
"""

from __future__ import annotations

import re

from src.normalization_map import (
    EMOJI_TOKEN_MAP,
    NORMALIZATION_MAP_VERSION,
    ROMAN_URDU_STOPWORDS,
    SPELLING_NORMALIZATION_MAP,
)

PREPROCESSING_VERSION: str = NORMALIZATION_MAP_VERSION

# Precompiled regex patterns for speed and consistency.
_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
_HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]+)")
# 3 or more repeated characters -> 2 (e.g. "bohaaaat" -> "bohaat").
_REPEAT_CHARS_RE = re.compile(r"(.)\1{2,}")
# Keep letters, digits, underscores (for emoji_* tokens), whitespace, '!' and '?'.
_PUNCT_EXCEPT_EMOTION_RE = re.compile(r"[^\w\s!?]", flags=re.UNICODE)
# Separate '!' and '?' into standalone tokens.
_EXCLAIM_QUESTION_RE = re.compile(r"([!?])")
_WHITESPACE_RE = re.compile(r"\s+")

# Sort emoji keys longest-first so multi-codepoint emojis match before bases.
_SORTED_EMOJIS: list[tuple[str, str]] = sorted(
    ((k, v) for k, v in EMOJI_TOKEN_MAP.items() if not k.startswith(" ")),
    key=lambda kv: len(kv[0]),
    reverse=True,
)


def _replace_emojis(text: str) -> str:
    """Replace known emojis with space-padded ``emoji_*`` tokens."""
    for emoji, token in _SORTED_EMOJIS:
        if emoji in text:
            text = text.replace(emoji, f" {token} ")
    return text


def clean_text(text: str, remove_stopwords: bool = False) -> str:
    """Clean and normalize a Roman Urdu (or code-mixed) text string.

    Processing order strictly follows Section 6 of the specification:
    1. Convert to lowercase.
    2. Remove URLs, email addresses, and ``@mentions``. Keep hashtag text.
    3. Normalize repeated characters (3+ repeats -> 2).
    4. Replace known emojis with text tokens (e.g., ``emoji_laugh``).
    5. Remove punctuation except ``!`` and ``?`` (kept as separate tokens).
    6. Apply conservative spelling normalization dictionary.
    7. Keep negation words (never removed even if ``remove_stopwords=True``).
    8. Collapse extra whitespace.

    Note: Emoji replacement runs before punctuation removal so that emoji
    codepoints are preserved as descriptive ``emoji_*`` tokens instead of
    being stripped as punctuation.

    Args:
        text: Raw input comment string.
        remove_stopwords: Optional flag used only during TF-IDF baseline
            ablation. Never removes negation words.

    Returns:
        Normalized, whitespace-collapsed string. Empty string for empty/non-text
        inputs.
    """
    if text is None or not isinstance(text, str):
        return ""

    # 1. Lowercase
    s = text.lower()

    # 2. Remove URLs, emails, @mentions; unwrap hashtags
    s = _URL_RE.sub(" ", s)
    s = _EMAIL_RE.sub(" ", s)
    s = _MENTION_RE.sub(" ", s)
    s = _HASHTAG_RE.sub(r" \1 ", s)

    # 3. Map emojis to text tokens before punctuation stripping
    s = _replace_emojis(s)

    # 4. Normalize repeated characters: 3+ repeats -> 2
    s = _REPEAT_CHARS_RE.sub(r"\1\1", s)

    # 5. Remove punctuation except '!' and '?', and space-separate '!' / '?'
    s = _PUNCT_EXCEPT_EMOTION_RE.sub(" ", s)
    s = _EXCLAIM_QUESTION_RE.sub(r" \1 ", s)

    # 6. Collapse whitespace and tokenize for spelling normalization
    tokens = _WHITESPACE_RE.split(s.strip())
    normalized_tokens: list[str] = []
    for token in tokens:
        if not token:
            continue
        mapped = SPELLING_NORMALIZATION_MAP.get(token, token)
        if remove_stopwords and mapped in ROMAN_URDU_STOPWORDS:
            continue
        normalized_tokens.append(mapped)

    # 7. Return collapsed string
    return " ".join(normalized_tokens)


def format_context_input(text: str, context: str | None = None) -> str:
    """Format an optional previous message (context) and reply identically.

    Uses the documented marker format:
        ``[CONTEXT] <previous message> [REPLY] <reply>``

    When passed through ``clean_text``, brackets are removed leaving the plain
    markers ``context`` and ``reply`` around the cleaned segments.

    Args:
        text: The reply / main comment text.
        context: Optional previous message in the conversation.

    Returns:
        Formatted raw input string ready for ``clean_text``.
    """
    clean_ctx = (context or "").strip()
    reply = (text or "").strip()
    if clean_ctx:
        return f"[CONTEXT] {clean_ctx} [REPLY] {reply}"
    return reply


def preprocess_steps(text: str) -> list[dict[str, str]]:
    """Return an ordered step-by-step trace of ``clean_text`` for live inspection.

    Uses the exact same compiled regex patterns and ``SPELLING_NORMALIZATION_MAP``
    so the UI Preprocessing Lab can never disagree with model inference.
    """
    if text is None or not isinstance(text, str):
        return []

    raw = text
    s1 = raw.lower()
    s2 = _URL_RE.sub(" ", s1)
    s2 = _EMAIL_RE.sub(" ", s2)
    s2 = _MENTION_RE.sub(" ", s2)
    s2 = _HASHTAG_RE.sub(r" \1 ", s2)
    s3 = _replace_emojis(s2)
    s4 = _REPEAT_CHARS_RE.sub(r"\1\1", s3)
    s5 = _PUNCT_EXCEPT_EMOTION_RE.sub(" ", s4)
    s5 = _EXCLAIM_QUESTION_RE.sub(r" \1 ", s5)
    raw_tokens = [t for t in _WHITESPACE_RE.split(s5.strip()) if t]
    mapped_tokens = [SPELLING_NORMALIZATION_MAP.get(t, t) for t in raw_tokens]
    s6 = " ".join(mapped_tokens)

    changed_words = [
        f"{orig} -> {norm}"
        for orig, norm in zip(raw_tokens, mapped_tokens)
        if orig != norm
    ]

    return [
        {"step": "1. Raw Input", "output": raw.strip()},
        {"step": "2. Lowercase + Noise Removed", "output": " ".join(_WHITESPACE_RE.split(s2.strip()))},
        {"step": "3. Emoji Tokens Mapped", "output": " ".join(_WHITESPACE_RE.split(s3.strip()))},
        {"step": "4. Repeats Collapsed (3+ -> 2)", "output": " ".join(_WHITESPACE_RE.split(s4.strip()))},
        {"step": "5. Punctuation Filtered (keep ! ?)", "output": " ".join(raw_tokens)},
        {
            "step": "6. Conservative Spelling Normalization",
            "output": s6,
            "changes": ", ".join(changed_words) if changed_words else "No spelling variants rewritten",
        },
    ]
