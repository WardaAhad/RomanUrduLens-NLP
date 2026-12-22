"""Model-agnostic leave-one-word-out explainability for RomanUrduLens.

Implements Section 7.6 strictly:
1. Predict probabilities for the full text (including optional context).
2. Remove each word in the reply one at a time, re-predict (in one batch call),
   and measure ``delta = P(predicted_class | full) - P(predicted_class | without_word)``.
3. Words whose removal most decreases the predicted-class probability are the
   most influential; flag the top 5 for highlighting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.predict import ModelNotTrainedError, load_models
from src.preprocessing import clean_text, format_context_input

MAX_EXPLAIN_WORDS: int = 40
TOP_K_HIGHLIGHT: int = 5

POSITIVE_LABELS: frozenset[str] = frozenset({"positive", "joy"})
NEGATIVE_LABELS: frozenset[str] = frozenset({"negative", "anger", "disgust", "sadness", "fear"})


@dataclass(frozen=True)
class WordInfluence:
    """Influence score for a single word in the analyzed comment."""

    word: str
    influence: float
    direction: str  # "positive" | "negative" | "neutral"
    is_top: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "word": self.word,
            "influence": round(float(self.influence), 4),
            "direction": self.direction,
            "is_top": self.is_top,
        }


def _direction_for_label(label: str, influence: float) -> str:
    """Determine highlight color direction per Section 7.6."""
    if influence <= 0.0:
        return "neutral"
    if label in POSITIVE_LABELS:
        return "positive"
    if label in NEGATIVE_LABELS:
        return "negative"
    return "neutral"


def important_words(
    text: str,
    task: str = "sentiment",
    context: str | None = None,
    top_k: int = TOP_K_HIGHLIGHT,
) -> list[WordInfluence]:
    """Compute leave-one-word-out influence scores for words in ``text``.

    Args:
        text: The raw comment (reply) to explain.
        task: Either ``"sentiment"`` or ``"emotion"``.
        context: Optional previous message (kept fixed while ablating reply words).
        top_k: Number of top influential words to mark ``is_top=True``.

    Returns:
        List of ``WordInfluence`` items sorted by descending influence.

    Raises:
        ValueError: If ``task`` is not ``"sentiment"`` or ``"emotion"``.
        ModelNotTrainedError: If the requested model artifact is missing.
    """
    if task not in ("sentiment", "emotion"):
        raise ValueError(f"Unsupported task {task!r}. Expected 'sentiment' or 'emotion'.")

    bundle = load_models()
    task_model = bundle.sentiment if task == "sentiment" else bundle.emotion
    if task_model is None:
        raise ModelNotTrainedError(
            bundle.errors.get(task, f"Model not trained yet for '{task}'.")
        )

    cleaned_reply = clean_text(text)
    reply_tokens = cleaned_reply.split()
    if not reply_tokens:
        return []

    # Cap perturbations on very long comments so interactive UI stays snappy.
    eval_tokens = reply_tokens[:MAX_EXPLAIN_WORDS]
    full_cleaned = clean_text(format_context_input(text, context))

    # Build batch: index 0 is full input, indices 1..M omit token i-1.
    ctx_prefix = ""
    if context and context.strip():
        ctx_clean = clean_text(context)
        if ctx_clean:
            ctx_prefix = f"context {ctx_clean} reply "

    batch_texts = [full_cleaned]
    for i in range(len(eval_tokens)):
        ablated = reply_tokens[:i] + reply_tokens[i + 1 :]
        batch_texts.append(f"{ctx_prefix}{' '.join(ablated)}".strip())

    probs = task_model.predict_proba_cleaned(batch_texts)
    full_probs = probs[0]
    pred_idx = int(np.argmax(full_probs))
    pred_label = task_model.classes[pred_idx]
    base_prob = float(full_probs[pred_idx])

    # Measure positive drop in predicted-class probability when removing each word.
    # Aggregate by word keeping the max influence if a word repeats.
    word_best: dict[str, float] = {}
    for i, token in enumerate(eval_tokens):
        # Skip structural markers if present
        if token in ("context", "reply") and context and context.strip():
            continue
        ablated_prob = float(probs[i + 1, pred_idx])
        delta = base_prob - ablated_prob
        prev = word_best.get(token)
        if prev is None or delta > prev:
            word_best[token] = delta

    sorted_items = sorted(word_best.items(), key=lambda kv: kv[1], reverse=True)

    # Highlight up to top_k words whose removal decreased predicted probability (> 0).
    results: list[WordInfluence] = []
    highlighted = 0
    for word, delta in sorted_items:
        is_top = delta > 0.005 and highlighted < top_k
        if is_top:
            highlighted += 1
        direction = _direction_for_label(pred_label, delta) if is_top else "neutral"
        results.append(
            WordInfluence(
                word=word,
                influence=float(delta),
                direction=direction,
                is_top=is_top,
            )
        )

    return results
