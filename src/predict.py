"""Model loading and unified inference module for RomanUrduLens.

Supports all 5 benchmarked model families:
  - ``tfidf_logreg``         (sklearn Pipeline ``.joblib``)
  - ``calibrated_svc``       (Calibrated LinearSVC sklearn Pipeline ``.joblib``)
  - ``complement_nb``        (Complement Naive Bayes sklearn Pipeline ``.joblib``)
  - ``soft_voting_ensemble`` (weighted soft blend dict ``.joblib``)
  - ``bilstm``               (Keras ``.keras`` + ``_tokenizer.json``)

The active model per task is chosen from ``models/model_metadata.json`` (best
validation Macro F1, per Section 7.3). All prediction functions apply
``src.preprocessing.clean_text`` and ``src.preprocessing.format_context_input``
internally so training and inference preprocessing can never drift apart.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import clean_text, format_context_input

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

DEFAULT_SENTIMENT_CLASSES = ["negative", "neutral", "positive"]
DEFAULT_EMOTION_CLASSES = ["anger", "disgust", "fear", "joy", "none", "sadness", "surprise"]


class ModelNotTrainedError(RuntimeError):
    """Raised when a requested task's trained model artifact is missing."""


@dataclass(frozen=True)
class Prediction:
    """Structured prediction output for a single comment."""

    label: str
    confidence: float
    probabilities: dict[str, float]
    model_name: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize prediction to a JSON-friendly dictionary."""
        return {
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "probabilities": {k: round(float(v), 4) for k, v in self.probabilities.items()},
            "model_name": self.model_name,
        }


@dataclass
class TaskModel:
    """Loaded model wrapper for a single classification task."""

    task: str
    model_name: str
    model_type: str  # "baseline" | "ensemble" | "bilstm"
    display_name: str
    classes: list[str]
    estimator: Any
    word_index: dict[str, int] | None = None
    max_len: int = 60

    def predict_proba_cleaned(self, cleaned_texts: list[str]) -> np.ndarray:
        """Return class probability matrix ``(N, C)`` for cleaned strings."""
        if not cleaned_texts:
            return np.empty((0, len(self.classes)), dtype=np.float32)

        if self.model_type == "baseline":
            probs = self.estimator.predict_proba(cleaned_texts)
            return np.asarray(probs, dtype=np.float32)

        if self.model_type == "ensemble":
            vec = self.estimator["features"].transform(cleaned_texts)
            weights = self.estimator["weights"]
            ests = self.estimator["estimators"]
            blended = np.zeros((len(cleaned_texts), len(self.classes)), dtype=np.float32)
            for w, est in zip(weights, ests):
                if w > 0:
                    blended += float(w) * np.asarray(est.predict_proba(vec), dtype=np.float32)
            # Guard numerical renormalization
            row_sums = blended.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            return blended / row_sums

        if self.model_type == "bilstm":
            assert self.word_index is not None
            oov_idx = self.word_index.get("<OOV>", 1)
            seqs = np.zeros((len(cleaned_texts), self.max_len), dtype=np.int32)
            for i, text in enumerate(cleaned_texts):
                tokens = str(text).split()[: self.max_len]
                for j, tok in enumerate(tokens):
                    seqs[i, j] = self.word_index.get(tok, oov_idx)
            probs = self.estimator.predict(seqs, batch_size=256, verbose=0)
            return np.asarray(probs, dtype=np.float32)

        raise ValueError(f"Unsupported model_type: {self.model_type!r}")


@dataclass
class ModelBundle:
    """Container caching live models and optional arena models for both tasks."""

    sentiment: TaskModel | None = None
    emotion: TaskModel | None = None
    all_sentiment: dict[str, TaskModel] = field(default_factory=dict)
    all_emotion: dict[str, TaskModel] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def sentiment_ready(self) -> bool:
        return self.sentiment is not None

    @property
    def emotion_ready(self) -> bool:
        return self.emotion is not None

    @property
    def all_ready(self) -> bool:
        return self.sentiment_ready and self.emotion_ready


_BUNDLE_CACHE: ModelBundle | None = None


def _load_pipeline_task(task: str, model_name: str, display_name: str, artifact_path: Path) -> TaskModel:
    pipeline = joblib.load(artifact_path)
    classes = [str(c) for c in pipeline.classes_]
    return TaskModel(
        task=task,
        model_name=model_name,
        model_type="baseline",
        display_name=display_name,
        classes=classes,
        estimator=pipeline,
    )


def _load_ensemble_task(task: str, artifact_path: Path) -> TaskModel:
    data = joblib.load(artifact_path)
    weights = tuple(data["weights"])
    return TaskModel(
        task=task,
        model_name="soft_voting_ensemble",
        model_type="ensemble",
        display_name=f"Soft-Vote Ensemble (w={weights})",
        classes=[str(c) for c in data["classes"]],
        estimator=data,
    )


def _load_bilstm_task(task: str, model_path: Path, tokenizer_path: Path) -> TaskModel:
    from tensorflow import keras  # lazy import keeps startup fast when unused

    with tokenizer_path.open("r", encoding="utf-8") as f:
        tok_data = json.load(f)

    model = keras.models.load_model(model_path)
    return TaskModel(
        task=task,
        model_name="bilstm",
        model_type="bilstm",
        display_name="BiLSTM (Keras)",
        classes=[str(c) for c in tok_data["classes"]],
        estimator=model,
        word_index={str(k): int(v) for k, v in tok_data["word_index"].items()},
        max_len=int(tok_data.get("max_len", 60)),
    )


def _load_all_task_models(task: str, metadata: dict[str, Any]) -> tuple[TaskModel | None, dict[str, TaskModel], str | None]:
    """Load the live model and any additional trained arena models for ``task``."""
    task_meta = metadata.get("tasks", {}).get(task, {})
    preferred = task_meta.get("live_model_name")

    lr_path = MODELS_DIR / f"{task}_baseline.joblib"
    svc_path = MODELS_DIR / f"{task}_calibrated_svc.joblib"
    nb_path = MODELS_DIR / f"{task}_complement_nb.joblib"
    ens_path = MODELS_DIR / f"{task}_ensemble.joblib"
    bi_path = MODELS_DIR / f"{task}_bilstm.keras"
    bi_tok_path = MODELS_DIR / f"{task}_bilstm_tokenizer.json"

    loaded: dict[str, TaskModel] = {}

    def _try_load(key: str, fn) -> None:
        try:
            loaded[key] = fn()
        except Exception:
            pass

    if lr_path.exists():
        _try_load("tfidf_logreg", lambda: _load_pipeline_task(task, "tfidf_logreg", "TF-IDF + Logistic Regression", lr_path))
    if svc_path.exists():
        _try_load("calibrated_svc", lambda: _load_pipeline_task(task, "calibrated_svc", "Calibrated LinearSVC", svc_path))
    if nb_path.exists():
        _try_load("complement_nb", lambda: _load_pipeline_task(task, "complement_nb", "Complement Naive Bayes", nb_path))
    if ens_path.exists():
        _try_load("soft_voting_ensemble", lambda: _load_ensemble_task(task, ens_path))
    if bi_path.exists() and bi_tok_path.exists():
        _try_load("bilstm", lambda: _load_bilstm_task(task, bi_path, bi_tok_path))

    if not loaded:
        return (
            None,
            {},
            f"Model not trained yet for '{task}'. Run: "
            "python -m training.train_baseline && python -m training.train_deep && "
            "python -m training.evaluate",
        )

    if preferred and preferred in loaded:
        return loaded[preferred], loaded, None

    for fallback_key in ("soft_voting_ensemble", "tfidf_logreg", "calibrated_svc", "bilstm", "complement_nb"):
        if fallback_key in loaded:
            return loaded[fallback_key], loaded, None

    first = next(iter(loaded.values()))
    return first, loaded, None


def load_models(force_reload: bool = False) -> ModelBundle:
    """Load live + arena trained models once and cache them in memory."""
    global _BUNDLE_CACHE
    if _BUNDLE_CACHE is not None and not force_reload:
        return _BUNDLE_CACHE

    metadata: dict[str, Any] = {}
    if METADATA_PATH.exists():
        try:
            with METADATA_PATH.open("r", encoding="utf-8") as f:
                metadata = json.load(f)
        except Exception:
            metadata = {}

    errors: dict[str, str] = {}
    sent_live, sent_all, sent_err = _load_all_task_models("sentiment", metadata)
    if sent_err:
        errors["sentiment"] = sent_err

    emo_live, emo_all, emo_err = _load_all_task_models("emotion", metadata)
    if emo_err:
        errors["emotion"] = emo_err

    _BUNDLE_CACHE = ModelBundle(
        sentiment=sent_live,
        emotion=emo_live,
        all_sentiment=sent_all,
        all_emotion=emo_all,
        metadata=metadata,
        errors=errors,
    )
    return _BUNDLE_CACHE


def _predict_single(task_model: TaskModel, text: str, context: str | None = None) -> Prediction:
    raw_input = format_context_input(text, context)
    cleaned = clean_text(raw_input)
    probs = task_model.predict_proba_cleaned([cleaned])[0]
    best_idx = int(np.argmax(probs))
    prob_map = {cls: float(probs[i]) for i, cls in enumerate(task_model.classes)}
    prob_map = dict(sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True))
    return Prediction(
        label=task_model.classes[best_idx],
        confidence=float(probs[best_idx]),
        probabilities=prob_map,
        model_name=task_model.model_name,
    )


def predict_sentiment(text: str, context: str | None = None) -> Prediction:
    """Predict sentiment using the live model selected by validation Macro F1."""
    bundle = load_models()
    if bundle.sentiment is None:
        raise ModelNotTrainedError(bundle.errors.get("sentiment", "Sentiment model not trained yet."))
    return _predict_single(bundle.sentiment, text=text, context=context)


def predict_emotion(text: str, context: str | None = None) -> Prediction:
    """Predict emotion using the live model selected by validation Macro F1."""
    bundle = load_models()
    if bundle.emotion is None:
        raise ModelNotTrainedError(bundle.errors.get("emotion", "Emotion model not trained yet."))
    return _predict_single(bundle.emotion, text=text, context=context)


def compare_all_models(text: str, context: str | None = None) -> dict[str, Any]:
    """Run live side-by-side predictions across EVERY loaded model for both tasks."""
    bundle = load_models()
    if not bundle.all_ready:
        raise ModelNotTrainedError("Models not trained yet.")

    live_s = bundle.sentiment.model_name if bundle.sentiment else None
    live_e = bundle.emotion.model_name if bundle.emotion else None

    order = ["soft_voting_ensemble", "tfidf_logreg", "calibrated_svc", "complement_nb", "bilstm"]

    def _run_group(models_map: dict[str, TaskModel], live_key: str | None) -> list[dict[str, Any]]:
        rows = []
        keys = [k for k in order if k in models_map] + [k for k in models_map if k not in order]
        for k in keys:
            mdl = models_map[k]
            pred = _predict_single(mdl, text=text, context=context)
            d = pred.to_dict()
            d["display_name"] = mdl.display_name
            d["is_live"] = (k == live_key)
            rows.append(d)
        return rows

    return {
        "text": text,
        "context": context or None,
        "cleaned_text": clean_text(format_context_input(text, context)),
        "sentiment": _run_group(bundle.all_sentiment, live_s),
        "emotion": _run_group(bundle.all_emotion, live_e),
    }


def predict_bulk(texts: list[str]) -> pd.DataFrame:
    """Predict sentiment and emotion in batches for a list of comments."""
    bundle = load_models()
    if bundle.sentiment is None or bundle.emotion is None:
        missing = []
        if bundle.sentiment is None:
            missing.append("sentiment")
        if bundle.emotion is None:
            missing.append("emotion")
        raise ModelNotTrainedError(
            f"Model(s) not trained yet: {', '.join(missing)}. Run training scripts first."
        )

    n = len(texts)
    sent_labels = ["skipped_empty"] * n
    sent_confs: list[float | None] = [None] * n
    emo_labels = ["skipped_empty"] * n
    emo_confs: list[float | None] = [None] * n

    valid_indices: list[int] = []
    valid_cleaned: list[str] = []

    for idx, raw in enumerate(texts):
        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
            continue
        cleaned = clean_text(str(raw))
        if len(cleaned) == 0:
            continue
        valid_indices.append(idx)
        valid_cleaned.append(cleaned)

    if valid_cleaned:
        sent_probs = bundle.sentiment.predict_proba_cleaned(valid_cleaned)
        emo_probs = bundle.emotion.predict_proba_cleaned(valid_cleaned)

        sent_classes = bundle.sentiment.classes
        emo_classes = bundle.emotion.classes

        sent_arg = np.argmax(sent_probs, axis=1)
        emo_arg = np.argmax(emo_probs, axis=1)

        for row_pos, orig_idx in enumerate(valid_indices):
            s_i = int(sent_arg[row_pos])
            e_i = int(emo_arg[row_pos])
            sent_labels[orig_idx] = sent_classes[s_i]
            sent_confs[orig_idx] = round(float(sent_probs[row_pos, s_i]), 4)
            emo_labels[orig_idx] = emo_classes[e_i]
            emo_confs[orig_idx] = round(float(emo_probs[row_pos, e_i]), 4)

    return pd.DataFrame({
        "predicted_sentiment": sent_labels,
        "sentiment_confidence": sent_confs,
        "predicted_emotion": emo_labels,
        "emotion_confidence": emo_confs,
    })
