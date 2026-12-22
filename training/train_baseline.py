"""Train and tune TF-IDF + Logistic Regression baseline models.

Follows Section 7.1 and Section 6 strictly:
- Features: TF-IDF word n-grams (1-2) + character n-grams (3-5, sublinear TF)
  combined via ``FeatureUnion``.
- Classifier: ``LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)``.
- Tuning strictly on validation Macro F1 (test split is NEVER touched here):
    * ``C`` in {0.5, 1, 4, 10}
    * ``max_features`` in {20000, 50000} (split proportionally between word and char)
    * word stopword ablation: without vs with ``ROMAN_URDU_STOPWORDS`` (negation never included)
- Saves one sklearn ``Pipeline`` per task to:
    * ``models/sentiment_baseline.joblib``
    * ``models/emotion_baseline.joblib``
- Logs every validation experiment to ``results/baseline_experiment_log.json``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from src.normalization_map import ROMAN_URDU_STOPWORDS
from src.preprocessing import PREPROCESSING_VERSION

RANDOM_SEED: int = 42
ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

C_GRID = [0.5, 1.0, 4.0, 10.0]
MAX_FEATURES_GRID = [20000, 50000]
STOPWORDS_GRID = [False, True]


def _build_features(max_features: int, use_stopwords: bool) -> FeatureUnion:
    """Create combined word (1-2) + char_wb (3-5) sublinear TF-IDF extractor."""
    # Split budget: 40% word n-grams, 60% char n-grams (helps Roman Urdu spelling variants)
    word_max = int(max_features * 0.4)
    char_max = max_features - word_max
    stop_words = sorted(ROMAN_URDU_STOPWORDS) if use_stopwords else None

    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=word_max,
        min_df=2,
        strip_accents=None,
        token_pattern=r"(?u)\b\w+\b|[!?]",
        stop_words=stop_words,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        max_features=char_max,
        min_df=3,
    )
    return FeatureUnion([
        ("word_tfidf", word_vec),
        ("char_tfidf", char_vec),
    ])


def _train_task(task_name: str) -> dict[str, Any]:
    """Tune and save the best baseline pipeline for a single task."""
    train_path = PROCESSED_DIR / f"{task_name}_train.csv"
    val_path = PROCESSED_DIR / f"{task_name}_val.csv"
    for p in (train_path, val_path):
        if not p.exists():
            print(
                f"ERROR: Missing split file: {p}. Run `python -m training.prepare_data` first.",
                file=sys.stderr,
            )
            sys.exit(1)

    t0 = time.perf_counter()
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    X_train = train_df["clean_text"].fillna("").astype(str).tolist()
    y_train = train_df["label"].astype(str).tolist()
    X_val = val_df["clean_text"].fillna("").astype(str).tolist()
    y_val = val_df["label"].astype(str).tolist()

    print(f"\n=== BASELINE TRAINING: {task_name.upper()} ===")
    print(f"Train size: {len(X_train):,} | Val size: {len(X_val):,}")
    print(f"Train label distribution: {train_df['label'].value_counts().sort_index().to_dict()}")

    experiments: list[dict[str, Any]] = []
    best_score = -1.0
    best_params: dict[str, Any] = {}
    best_pipeline: Pipeline | None = None

    for max_features in MAX_FEATURES_GRID:
        for use_stopwords in STOPWORDS_GRID:
            features = _build_features(max_features=max_features, use_stopwords=use_stopwords)
            X_tr_vec = features.fit_transform(X_train)
            X_va_vec = features.transform(X_val)

            for c_val in C_GRID:
                clf = LogisticRegression(
                    C=c_val,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_SEED,
                )
                clf.fit(X_tr_vec, y_train)
                preds = clf.predict(X_va_vec)
                val_f1 = float(f1_score(y_val, preds, average="macro"))
                val_acc = float(accuracy_score(y_val, preds))

                record = {
                    "max_features": max_features,
                    "use_stopwords": use_stopwords,
                    "C": c_val,
                    "val_macro_f1": round(val_f1, 6),
                    "val_accuracy": round(val_acc, 6),
                }
                experiments.append(record)
                print(
                    f"  max_feat={max_features:5d} | stop={str(use_stopwords):5s} | "
                    f"C={c_val:4.1f} -> val_macro_f1={val_f1:.4f}, val_acc={val_acc:.4f}"
                )

                if val_f1 > best_score:
                    best_score = val_f1
                    best_params = record
                    best_pipeline = Pipeline([
                        ("features", features),
                        ("clf", clf),
                    ])

    assert best_pipeline is not None
    artifact_path = MODELS_DIR / f"{task_name}_baseline.joblib"
    joblib.dump(best_pipeline, artifact_path, compress=3)
    elapsed = time.perf_counter() - t0

    print(
        f"--> BEST [{task_name}]: {best_params} | "
        f"Saved to {artifact_path} | Time: {elapsed:.1f}s"
    )
    return {
        "task": task_name,
        "model_name": "tfidf_logreg",
        "artifact_path": str(artifact_path.relative_to(ROOT_DIR)),
        "preprocessing_version": PREPROCESSING_VERSION,
        "train_size": len(X_train),
        "val_size": len(X_val),
        "best_params": best_params,
        "val_macro_f1": round(float(best_params["val_macro_f1"]), 6),
        "val_accuracy": round(float(best_params["val_accuracy"]), 6),
        "training_time_seconds": round(elapsed, 2),
        "classes": list(best_pipeline.classes_),
        "experiments": experiments,
    }


def main() -> None:
    """Train baseline models for both sentiment and emotion tasks."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    sentiment_res = _train_task("sentiment")
    emotion_res = _train_task("emotion")

    log_path = RESULTS_DIR / "baseline_experiment_log.json"
    with log_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "random_seed": RANDOM_SEED,
                "preprocessing_version": PREPROCESSING_VERSION,
                "sentiment": sentiment_res,
                "emotion": emotion_res,
            },
            f,
            indent=2,
        )
    print(f"\nSaved baseline experiment log to {log_path}")


if __name__ == "__main__":
    main()
