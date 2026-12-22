"""Train Bidirectional LSTM (BiLSTM) deep-learning models for both tasks.

Follows Section 7.2 (Option B — CPU-only hardware, no GPU/CUDA available):
- Architecture:
    Embedding(vocab=20,000, dim=128, mask_zero=True)
    -> Bidirectional(LSTM(128))
    -> Dropout(0.4)
    -> Dense(num_classes, activation="softmax")
- Max sequence length: 60 tokens
- Batch size: 64
- Optimizer: Adam
- Balanced class weights computed strictly from the training split
- Early stopping on validation Macro F1 (restores best-epoch weights)
- Random seed: 42
- Saves:
    * ``models/sentiment_bilstm.keras`` + ``models/sentiment_bilstm_tokenizer.json``
    * ``models/emotion_bilstm.keras`` + ``models/emotion_bilstm_tokenizer.json``
- Logs validation history to ``results/deep_experiment_log.json``.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

# Reduce TensorFlow informational logging noise.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

from src.preprocessing import PREPROCESSING_VERSION

RANDOM_SEED: int = 42
VOCAB_SIZE: int = 20000
EMBED_DIM: int = 128
LSTM_UNITS: int = 128
DROPOUT_RATE: float = 0.4
MAX_SEQ_LEN: int = 60
BATCH_SIZE: int = 64
MAX_EPOCHS: int = 10
PATIENCE: int = 3
LEARNING_RATE: float = 1e-3

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"


def _set_seeds(seed: int = RANDOM_SEED) -> None:
    """Fix Python, NumPy, and TensorFlow RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


def _fit_tokenizer(texts: list[str], vocab_size: int = VOCAB_SIZE) -> dict[str, int]:
    """Fit a simple deterministic word->index mapping strictly on training texts.

    Reserves index ``0`` for padding (``<PAD>``) and index ``1`` for unknown words
    (``<OOV>``).
    """
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(text.split())

    word_index: dict[str, int] = {"<PAD>": 0, "<OOV>": 1}
    # Deterministic tie-break by word alphabetically.
    sorted_words = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    for word, _count in sorted_words[: vocab_size - 2]:
        word_index[word] = len(word_index)
    return word_index


def encode_texts(
    texts: list[str],
    word_index: dict[str, int],
    max_len: int = MAX_SEQ_LEN,
) -> np.ndarray:
    """Convert cleaned texts into right-padded integer sequences."""
    oov_idx = word_index.get("<OOV>", 1)
    seqs = np.zeros((len(texts), max_len), dtype=np.int32)
    for i, text in enumerate(texts):
        tokens = str(text).split()[:max_len]
        for j, tok in enumerate(tokens):
            seqs[i, j] = word_index.get(tok, oov_idx)
    return seqs


class MacroF1EarlyStopping(keras.callbacks.Callback):
    """Evaluate validation Macro F1 each epoch and restore best weights."""

    def __init__(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
        patience: int = PATIENCE,
    ) -> None:
        super().__init__()
        self.X_val = X_val
        self.y_val = y_val
        self.patience = patience
        self.best_f1: float = -1.0
        self.best_acc: float = 0.0
        self.best_epoch: int = 0
        self.best_weights: list[np.ndarray] | None = None
        self.wait: int = 0
        self.history_records: list[dict[str, Any]] = []

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        probs = self.model.predict(self.X_val, batch_size=256, verbose=0)
        preds = np.argmax(probs, axis=1)
        val_f1 = float(f1_score(self.y_val, preds, average="macro"))
        val_acc = float(accuracy_score(self.y_val, preds))
        train_loss = float((logs or {}).get("loss", 0.0))
        train_acc = float((logs or {}).get("accuracy", 0.0))

        self.history_records.append({
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "train_accuracy": round(train_acc, 4),
            "val_macro_f1": round(val_f1, 4),
            "val_accuracy": round(val_acc, 4),
        })
        print(
            f"  Epoch {epoch + 1:2d}/{MAX_EPOCHS} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
            f"val_macro_f1={val_f1:.4f} | val_acc={val_acc:.4f}"
        )

        if val_f1 > self.best_f1:
            self.best_f1 = val_f1
            self.best_acc = val_acc
            self.best_epoch = epoch + 1
            self.best_weights = self.model.get_weights()
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                print(
                    f"  Early stopping triggered at epoch {epoch + 1} "
                    f"(best epoch {self.best_epoch}, val_macro_f1={self.best_f1:.4f})."
                )
                self.model.stop_training = True

    def on_train_end(self, logs: dict[str, Any] | None = None) -> None:
        if self.best_weights is not None:
            self.model.set_weights(self.best_weights)


def _build_bilstm(vocab_size: int, num_classes: int) -> keras.Model:
    """Build the specified BiLSTM architecture."""
    model = keras.Sequential([
        layers.Input(shape=(MAX_SEQ_LEN,), dtype="int32"),
        layers.Embedding(input_dim=vocab_size, output_dim=EMBED_DIM, mask_zero=True),
        layers.Bidirectional(layers.LSTM(LSTM_UNITS)),
        layers.Dropout(DROPOUT_RATE),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _train_task(task_name: str) -> dict[str, Any]:
    """Train and save the BiLSTM model and tokenizer for one task."""
    train_path = PROCESSED_DIR / f"{task_name}_train.csv"
    val_path = PROCESSED_DIR / f"{task_name}_val.csv"
    for p in (train_path, val_path):
        if not p.exists():
            print(
                f"ERROR: Missing split file: {p}. Run `python -m training.prepare_data` first.",
                file=sys.stderr,
            )
            sys.exit(1)

    _set_seeds(RANDOM_SEED)
    t0 = time.perf_counter()

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    classes = sorted(train_df["label"].astype(str).unique().tolist())
    label_to_id = {lbl: idx for idx, lbl in enumerate(classes)}

    X_train_text = train_df["clean_text"].fillna("").astype(str).tolist()
    y_train = np.array([label_to_id[str(lbl)] for lbl in train_df["label"]], dtype=np.int32)
    X_val_text = val_df["clean_text"].fillna("").astype(str).tolist()
    y_val = np.array([label_to_id[str(lbl)] for lbl in val_df["label"]], dtype=np.int32)

    print(f"\n=== BiLSTM TRAINING: {task_name.upper()} ===")
    print(f"Train size: {len(X_train_text):,} | Val size: {len(X_val_text):,}")
    print(f"Classes ({len(classes)}): {classes}")
    print(f"Train label distribution: {train_df['label'].value_counts().sort_index().to_dict()}")

    # Fit tokenizer strictly on training data.
    word_index = _fit_tokenizer(X_train_text, vocab_size=VOCAB_SIZE)
    actual_vocab_size = len(word_index)
    X_train = encode_texts(X_train_text, word_index, max_len=MAX_SEQ_LEN)
    X_val = encode_texts(X_val_text, word_index, max_len=MAX_SEQ_LEN)

    # Balanced class weights from training labels only.
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(classes)),
        y=y_train,
    )
    class_weight_dict = {int(i): float(w) for i, w in enumerate(weights)}

    model = _build_bilstm(vocab_size=actual_vocab_size, num_classes=len(classes))
    early_stop = MacroF1EarlyStopping(X_val=X_val, y_val=y_val, patience=PATIENCE)

    model.fit(
        X_train,
        y_train,
        batch_size=BATCH_SIZE,
        epochs=MAX_EPOCHS,
        class_weight=class_weight_dict,
        callbacks=[early_stop],
        verbose=0,
    )

    model_path = MODELS_DIR / f"{task_name}_bilstm.keras"
    tokenizer_path = MODELS_DIR / f"{task_name}_bilstm_tokenizer.json"

    model.save(model_path)
    with tokenizer_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "word_index": word_index,
                "max_len": MAX_SEQ_LEN,
                "vocab_size": actual_vocab_size,
                "classes": classes,
                "preprocessing_version": PREPROCESSING_VERSION,
            },
            f,
            ensure_ascii=False,
        )

    elapsed = time.perf_counter() - t0
    print(
        f"--> BEST [{task_name}] BiLSTM: epoch={early_stop.best_epoch}, "
        f"val_macro_f1={early_stop.best_f1:.4f}, val_acc={early_stop.best_acc:.4f} | "
        f"Saved to {model_path} & {tokenizer_path} | Time: {elapsed:.1f}s"
    )
    return {
        "task": task_name,
        "model_name": "bilstm",
        "architecture": (
            f"Embedding({actual_vocab_size}, {EMBED_DIM}) -> "
            f"Bidirectional(LSTM({LSTM_UNITS})) -> Dropout({DROPOUT_RATE}) -> "
            f"Dense({len(classes)}, softmax)"
        ),
        "artifact_path": str(model_path.relative_to(ROOT_DIR)),
        "tokenizer_path": str(tokenizer_path.relative_to(ROOT_DIR)),
        "preprocessing_version": PREPROCESSING_VERSION,
        "hardware": "CPU (Intel 12-core, no NVIDIA GPU)",
        "train_size": len(X_train_text),
        "val_size": len(X_val_text),
        "classes": classes,
        "max_seq_len": MAX_SEQ_LEN,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "best_epoch": early_stop.best_epoch,
        "val_macro_f1": round(early_stop.best_f1, 6),
        "val_accuracy": round(early_stop.best_acc, 6),
        "training_time_seconds": round(elapsed, 2),
        "history": early_stop.history_records,
    }


def main() -> None:
    """Train BiLSTM models for both sentiment and emotion tasks."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"TensorFlow version: {tf.__version__} | Devices: {[d.name for d in tf.config.list_physical_devices()]}")
    sentiment_res = _train_task("sentiment")
    emotion_res = _train_task("emotion")

    log_path = RESULTS_DIR / "deep_experiment_log.json"
    with log_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "random_seed": RANDOM_SEED,
                "model_family": "bilstm",
                "choice_reason": (
                    "Option B (BiLSTM) selected per Section 7.2 because the local "
                    "machine is CPU-only (no NVIDIA GPU / CUDA available)."
                ),
                "preprocessing_version": PREPROCESSING_VERSION,
                "sentiment": sentiment_res,
                "emotion": emotion_res,
            },
            f,
            indent=2,
        )
    print(f"\nSaved deep experiment log to {log_path}")


if __name__ == "__main__":
    main()
