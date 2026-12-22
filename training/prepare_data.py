"""Prepare, clean, deduplicate, and split the Roman Urdu datasets.

Reads raw CSVs from ``data/raw/``, applies explicit column/label mappings
(dropping leakage columns such as ``source_dataset``), removes conflicting and
exact duplicates before splitting, filters short/empty cleaned texts, and writes
stratified 70/15/15 splits (seed 42) to ``data/processed/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import PREPROCESSING_VERSION, clean_text

RANDOM_SEED: int = 42
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"

SENTIMENT_RAW_PATH = RAW_DIR / "pak_roman_urdu_sentiment.csv"
EMOTION_RAW_PATH = RAW_DIR / "RUEmoCorpus.csv"

SENTIMENT_LABELS = ["negative", "neutral", "positive"]
EMOTION_LABEL_MAP = {
    "happy": "joy",
    "joy": "joy",
    "anger": "anger",
    "sad": "sadness",
    "sadness": "sadness",
    "fear": "fear",
    "disgust": "disgust",
    "surprise": "surprise",
    "none": "none",
}
EMOTION_LABELS = ["anger", "disgust", "fear", "joy", "none", "sadness", "surprise"]


def _prepare_single_dataset(
    df_raw: pd.DataFrame,
    text_col: str,
    label_col: str,
    dataset_name: str,
    label_map: dict[str, str] | None = None,
    allowed_labels: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Clean, deduplicate, and stratify-split a single labelled dataset."""
    if text_col not in df_raw.columns or label_col not in df_raw.columns:
        raise ValueError(
            f"[{dataset_name}] Expected columns ({text_col!r}, {label_col!r}), "
            f"found {list(df_raw.columns)}"
        )

    raw_rows = int(len(df_raw))
    raw_label_dist = (
        df_raw[label_col].astype(str).str.strip().str.lower().value_counts().to_dict()
    )

    # Select ONLY text and label (drops source_dataset / source_row leakage columns).
    df = df_raw[[text_col, label_col]].copy()
    df.columns = ["text", "label"]
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df["label"] = df["label"].fillna("").astype(str).str.strip().str.lower()

    if label_map is not None:
        unmapped = set(df["label"].unique()) - set(label_map.keys())
        if unmapped:
            raise ValueError(
                f"[{dataset_name}] Unexpected label values not in label_map: {unmapped}"
            )
        df["label"] = df["label"].map(label_map)

    if allowed_labels is not None:
        invalid = set(df["label"].unique()) - set(allowed_labels)
        if invalid:
            raise ValueError(
                f"[{dataset_name}] Unexpected labels after mapping: {invalid}"
            )

    # Step 1: Drop empty raw texts
    before_empty_raw = len(df)
    df = df[df["text"].str.len() > 0].copy()
    empty_raw_removed = int(before_empty_raw - len(df))

    # Step 2: Remove exact duplicate raw texts BEFORE splitting.
    # Conflicting-label duplicates -> remove ALL copies.
    # Same-label duplicates -> keep first copy.
    label_counts_raw = df.groupby("text")["label"].nunique()
    conflicting_raw_texts = set(label_counts_raw[label_counts_raw > 1].index)
    conflicting_raw_rows = int(df["text"].isin(conflicting_raw_texts).sum())
    df = df[~df["text"].isin(conflicting_raw_texts)].copy()

    before_dedup_raw = len(df)
    df = df.drop_duplicates(subset=["text"], keep="first").copy()
    same_label_raw_dupes_removed = int(before_dedup_raw - len(df))

    # Step 3: Clean text with shared preprocessing function
    df["clean_text"] = df["text"].apply(clean_text)

    # Step 4: Drop empty texts and texts with < 2 chars after cleaning
    before_short = len(df)
    df = df[df["clean_text"].str.len() >= 2].copy()
    short_or_empty_cleaned_removed = int(before_short - len(df))

    # Step 5: Check duplicates introduced by normalization/cleaning before splitting
    label_counts_clean = df.groupby("clean_text")["label"].nunique()
    conflicting_clean_texts = set(label_counts_clean[label_counts_clean > 1].index)
    conflicting_clean_rows = int(df["clean_text"].isin(conflicting_clean_texts).sum())
    df = df[~df["clean_text"].isin(conflicting_clean_texts)].copy()

    before_dedup_clean = len(df)
    df = df.drop_duplicates(subset=["clean_text"], keep="first").copy()
    same_label_clean_dupes_removed = int(before_dedup_clean - len(df))

    df = df.reset_index(drop=True)

    # Step 6: Stratified split — 70% train / 15% val / 15% test (seed 42)
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=df["label"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=temp_df["label"],
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    prep_stats: dict[str, Any] = {
        "dataset": dataset_name,
        "preprocessing_version": PREPROCESSING_VERSION,
        "random_seed": RANDOM_SEED,
        "raw_rows": raw_rows,
        "raw_label_distribution": {str(k): int(v) for k, v in raw_label_dist.items()},
        "empty_raw_removed": empty_raw_removed,
        "conflicting_raw_duplicates_removed": conflicting_raw_rows,
        "same_label_raw_duplicates_removed": same_label_raw_dupes_removed,
        "short_or_empty_after_cleaning_removed": short_or_empty_cleaned_removed,
        "conflicting_cleaned_duplicates_removed": conflicting_clean_rows,
        "same_label_cleaned_duplicates_removed": same_label_clean_dupes_removed,
        "total_duplicates_removed": (
            conflicting_raw_rows
            + same_label_raw_dupes_removed
            + conflicting_clean_rows
            + same_label_clean_dupes_removed
        ),
        "rows_after_dedup_and_cleaning": int(len(df)),
        "split_sizes": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
    }
    return train_df, val_df, test_df, prep_stats


def main() -> None:
    """Run dataset preparation for both Sentiment and Emotion tasks."""
    for required in (SENTIMENT_RAW_PATH, EMOTION_RAW_PATH):
        if not required.exists():
            print(
                f"ERROR: Missing raw dataset file: {required}\n"
                "Please download the raw datasets first (see data/README.md).",
                file=sys.stderr,
            )
            sys.exit(1)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Sentiment ---
    print("Loading sentiment dataset:", SENTIMENT_RAW_PATH)
    s_raw = pd.read_csv(SENTIMENT_RAW_PATH)
    print(f"  Raw shape: {s_raw.shape}, columns: {list(s_raw.columns)}")
    print("  Dropping leakage columns ('source_dataset', 'source_row') before splitting.")
    s_train, s_val, s_test, s_stats = _prepare_single_dataset(
        df_raw=s_raw,
        text_col="text",
        label_col="sentiment",
        dataset_name="sentiment",
        label_map=None,
        allowed_labels=SENTIMENT_LABELS,
    )
    s_train.to_csv(PROCESSED_DIR / "sentiment_train.csv", index=False)
    s_val.to_csv(PROCESSED_DIR / "sentiment_val.csv", index=False)
    s_test.to_csv(PROCESSED_DIR / "sentiment_test.csv", index=False)
    print(
        f"  Sentiment cleaned rows: {s_stats['rows_after_dedup_and_cleaning']} "
        f"(splits: {s_stats['split_sizes']})"
    )

    # --- Emotion ---
    print("\nLoading emotion dataset:", EMOTION_RAW_PATH)
    e_raw = pd.read_csv(EMOTION_RAW_PATH)
    print(f"  Raw shape: {e_raw.shape}, columns: {list(e_raw.columns)}")
    print("  Explicit mapping: 'message' -> 'text', 'happy' -> 'joy', 'sad' -> 'sadness'.")
    e_train, e_val, e_test, e_stats = _prepare_single_dataset(
        df_raw=e_raw,
        text_col="message",
        label_col="emotion_label",
        dataset_name="emotion",
        label_map=EMOTION_LABEL_MAP,
        allowed_labels=EMOTION_LABELS,
    )
    e_train.to_csv(PROCESSED_DIR / "emotion_train.csv", index=False)
    e_val.to_csv(PROCESSED_DIR / "emotion_val.csv", index=False)
    e_test.to_csv(PROCESSED_DIR / "emotion_test.csv", index=False)
    print(
        f"  Emotion cleaned rows: {e_stats['rows_after_dedup_and_cleaning']} "
        f"(splits: {e_stats['split_sizes']})"
    )

    # Save intermediate prep stats so audit_datasets.py combines them accurately.
    prep_stats_path = RESULTS_DIR / "prep_stats.json"
    with prep_stats_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "sentiment": s_stats,
                "emotion": e_stats,
            },
            f,
            indent=2,
        )
    print(f"\nSaved preparation stats to {prep_stats_path}")
    print(f"Saved split CSVs to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
