"""Audit prepared datasets and write results/dataset_audit.json.

Prints and records real counts per dataset: raw rows, rows after dedup/cleaning,
duplicates removed, label distribution, average text length (words), and
stratified split sizes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from src.preprocessing import PREPROCESSING_VERSION

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"
PREP_STATS_PATH = RESULTS_DIR / "prep_stats.json"
AUDIT_OUTPUT_PATH = RESULTS_DIR / "dataset_audit.json"


def _audit_task(task_name: str, source_info: dict[str, Any], prep_stats: dict[str, Any]) -> dict[str, Any]:
    """Compute exact audit statistics from saved processed split files."""
    split_frames: dict[str, pd.DataFrame] = {}
    for split in ("train", "val", "test"):
        path = PROCESSED_DIR / f"{task_name}_{split}.csv"
        if not path.exists():
            print(f"ERROR: Missing split file: {path}. Run `python -m training.prepare_data` first.", file=sys.stderr)
            sys.exit(1)
        split_frames[split] = pd.read_csv(path)

    full = pd.concat(split_frames.values(), ignore_index=True)
    word_counts_raw = full["text"].fillna("").astype(str).str.split().str.len()
    word_counts_clean = full["clean_text"].fillna("").astype(str).str.split().str.len()

    # Check zero train/val/test clean_text overlap (leakage sanity check).
    train_texts = set(split_frames["train"]["clean_text"].astype(str))
    val_texts = set(split_frames["val"]["clean_text"].astype(str))
    test_texts = set(split_frames["test"]["clean_text"].astype(str))
    overlap = {
        "train_val": int(len(train_texts & val_texts)),
        "train_test": int(len(train_texts & test_texts)),
        "val_test": int(len(val_texts & test_texts)),
    }

    label_dist = {
        str(k): int(v)
        for k, v in full["label"].value_counts().sort_index().items()
    }
    split_label_dist = {
        split: {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()}
        for split, df in split_frames.items()
    }

    return {
        "task": task_name,
        **source_info,
        "preprocessing_version": PREPROCESSING_VERSION,
        "raw_rows": int(prep_stats["raw_rows"]),
        "raw_label_distribution": prep_stats["raw_label_distribution"],
        "rows_after_dedup_and_cleaning": int(len(full)),
        "empty_raw_removed": int(prep_stats["empty_raw_removed"]),
        "short_or_empty_after_cleaning_removed": int(prep_stats["short_or_empty_after_cleaning_removed"]),
        "conflicting_raw_duplicates_removed": int(prep_stats["conflicting_raw_duplicates_removed"]),
        "same_label_raw_duplicates_removed": int(prep_stats["same_label_raw_duplicates_removed"]),
        "conflicting_cleaned_duplicates_removed": int(prep_stats["conflicting_cleaned_duplicates_removed"]),
        "same_label_cleaned_duplicates_removed": int(prep_stats["same_label_cleaned_duplicates_removed"]),
        "duplicates_removed": int(prep_stats["total_duplicates_removed"]),
        "label_distribution": label_dist,
        "split_sizes": {split: int(len(df)) for split, df in split_frames.items()},
        "split_label_distribution": split_label_dist,
        "avg_word_count_raw": round(float(word_counts_raw.mean()), 2),
        "avg_word_count_cleaned": round(float(word_counts_clean.mean()), 2),
        "median_word_count_cleaned": round(float(word_counts_clean.median()), 2),
        "split_text_overlap_check": overlap,
    }


def main() -> None:
    """Generate and print dataset audit summary."""
    if not PREP_STATS_PATH.exists():
        print(
            f"ERROR: Missing {PREP_STATS_PATH}. Run `python -m training.prepare_data` first.",
            file=sys.stderr,
        )
        sys.exit(1)

    with PREP_STATS_PATH.open("r", encoding="utf-8") as f:
        prep = json.load(f)

    sentiment_audit = _audit_task(
        "sentiment",
        source_info={
            "source_name": "pak_roman_urdu_sentiment (UCI 458 + RUSAD UCI 854)",
            "source_url": "https://huggingface.co/datasets/junaid008/pak_roman_urdu_sentiment",
            "license": "CC BY 4.0",
            "notes": "source_dataset and source_row dropped before splitting to prevent leakage.",
        },
        prep_stats=prep["sentiment"],
    )
    emotion_audit = _audit_task(
        "emotion",
        source_info={
            "source_name": "RUEmoCorp (gold annotated RUEmoCorpus.csv)",
            "source_url": "https://huggingface.co/datasets/Khubaib01/RUEmoCorp",
            "license": "CC BY 4.0 (README also shows Apache 2.0 badge)",
            "notes": "Columns 'message' -> 'text', labels 'happy' -> 'joy' and 'sad' -> 'sadness'.",
        },
        prep_stats=prep["emotion"],
    )

    audit = {
        "random_seed": 42,
        "preprocessing_version": PREPROCESSING_VERSION,
        "sentiment": sentiment_audit,
        "emotion": emotion_audit,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with AUDIT_OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("=== DATASET AUDIT SUMMARY ===")
    for name in ("sentiment", "emotion"):
        a = audit[name]
        print(f"\n[{name.upper()}] {a['source_name']}")
        print(f"  Raw rows:              {a['raw_rows']:,}")
        print(f"  Duplicates removed:    {a['duplicates_removed']:,} "
              f"(raw conflict={a['conflicting_raw_duplicates_removed']}, "
              f"raw exact={a['same_label_raw_duplicates_removed']}, "
              f"clean conflict={a['conflicting_cleaned_duplicates_removed']}, "
              f"clean exact={a['same_label_cleaned_duplicates_removed']})")
        print(f"  Short/empty removed:   {a['short_or_empty_after_cleaning_removed']:,} (raw empty={a['empty_raw_removed']})")
        print(f"  Clean rows kept:       {a['rows_after_dedup_and_cleaning']:,}")
        print(f"  Label distribution:    {a['label_distribution']}")
        print(f"  Avg words (raw/clean): {a['avg_word_count_raw']} / {a['avg_word_count_cleaned']}")
        print(f"  Split sizes:           train={a['split_sizes']['train']:,}, "
              f"val={a['split_sizes']['val']:,}, test={a['split_sizes']['test']:,}")
        print(f"  Overlap check:         {a['split_text_overlap_check']}")
    print(f"\nSaved audit JSON to {AUDIT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
