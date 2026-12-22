"""Integration tests for bulk CSV prediction and Flask bulk upload validation."""

from __future__ import annotations

import io
from pathlib import Path

import pytest

from src.predict import load_models, predict_bulk

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _require_models() -> None:
    bundle = load_models()
    if not bundle.all_ready:
        pytest.skip(
            f"Trained model artifacts missing in {MODELS_DIR}. "
            "Run training scripts before running bulk prediction tests."
        )


def test_predict_bulk_end_to_end_and_empty_rows() -> None:
    _require_models()
    texts = [
        "yeh drama boht acha hai",
        "",
        "   ",
        "bilkul bakwas service thi paisay zaya",
    ]
    out = predict_bulk(texts)
    assert len(out) == 4
    assert list(out.columns) == [
        "predicted_sentiment",
        "sentiment_confidence",
        "predicted_emotion",
        "emotion_confidence",
    ]
    assert out.loc[0, "predicted_sentiment"] in {"positive", "negative", "neutral"}
    assert out.loc[1, "predicted_sentiment"] == "skipped_empty"
    assert out.loc[1, "predicted_emotion"] == "skipped_empty"
    assert out.loc[2, "predicted_sentiment"] == "skipped_empty"
    assert out.loc[3, "predicted_sentiment"] in {"positive", "negative", "neutral"}


def test_bulk_api_missing_text_column_error() -> None:
    from app import create_app

    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    csv_bytes = b"id,rating\n1,5\n2,1\n"
    resp = client.post(
        "/api/bulk",
        data={
            "file": (io.BytesIO(csv_bytes), "test.csv"),
            "text_column": "comment",
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    data = resp.get_json()
    assert data is not None
    assert "error" in data
    assert "comment" in data["error"].lower()


def test_bulk_api_empty_file_error() -> None:
    from app import create_app

    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    resp = client.post(
        "/api/bulk",
        data={"file": (io.BytesIO(b""), "empty.csv")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert "error" in (resp.get_json() or {})


def test_bulk_api_wrong_file_type_error() -> None:
    from app import create_app

    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    resp = client.post(
        "/api/bulk",
        data={"file": (io.BytesIO(b"hello world"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert "csv" in ((resp.get_json() or {}).get("error", "")).lower()


def test_bulk_api_valid_csv_roundtrip() -> None:
    _require_models()
    from app import create_app

    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    csv_content = "id,comment\n1,boht acha product hai\n2,\n3,service bilkul kharab thi\n"
    resp = client.post(
        "/api/bulk",
        data={
            "file": (io.BytesIO(csv_content.encode("utf-8-sig")), "reviews.csv"),
            "text_column": "comment",
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data is not None
    assert data["total_rows"] == 3
    assert data["skipped_empty_rows"] == 1
    assert "predicted_sentiment" in data["csv_content"]
    assert "skipped_empty" in data["csv_content"]
