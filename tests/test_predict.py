"""Unit tests for prediction and explainability modules."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.explain import important_words
from src.predict import load_models, predict_emotion, predict_sentiment

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
SENTIMENT_CLASSES = {"positive", "negative", "neutral"}
EMOTION_CLASSES = {"joy", "anger", "sadness", "fear", "disgust", "surprise", "none"}


def _require_models() -> None:
    bundle = load_models()
    if not bundle.all_ready:
        pytest.skip(
            f"Trained model artifacts missing in {MODELS_DIR}. "
            "Run training scripts before running model prediction tests."
        )


def test_predict_sentiment_contract() -> None:
    _require_models()
    pred = predict_sentiment("yeh drama boht acha hai, acting zabardast thi")
    assert pred.label in SENTIMENT_CLASSES
    assert 0.0 <= pred.confidence <= 1.0
    assert abs(sum(pred.probabilities.values()) - 1.0) < 1e-3
    assert set(pred.probabilities.keys()) == SENTIMENT_CLASSES


def test_predict_emotion_contract() -> None:
    _require_models()
    pred = predict_emotion("service bilkul bakwas thi, paisay zaya ho gaye")
    assert pred.label in EMOTION_CLASSES
    assert 0.0 <= pred.confidence <= 1.0
    assert abs(sum(pred.probabilities.values()) - 1.0) < 1e-3
    assert set(pred.probabilities.keys()) == EMOTION_CLASSES


def test_predict_with_context_does_not_crash() -> None:
    _require_models()
    sent = predict_sentiment(
        "wah bohat acha!",
        context="bijli phir chali gayi, teesri dafa hai aaj",
    )
    emo = predict_emotion(
        "wah bohat acha!",
        context="bijli phir chali gayi, teesri dafa hai aaj",
    )
    assert sent.label in SENTIMENT_CLASSES
    assert emo.label in EMOTION_CLASSES


def test_predict_very_long_input_does_not_crash() -> None:
    _require_models()
    long_text = ("boht acha drama hai magar thora slow hai ") * 130  # > 5,000 chars
    assert len(long_text) >= 5000
    sent = predict_sentiment(long_text)
    emo = predict_emotion(long_text)
    assert sent.label in SENTIMENT_CLASSES
    assert emo.label in EMOTION_CLASSES
    assert 0.0 <= sent.confidence <= 1.0
    assert 0.0 <= emo.confidence <= 1.0


def test_important_words_explainability() -> None:
    _require_models()
    words = important_words("yeh drama boht acha hai, acting zabardast thi", task="sentiment")
    assert len(words) > 0
    assert sum(1 for w in words if w.is_top) <= 5
    for w in words:
        assert w.direction in ("positive", "negative", "neutral")
        assert isinstance(w.influence, float)


def test_preprocess_steps_trace() -> None:
    from src.preprocessing import preprocess_steps

    steps = preprocess_steps("Bht achaaaa nhi tha 😡 https://example.com")
    assert len(steps) == 6
    final_out = steps[-1]["output"]
    assert "bohat" in final_out.split()
    assert "nahi" in final_out.split()
    assert "emoji_angry" in final_out.split()
    assert "https" not in final_out


def test_compare_all_models_and_api_endpoints() -> None:
    _require_models()
    from app import create_app

    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    r_cmp = client.post("/api/compare", json={"text": "yeh drama boht acha hai"})
    assert r_cmp.status_code == 200
    data = r_cmp.get_json()
    assert data is not None
    assert len(data["sentiment"]) >= 2
    assert len(data["emotion"]) >= 2
    assert any(m["is_live"] for m in data["sentiment"])

    r_tr = client.post("/api/trace", json={"text": "bht achaa!!"})
    assert r_tr.status_code == 200
    assert len((r_tr.get_json() or {})["steps"]) == 6

    assert client.get("/results/model_benchmark.png").status_code == 200
    assert client.get("/results/calibration_curve.png").status_code == 200
