"""RomanUrduLens local Flask web application.

Runs strictly locally at http://127.0.0.1:5000 (no Streamlit, no database,
no external AI APIs). Uploaded CSV files are processed entirely in memory and
never written to disk.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pandas as pd
from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_from_directory,
)

from src.explain import important_words
from src.predict import (
    ModelNotTrainedError,
    compare_all_models,
    load_models,
    predict_bulk,
    predict_emotion,
    predict_sentiment,
)
from src.preprocessing import PREPROCESSING_VERSION, clean_text, preprocess_steps

ROOT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = ROOT_DIR / "results"
MODELS_DIR = ROOT_DIR / "models"
MAX_CSV_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_CSV_ROWS = 5000
ALLOWED_RESULT_IMAGES = frozenset({
    "confusion_matrix_sentiment.png",
    "confusion_matrix_emotion.png",
    "model_benchmark.png",
    "calibration_curve.png",
})

# One-click sample comments for Page 2 (Analyze Comment) — FR-10
ANALYZE_EXAMPLES: list[dict[str, str]] = [
    {
        "tag": "Positive",
        "text": "yeh drama boht acha hai, acting zabardast thi",
        "context": "",
    },
    {
        "tag": "Negative",
        "text": "service bilkul bakwas thi, paisay zaya ho gaye",
        "context": "",
    },
    {
        "tag": "Neutral",
        "text": "aaj class 10 baje hai",
        "context": "",
    },
    {
        "tag": "Angry",
        "text": "boht gussa aa raha hai, do ghante se wait kara rahe hain!",
        "context": "",
    },
    {
        "tag": "Sad",
        "text": "aaj mera result acha nahi aya, bohat dukh hua",
        "context": "",
    },
    {
        "tag": "Code-mixed",
        "text": "delivery fast thi but product quality bilkul worst hai",
        "context": "",
    },
    {
        "tag": "Sarcasm-style",
        "text": "wah bohat acha!",
        "context": "bijli phir chali gayi, teesri dafa hai aaj",
    },
]

# Six paired context-demo examples: same reply under two contrasting contexts (FR-04)
CONTEXT_DEMO_GROUPS: list[dict[str, Any]] = [
    {
        "id": 1,
        "reply": "wah bohat acha!",
        "is_sarcasm": True,
        "context_a": {
            "label": "Supportive context",
            "text": "tum ne meri bohat madad ki, shukriya",
            "note": "Sincere praise",
        },
        "context_b": {
            "label": "Frustrating context",
            "text": "bijli phir chali gayi, teesri dafa hai aaj",
            "note": "sarcasm-style example — the model may or may not catch this; see error analysis.",
        },
    },
    {
        "id": 2,
        "reply": "kya baat hai!",
        "is_sarcasm": True,
        "context_a": {
            "label": "Celebration context",
            "text": "mera exam clear ho gaya aur scholarship mil gayi",
            "note": "Genuine excitement",
        },
        "context_b": {
            "label": "Failure context",
            "text": "server phir down ho gaya demo ke darmiyan",
            "note": "sarcasm-style example — the model may or may not catch this; see error analysis.",
        },
    },
    {
        "id": 3,
        "reply": "kamaal kar diya",
        "is_sarcasm": True,
        "context_a": {
            "label": "Kindness context",
            "text": "dost ne mere liye surprise birthday party rakhi",
            "note": "Appreciation",
        },
        "context_b": {
            "label": "Complaint context",
            "text": "mechanic ne gari theek karne ke bajaye aur kharab kar di",
            "note": "sarcasm-style example — the model may or may not catch this; see error analysis.",
        },
    },
    {
        "id": 4,
        "reply": "bohat khoob",
        "is_sarcasm": True,
        "context_a": {
            "label": "Good service context",
            "text": "delivery waqt se pehle aa gayi aur saman sahi tha",
            "note": "Satisfied customer",
        },
        "context_b": {
            "label": "Bad service context",
            "text": "do ghante intezar ke baad waiter ghalat order le aaya",
            "note": "sarcasm-style example — the model may or may not catch this; see error analysis.",
        },
    },
    {
        "id": 5,
        "reply": "theek hai",
        "is_sarcasm": False,
        "context_a": {
            "label": "Reassuring context",
            "text": "doctor ne kaha report bilkul normal hai",
            "note": "Relief / positive news",
        },
        "context_b": {
            "label": "Annoying context",
            "text": "aaj traffic bilkul jam hai 2 ghante se phanse hue hain",
            "note": "Resigned frustration",
        },
    },
    {
        "id": 6,
        "reply": "yaqeen nahi aa raha",
        "is_sarcasm": False,
        "context_a": {
            "label": "Victory context",
            "text": "match ke aakhri ball par chakka maar kar jeet gaye",
            "note": "Joyful disbelief / surprise",
        },
        "context_b": {
            "label": "Loss context",
            "text": "mera phone chori ho gaya market mein",
            "note": "Shock / sadness",
        },
    },
]


def _load_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _read_csv_from_bytes(raw_bytes: bytes) -> pd.DataFrame:
    """Decode UTF-8 / UTF-8-BOM CSV bytes into a DataFrame strictly in memory."""
    text = raw_bytes.decode("utf-8-sig")
    return pd.read_csv(io.StringIO(text), keep_default_na=False)


def create_app() -> Flask:
    """Create and configure the local RomanUrduLens Flask application."""
    app = Flask(__name__)
    # Enforce hard upload size guard slightly above 5 MB so Flask rejects huge payloads early.
    app.config["MAX_CONTENT_LENGTH"] = MAX_CSV_BYTES + 256 * 1024

    # Preload models once into memory at startup (never crashes if missing).
    load_models()

    @app.errorhandler(413)
    def handle_file_too_large(_err: Any):
        return jsonify({"error": "File is too large. Maximum allowed CSV size is 5 MB."}), 413

    @app.errorhandler(500)
    def handle_internal_error(_err: Any):
        return jsonify({"error": "An unexpected internal error occurred. Please check your input and try again."}), 500

    # --- Shared template context ---
    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        bundle = load_models()
        return {
            "models_ready": bundle.all_ready,
            "sentiment_model_name": bundle.sentiment.model_name if bundle.sentiment else None,
            "emotion_model_name": bundle.emotion.model_name if bundle.emotion else None,
            "preprocessing_version": PREPROCESSING_VERSION,
        }

    # --- Page Routes ---
    @app.route("/")
    def home() -> str:
        audit = _load_json_safe(RESULTS_DIR / "dataset_audit.json")
        metrics = _load_json_safe(RESULTS_DIR / "evaluation_metrics.json")
        bundle = load_models()
        return render_template(
            "home.html",
            active_page="home",
            audit=audit,
            metrics=metrics,
            bundle=bundle,
        )

    @app.route("/analyze")
    def analyze() -> str:
        bundle = load_models()
        return render_template(
            "analyze.html",
            active_page="analyze",
            examples=ANALYZE_EXAMPLES,
            bundle=bundle,
        )

    @app.route("/context-demo")
    def context_demo() -> str:
        bundle = load_models()
        demo_results: list[dict[str, Any]] = []
        for group in CONTEXT_DEMO_GROUPS:
            entry: dict[str, Any] = dict(group)
            if bundle.all_ready:
                reply = group["reply"]
                r_only_s = predict_sentiment(reply).to_dict()
                r_only_e = predict_emotion(reply).to_dict()
                ca_s = predict_sentiment(reply, context=group["context_a"]["text"]).to_dict()
                ca_e = predict_emotion(reply, context=group["context_a"]["text"]).to_dict()
                cb_s = predict_sentiment(reply, context=group["context_b"]["text"]).to_dict()
                cb_e = predict_emotion(reply, context=group["context_b"]["text"]).to_dict()
                entry["predictions"] = {
                    "reply_only": {"sentiment": r_only_s, "emotion": r_only_e},
                    "context_a": {"sentiment": ca_s, "emotion": ca_e},
                    "context_b": {"sentiment": cb_s, "emotion": cb_e},
                }
            else:
                entry["predictions"] = None
            demo_results.append(entry)

        metrics = _load_json_safe(RESULTS_DIR / "evaluation_metrics.json")
        ctx_eval = metrics.get("context_pair_evaluation") if metrics else None
        return render_template(
            "context_demo.html",
            active_page="context_demo",
            demo_groups=demo_results,
            ctx_eval=ctx_eval,
            bundle=bundle,
        )

    @app.route("/bulk")
    def bulk() -> str:
        bundle = load_models()
        return render_template(
            "bulk.html",
            active_page="bulk",
            max_rows=MAX_CSV_ROWS,
            max_mb=5,
            bundle=bundle,
        )

    @app.route("/performance")
    def performance() -> str:
        audit = _load_json_safe(RESULTS_DIR / "dataset_audit.json")
        metrics = _load_json_safe(RESULTS_DIR / "evaluation_metrics.json")
        metadata = _load_json_safe(MODELS_DIR / "model_metadata.json")
        bundle = load_models()
        cm_sent_exists = (RESULTS_DIR / "confusion_matrix_sentiment.png").exists()
        cm_emo_exists = (RESULTS_DIR / "confusion_matrix_emotion.png").exists()
        bench_exists = (RESULTS_DIR / "model_benchmark.png").exists()
        cal_exists = (RESULTS_DIR / "calibration_curve.png").exists()
        return render_template(
            "performance.html",
            active_page="performance",
            audit=audit,
            metrics=metrics,
            metadata=metadata,
            bundle=bundle,
            cm_sent_exists=cm_sent_exists,
            cm_emo_exists=cm_emo_exists,
            bench_exists=bench_exists,
            cal_exists=cal_exists,
        )

    @app.route("/about")
    def about() -> str:
        audit = _load_json_safe(RESULTS_DIR / "dataset_audit.json")
        metrics = _load_json_safe(RESULTS_DIR / "evaluation_metrics.json")
        return render_template(
            "about.html",
            active_page="about",
            audit=audit,
            metrics=metrics,
        )

    # --- Static result image endpoint (safe allowlist only) ---
    @app.route("/results/<path:filename>")
    def serve_result_image(filename: str):
        if filename not in ALLOWED_RESULT_IMAGES:
            return jsonify({"error": "File not found."}), 404
        return send_from_directory(RESULTS_DIR, filename)

    # --- JSON API Routes ---
    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON body. Send {'text': '...'}."}), 400

        raw_text = payload.get("text")
        if raw_text is None or not isinstance(raw_text, str):
            return jsonify({"error": "Field 'text' is required and must be a string."}), 400

        text = raw_text.strip()
        if not text:
            return jsonify({"error": "Please enter a Roman Urdu comment to analyze."}), 400

        cleaned = clean_text(text)
        if not cleaned:
            return jsonify({
                "error": "No analyzable text remained after cleaning (input may contain only punctuation or links)."
            }), 400

        raw_context = payload.get("context")
        if raw_context is not None and not isinstance(raw_context, str):
            return jsonify({"error": "Optional field 'context' must be a string."}), 400
        context = raw_context.strip() if raw_context else ""

        bundle = load_models()
        if not bundle.all_ready:
            return jsonify({
                "error": (
                    "Model not trained yet. Run: "
                    "python -m training.train_baseline, "
                    "python -m training.train_deep, and "
                    "python -m training.evaluate"
                ),
                "models_ready": False,
            }), 503

        try:
            if context:
                sent_pred = predict_sentiment(text, context=context)
                emo_pred = predict_emotion(text, context=context)
                reply_only_sent = predict_sentiment(text, context=None)
                reply_only_emo = predict_emotion(text, context=None)
                words = important_words(text, task="sentiment", context=context)
                emo_words = important_words(text, task="emotion", context=context)
            else:
                sent_pred = predict_sentiment(text, context=None)
                emo_pred = predict_emotion(text, context=None)
                reply_only_sent = None
                reply_only_emo = None
                words = important_words(text, task="sentiment", context=None)
                emo_words = important_words(text, task="emotion", context=None)
        except ModelNotTrainedError as exc:
            return jsonify({"error": str(exc), "models_ready": False}), 503

        response: dict[str, Any] = {
            "text": text,
            "cleaned_text": cleaned,
            "context": context or None,
            "sentiment": sent_pred.to_dict(),
            "emotion": emo_pred.to_dict(),
            "important_words": [w.to_dict() for w in words],
            "important_words_emotion": [w.to_dict() for w in emo_words],
            "preprocessing_trace": preprocess_steps(text),
            "model": {
                "sentiment": sent_pred.model_name,
                "emotion": emo_pred.model_name,
            },
            "low_confidence_sentiment": sent_pred.confidence < 0.50,
            "low_confidence_emotion": emo_pred.confidence < 0.50,
        }
        if context and reply_only_sent is not None and reply_only_emo is not None:
            response["reply_only"] = {
                "sentiment": reply_only_sent.to_dict(),
                "emotion": reply_only_emo.to_dict(),
            }
            response["context_changed_sentiment"] = reply_only_sent.label != sent_pred.label
            response["context_changed_emotion"] = reply_only_emo.label != emo_pred.label

        return jsonify(response)

    @app.route("/api/compare", methods=["POST"])
    def api_compare():
        """Live 5-model Arena: compare every trained model side by side."""
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON body."}), 400
        raw_text = payload.get("text")
        if raw_text is None or not isinstance(raw_text, str) or not raw_text.strip():
            return jsonify({"error": "Please enter a Roman Urdu comment to compare models."}), 400
        raw_ctx = payload.get("context")
        context = raw_ctx.strip() if isinstance(raw_ctx, str) and raw_ctx.strip() else None
        try:
            return jsonify(compare_all_models(raw_text.strip(), context=context))
        except ModelNotTrainedError as exc:
            return jsonify({"error": str(exc)}), 503

    @app.route("/api/trace", methods=["POST"])
    def api_trace():
        """Return step-by-step preprocessing trace for any Roman Urdu comment."""
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            return jsonify({"error": "Send JSON body with string field 'text'."}), 400
        return jsonify({
            "text": payload["text"],
            "steps": preprocess_steps(payload["text"]),
            "preprocessing_version": PREPROCESSING_VERSION,
        })

    @app.route("/api/bulk", methods=["POST"])
    def api_bulk():
        if "file" not in request.files:
            return jsonify({"error": "No CSV file uploaded."}), 400

        file = request.files["file"]
        filename = (file.filename or "").strip()
        if not filename:
            return jsonify({"error": "Please select a CSV file to upload."}), 400

        if not filename.lower().endswith(".csv"):
            return jsonify({"error": "Invalid file type. Please upload a UTF-8 .csv file."}), 400

        raw_bytes = file.read()
        if not raw_bytes or len(raw_bytes.strip()) == 0:
            return jsonify({"error": "The uploaded CSV file is empty."}), 400

        if len(raw_bytes) > MAX_CSV_BYTES:
            return jsonify({"error": "File exceeds the 5 MB maximum size limit."}), 400

        try:
            df = _read_csv_from_bytes(raw_bytes)
        except UnicodeDecodeError:
            return jsonify({"error": "Unable to decode file as UTF-8. Please save the CSV as UTF-8 or UTF-8 with BOM."}), 400
        except Exception as exc:
            return jsonify({"error": f"Malformed CSV file: {exc}"}), 400

        if df.empty or len(df.columns) == 0:
            return jsonify({"error": "The uploaded CSV contains no data rows."}), 400

        if len(df) > MAX_CSV_ROWS:
            return jsonify({
                "error": f"CSV has {len(df):,} rows, which exceeds the limit of {MAX_CSV_ROWS:,} rows."
            }), 400

        requested_col = (request.form.get("text_column") or "").strip()
        if requested_col:
            if requested_col not in df.columns:
                return jsonify({
                    "error": (
                        f"Selected text column '{requested_col}' was not found in the CSV. "
                        f"Available columns: {', '.join(str(c) for c in df.columns)}"
                    )
                }), 400
            text_col = requested_col
        else:
            # Auto-detect common column names (Section 8 Page 4)
            lower_map = {str(c).strip().lower(): str(c) for c in df.columns}
            text_col = ""
            for candidate in ("text", "comment", "review", "message"):
                if candidate in lower_map:
                    text_col = lower_map[candidate]
                    break
            if not text_col:
                return jsonify({
                    "error": (
                        "Could not auto-detect a text column (expected text, comment, or review). "
                        f"Available columns: {', '.join(str(c) for c in df.columns)}"
                    )
                }), 400

        bundle = load_models()
        if not bundle.all_ready:
            return jsonify({
                "error": (
                    "Model not trained yet. Run: "
                    "python -m training.train_baseline, "
                    "python -m training.train_deep, and "
                    "python -m training.evaluate"
                ),
                "models_ready": False,
            }), 503

        try:
            preds_df = predict_bulk(df[text_col].astype(str).tolist())
        except ModelNotTrainedError as exc:
            return jsonify({"error": str(exc), "models_ready": False}), 503

        out_df = pd.concat([df.reset_index(drop=True), preds_df.reset_index(drop=True)], axis=1)

        # Compute summary stats
        total_rows = int(len(out_df))
        skipped_rows = int((out_df["predicted_sentiment"] == "skipped_empty").sum())
        analyzed_rows = total_rows - skipped_rows
        valid_mask = out_df["predicted_sentiment"] != "skipped_empty"

        sent_counts = (
            out_df.loc[valid_mask, "predicted_sentiment"].value_counts().to_dict()
            if analyzed_rows > 0
            else {}
        )
        emo_counts = (
            out_df.loc[valid_mask, "predicted_emotion"].value_counts().to_dict()
            if analyzed_rows > 0
            else {}
        )
        avg_sent_conf = (
            round(float(out_df.loc[valid_mask, "sentiment_confidence"].astype(float).mean()), 4)
            if analyzed_rows > 0
            else 0.0
        )
        avg_emo_conf = (
            round(float(out_df.loc[valid_mask, "emotion_confidence"].astype(float).mean()), 4)
            if analyzed_rows > 0
            else 0.0
        )

        # Serialize full CSV output in memory (never written to disk)
        csv_buf = io.StringIO()
        out_df.to_csv(csv_buf, index=False)

        # Return up to first 200 rows for smooth browser table rendering; full data in csv_content.
        preview_rows = []
        for row_idx in range(min(200, total_rows)):
            r = out_df.iloc[row_idx]
            s_conf = r["sentiment_confidence"]
            e_conf = r["emotion_confidence"]
            preview_rows.append({
                "row": row_idx + 1,
                "text": str(r[text_col]),
                "predicted_sentiment": str(r["predicted_sentiment"]),
                "sentiment_confidence": None if pd.isna(s_conf) else float(s_conf),
                "predicted_emotion": str(r["predicted_emotion"]),
                "emotion_confidence": None if pd.isna(e_conf) else float(e_conf),
            })

        return jsonify({
            "filename": filename,
            "text_column": text_col,
            "total_rows": total_rows,
            "analyzed_rows": analyzed_rows,
            "skipped_empty_rows": skipped_rows,
            "avg_sentiment_confidence": avg_sent_conf,
            "avg_emotion_confidence": avg_emo_conf,
            "sentiment_distribution": {str(k): int(v) for k, v in sent_counts.items()},
            "emotion_distribution": {str(k): int(v) for k, v in emo_counts.items()},
            "preview_rows": preview_rows,
            "preview_truncated": total_rows > 200,
            "csv_content": csv_buf.getvalue(),
        })

    @app.route("/api/sample-csv")
    def api_sample_csv() -> Response:
        """Serve a tiny in-memory sample CSV so reviewers can test bulk upload easily."""
        sample = (
            "id,comment\n"
            "1,yeh drama boht acha hai acting zabardast thi\n"
            "2,service bilkul bakwas thi paisay zaya ho gaye\n"
            "3,aaj class 10 baje hai\n"
            "4,delivery waqt par aa gayi boht khush hon!\n"
            "5,\n"
            "6,boht gussa aa raha hai bill double bhej diya 😡\n"
            "7,exam mein ache marks nahi aye bohat dukh hua 😢\n"
            "8,raat ko ajeeb awaz aayi boht dar lag raha tha\n"
            "9,khana bilkul ganda tha plate bhi saaf nahi thi\n"
            "10,yaqeen nahi aa raha itni jaldi result aa gaya!\n"
            "11,fast delivery but packing bilkul kharab thi\n"
            "12,kal university library 9 baje khulegi\n"
        )
        return Response(
            sample,
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=roman_urdu_sample_comments.csv"},
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
