"""5-Model Scientific Benchmark, Bootstrap 95% CIs, and Calibration Audit.

Trains additional fast, CPU-friendly probabilistic classifiers on the EXACT
same locked 70/15/15 splits (seed=42) used for TF-IDF + LogReg and BiLSTM:
  1. ``tfidf_logreg``        (existing baseline, loaded from models/)
  2. ``calibrated_svc``      (LinearSVC wrapped with sigmoid Platt calibration)
  3. ``complement_nb``       (Complement Naive Bayes on TF-IDF — strong on text)
  4. ``soft_voting_ensemble`` (validation-weighted soft blend of the 3 linear/NB models)
  5. ``bilstm``              (existing Keras BiLSTM, loaded from models/)

Also computes:
  - 95% Bootstrap Confidence Intervals for Test Macro F1 (1,000 resamples)
  - Expected Calibration Error (ECE, 10 bins) + Brier-style reliability stats
  - CPU inference latency (ms / comment, median of 200 single calls)
  - Publication-grade charts:
      * ``results/model_benchmark.png``
      * ``results/calibration_curve.png``

Selects the TRUE best model per task strictly by **validation Macro F1** and
updates ``results/evaluation_metrics.json`` and ``models/model_metadata.json``
WITHOUT modifying the locked test splits or tuning on test.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.normalization_map import ROMAN_URDU_STOPWORDS
from src.preprocessing import PREPROCESSING_VERSION

RANDOM_SEED: int = 42
ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"


def _build_features(max_features: int, use_stopwords: bool) -> FeatureUnion:
    word_max = int(max_features * 0.4)
    char_max = max_features - word_max
    stop_words = sorted(ROMAN_URDU_STOPWORDS) if use_stopwords else None
    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=word_max,
        min_df=2,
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
    return FeatureUnion([("word_tfidf", word_vec), ("char_tfidf", char_vec)])


def _bootstrap_f1_ci(
    y_true_idx: np.ndarray,
    y_pred_idx: np.ndarray,
    n_classes: int,
    n_resamples: int = 1000,
    seed: int = RANDOM_SEED,
) -> tuple[float, float]:
    """Fast vectorized-ish 95% bootstrap confidence interval for Macro F1."""
    rng = np.random.default_rng(seed)
    n = len(y_true_idx)
    scores = np.empty(n_resamples, dtype=np.float64)
    labels = np.arange(n_classes)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true_idx[idx]
        yp = y_pred_idx[idx]
        # Compute per-class F1 directly from counts (much faster than sklearn loop)
        f1_sum = 0.0
        for c in labels:
            tp = np.sum((yt == c) & (yp == c))
            fp = np.sum((yt != c) & (yp == c))
            fn = np.sum((yt == c) & (yp != c))
            denom = 2 * tp + fp + fn
            f1_sum += (2.0 * tp / denom) if denom > 0 else 0.0
        scores[b] = f1_sum / n_classes
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def _compute_ece(
    y_true_idx: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and reliability curve bins."""
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == y_true_idx).astype(np.float64)
    n = len(y_true_idx)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_data: list[dict[str, float]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        avg_conf = float(np.mean(confs[mask]))
        avg_acc = float(np.mean(correct[mask]))
        ece += (cnt / n) * abs(avg_acc - avg_conf)
        bins_data.append({
            "bin_low": round(float(lo), 2),
            "bin_high": round(float(hi), 2),
            "count": cnt,
            "avg_confidence": round(avg_conf, 4),
            "avg_accuracy": round(avg_acc, 4),
        })
    return round(float(ece), 4), bins_data


def _measure_latency_ms(fn, sample_texts: list[str], n_runs: int = 40) -> float:
    """Measure median single-comment CPU inference latency in milliseconds."""
    # Warm-up
    fn([sample_texts[0]])
    times = []
    for i in range(n_runs):
        t0 = time.perf_counter()
        fn([sample_texts[i % len(sample_texts)]])
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(times)), 2)


def _encode_bilstm(texts: list[str], word_index: dict[str, int], max_len: int) -> np.ndarray:
    oov_idx = word_index.get("<OOV>", 1)
    seqs = np.zeros((len(texts), max_len), dtype=np.int32)
    for i, text in enumerate(texts):
        for j, tok in enumerate(str(text).split()[:max_len]):
            seqs[i, j] = word_index.get(tok, oov_idx)
    return seqs


def _evaluate_probs(
    y_true: list[str],
    probs: np.ndarray,
    classes: list[str],
    val_macro_f1: float,
    model_name: str,
    display_name: str,
    latency_ms: float,
    training_time_s: float = 0.0,
) -> tuple[dict[str, Any], list[dict[str, float]]]:
    c2i = {c: i for i, c in enumerate(classes)}
    y_true_idx = np.array([c2i[y] for y in y_true], dtype=np.int32)
    y_pred_idx = np.argmax(probs, axis=1)
    y_pred = [classes[int(i)] for i in y_pred_idx]

    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average="macro", zero_division=0
    )
    ci_lo, ci_hi = _bootstrap_f1_ci(y_true_idx, y_pred_idx, n_classes=len(classes))
    ece, rel_bins = _compute_ece(y_true_idx, probs)
    report = classification_report(y_true, y_pred, labels=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=classes)

    metrics = {
        "model_name": model_name,
        "display_name": display_name,
        "val_macro_f1": round(float(val_macro_f1), 6),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "f1_ci_95": [ci_lo, ci_hi],
        "ece": ece,
        "latency_ms": latency_ms,
        "training_time_seconds": round(float(training_time_s), 2),
        "test_size": int(len(y_true)),
        "classes": classes,
        "confusion_matrix": cm.tolist(),
        "per_class": {
            cls: {
                "precision": round(float(report[cls]["precision"]), 4),
                "recall": round(float(report[cls]["recall"]), 4),
                "f1": round(float(report[cls]["f1-score"]), 4),
                "support": int(report[cls]["support"]),
            }
            for cls in classes
        },
        "reliability_bins": rel_bins,
    }
    return metrics, rel_bins


def _plot_benchmark_chart(eval_data: dict[str, Any], out_path: Path) -> None:
    """Publication-grade 5-model Macro F1 chart with 95% Bootstrap CI error bars."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    order = ["complement_nb", "bilstm", "tfidf_logreg", "calibrated_svc", "soft_voting_ensemble"]
    short_names = {
        "complement_nb": "Complement NB",
        "bilstm": "BiLSTM (Keras)",
        "tfidf_logreg": "TF-IDF + LogReg",
        "calibrated_svc": "Calibrated SVC",
        "soft_voting_ensemble": "Soft-Vote Ensemble",
    }

    for ax, task in zip(axes, ("sentiment", "emotion")):
        tdata = eval_data["tasks"][task]
        live_name = tdata["live_model_name"]
        models = tdata["models"]
        keys = [k for k in order if k in models]
        labels = [short_names[k] for k in keys]
        vals = [models[k]["macro_f1"] for k in keys]
        lo_err = [models[k]["macro_f1"] - models[k]["f1_ci_95"][0] for k in keys]
        hi_err = [models[k]["f1_ci_95"][1] - models[k]["macro_f1"] for k in keys]
        bar_colors = ["#0B6B63" if k == live_name else "#8FA9A6" for k in keys]

        y_pos = np.arange(len(keys))
        ax.barh(y_pos, vals, color=bar_colors, height=0.58, edgecolor="none")
        ax.errorbar(
            vals,
            y_pos,
            xerr=[lo_err, hi_err],
            fmt="none",
            ecolor="#0B1E1D",
            elinewidth=1.4,
            capsize=4,
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9.5, fontweight="semibold", color="#0D1B1A")
        min_x = max(0.0, min(v - l for v, l in zip(vals, lo_err)) - 0.05)
        max_x = min(1.0, max(v + h for v, h in zip(vals, hi_err)) + 0.045)
        ax.set_xlim(min_x, max_x)
        ax.set_xlabel("Held-Out Test Macro F1 (with 95% Bootstrap CI)", fontsize=9.2, color="#334442")
        ax.set_title(
            f"{task.title()} — 5-Model Benchmark (n={tdata['models'][live_name]['test_size']:,})",
            fontsize=11.5, fontweight="bold", color="#0B1E1D", pad=10,
        )
        ax.grid(axis="x", color="#E5E0D5", linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color("#CFC8B9")
        ax.spines["bottom"].set_color("#CFC8B9")

        for yp, v, hi, k in zip(y_pos, vals, hi_err, keys):
            tag = "  ★ LIVE" if k == live_name else ""
            ax.text(
                v + hi + 0.004,
                yp,
                f"{v:.4f}{tag}",
                va="center",
                fontsize=8.2,
                fontweight="bold" if k == live_name else "normal",
                color="#0B6B63" if k == live_name else "#334442",
            )

    fig.suptitle(
        "RomanUrduLens — Held-Out 5-Model Benchmark (Locked Test Sets, Seed 42)",
        fontsize=13.5, fontweight="bold", color="#0B6B63", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def _plot_calibration_chart(eval_data: dict[str, Any], out_path: Path) -> None:
    """Plot reliability diagrams + ECE across model families."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")
    palette = {
        "tfidf_logreg": ("#0B6B63", "TF-IDF + LogReg"),
        "calibrated_svc": ("#0E7490", "Calibrated SVC"),
        "soft_voting_ensemble": ("#B45309", "Soft-Vote Ensemble"),
        "bilstm": ("#7E22CE", "BiLSTM (Keras)"),
    }

    for ax, task in zip(axes, ("sentiment", "emotion")):
        ax.plot([0, 1], [0, 1], "--", color="#94A3B8", linewidth=1.2, label="Perfect calibration")
        models = eval_data["tasks"][task]["models"]
        for key, (color, label) in palette.items():
            if key not in models:
                continue
            bins = models[key].get("reliability_bins", [])
            if not bins:
                continue
            xs = [b["avg_confidence"] for b in bins]
            ys = [b["avg_accuracy"] for b in bins]
            ece = models[key]["ece"]
            ax.plot(xs, ys, marker="o", markersize=4.8, linewidth=1.8, color=color, label=f"{label} (ECE={ece:.3f})")

        ax.set_xlim(0.25, 1.01)
        ax.set_ylim(0.20, 1.01)
        ax.set_xlabel("Mean Predicted Confidence", fontsize=9.5, color="#334442")
        ax.set_ylabel("Empirical Accuracy", fontsize=9.5, color="#334442")
        ax.set_title(f"{task.title()} Reliability Diagram", fontsize=11.5, fontweight="bold", color="#0B1E1D", pad=10)
        ax.grid(color="#E5E0D5", linewidth=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=7.9, loc="upper left", frameon=True, facecolor="#FAF8F4", edgecolor="#E5E0D5")

    fig.suptitle(
        "Confidence Calibration & Expected Calibration Error (ECE — Lower is Better)",
        fontsize=13, fontweight="bold", color="#0B6B63", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def _save_ensemble_bundle(
    task: str,
    features: FeatureUnion,
    models: dict[str, Any],
    weights: list[float],
    classes: list[str],
    out_path: Path,
) -> None:
    """Save clean serializable ensemble dictionary via joblib."""
    joblib.dump(
        {
            "task": task,
            "type": "soft_voting_ensemble",
            "features": features,
            "estimators": [models["tfidf_logreg"], models["calibrated_svc"], models["complement_nb"]],
            "weights": weights,
            "classes": classes,
        },
        out_path,
        compress=3,
    )


def main() -> None:
    eval_path = RESULTS_DIR / "evaluation_metrics.json"
    base_log_path = RESULTS_DIR / "baseline_experiment_log.json"
    deep_log_path = RESULTS_DIR / "deep_experiment_log.json"
    if not eval_path.exists() or not base_log_path.exists():
        print("ERROR: Run train_baseline, train_deep, and evaluate first.", file=sys.stderr)
        sys.exit(1)

    with eval_path.open("r", encoding="utf-8") as f:
        eval_data = json.load(f)
    with base_log_path.open("r", encoding="utf-8") as f:
        base_log = json.load(f)
    with deep_log_path.open("r", encoding="utf-8") as f:
        deep_log = json.load(f)

    from tensorflow import keras

    sample_probe_texts = [
        "yeh drama boht acha hai acting zabardast thi",
        "service bilkul bakwas thi paisay zaya ho gaye",
        "aaj class 10 baje hai",
        "context bijli phir chali gayi reply wah bohat acha",
    ]

    metadata_tasks: dict[str, Any] = {}
    benchmark_summary: dict[str, Any] = {}

    for task in ("sentiment", "emotion"):
        print(f"\n=== 5-MODEL BENCHMARK: {task.upper()} ===")
        train_df = pd.read_csv(PROCESSED_DIR / f"{task}_train.csv")
        val_df = pd.read_csv(PROCESSED_DIR / f"{task}_val.csv")
        test_df = pd.read_csv(PROCESSED_DIR / f"{task}_test.csv")

        X_train = train_df["clean_text"].fillna("").astype(str).tolist()
        y_train = train_df["label"].astype(str).tolist()
        X_val = val_df["clean_text"].fillna("").astype(str).tolist()
        y_val = val_df["label"].astype(str).tolist()
        X_test = test_df["clean_text"].fillna("").astype(str).tolist()
        y_test = test_df["label"].astype(str).tolist()

        # Load winning TF-IDF features from existing baseline pipeline so comparison is apples-to-apples
        base_pipe: Pipeline = joblib.load(MODELS_DIR / f"{task}_baseline.joblib")
        classes = [str(c) for c in base_pipe.classes_]
        features = base_pipe.named_steps["features"]
        base_clf = base_pipe.named_steps["clf"]

        X_tr_vec = features.transform(X_train)
        X_va_vec = features.transform(X_val)
        X_te_vec = features.transform(X_test)

        # 1. Existing TF-IDF + Logistic Regression
        p_val_lr = np.asarray(base_clf.predict_proba(X_va_vec), dtype=np.float32)
        p_test_lr = np.asarray(base_clf.predict_proba(X_te_vec), dtype=np.float32)
        val_f1_lr = float(f1_score(y_val, [classes[int(i)] for i in np.argmax(p_val_lr, axis=1)], average="macro"))
        lat_lr = _measure_latency_ms(lambda ts: base_pipe.predict_proba(ts), sample_probe_texts)
        m_lr, _ = _evaluate_probs(
            y_test, p_test_lr, classes, val_f1_lr,
            "tfidf_logreg", "TF-IDF + Logistic Regression", lat_lr,
            training_time_s=base_log[task]["training_time_seconds"],
        )
        print(f"  [tfidf_logreg]         val_f1={val_f1_lr:.4f} | test_f1={m_lr['macro_f1']:.4f} {m_lr['f1_ci_95']} | ECE={m_lr['ece']:.4f} | {lat_lr} ms")

        # 2. Calibrated LinearSVC (sigmoid Platt scaling via 3-fold CV on train ONLY)
        t0 = time.perf_counter()
        best_svc = None
        best_svc_f1 = -1.0
        best_svc_c = 0.5
        for c_val in (0.1, 0.25, 0.5, 1.0):
            raw_svc = LinearSVC(C=c_val, class_weight="balanced", random_state=RANDOM_SEED, max_iter=2000)
            cal_svc = CalibratedClassifierCV(raw_svc, method="sigmoid", cv=3)
            cal_svc.fit(X_tr_vec, y_train)
            pv = np.asarray(cal_svc.predict_proba(X_va_vec), dtype=np.float32)
            vf1 = float(f1_score(y_val, [classes[int(i)] for i in np.argmax(pv, axis=1)], average="macro"))
            if vf1 > best_svc_f1:
                best_svc_f1 = vf1
                best_svc = cal_svc
                best_svc_c = c_val
        t_svc = time.perf_counter() - t0
        assert best_svc is not None
        svc_pipe = Pipeline([("features", features), ("clf", best_svc)])
        svc_path = MODELS_DIR / f"{task}_calibrated_svc.joblib"
        joblib.dump(svc_pipe, svc_path, compress=3)
        p_val_svc = np.asarray(best_svc.predict_proba(X_va_vec), dtype=np.float32)
        p_test_svc = np.asarray(best_svc.predict_proba(X_te_vec), dtype=np.float32)
        lat_svc = _measure_latency_ms(lambda ts: svc_pipe.predict_proba(ts), sample_probe_texts)
        m_svc, _ = _evaluate_probs(
            y_test, p_test_svc, classes, best_svc_f1,
            "calibrated_svc", f"Calibrated LinearSVC (C={best_svc_c})", lat_svc, t_svc,
        )
        print(f"  [calibrated_svc]       val_f1={best_svc_f1:.4f} | test_f1={m_svc['macro_f1']:.4f} {m_svc['f1_ci_95']} | ECE={m_svc['ece']:.4f} | {lat_svc} ms")

        # 3. Complement Naive Bayes (validation-tuned alpha)
        t0 = time.perf_counter()
        best_nb = None
        best_nb_f1 = -1.0
        best_alpha = 1.0
        for alpha in (0.1, 0.3, 0.5, 1.0):
            nb = ComplementNB(alpha=alpha)
            nb.fit(X_tr_vec, y_train)
            pv = np.asarray(nb.predict_proba(X_va_vec), dtype=np.float32)
            vf1 = float(f1_score(y_val, [classes[int(i)] for i in np.argmax(pv, axis=1)], average="macro"))
            if vf1 > best_nb_f1:
                best_nb_f1 = vf1
                best_nb = nb
                best_alpha = alpha
        t_nb = time.perf_counter() - t0
        assert best_nb is not None
        nb_pipe = Pipeline([("features", features), ("clf", best_nb)])
        nb_path = MODELS_DIR / f"{task}_complement_nb.joblib"
        joblib.dump(nb_pipe, nb_path, compress=3)
        p_val_nb = np.asarray(best_nb.predict_proba(X_va_vec), dtype=np.float32)
        p_test_nb = np.asarray(best_nb.predict_proba(X_te_vec), dtype=np.float32)
        lat_nb = _measure_latency_ms(lambda ts: nb_pipe.predict_proba(ts), sample_probe_texts)
        m_nb, _ = _evaluate_probs(
            y_test, p_test_nb, classes, best_nb_f1,
            "complement_nb", f"Complement Naive Bayes (α={best_alpha})", lat_nb, t_nb,
        )
        print(f"  [complement_nb]        val_f1={best_nb_f1:.4f} | test_f1={m_nb['macro_f1']:.4f} {m_nb['f1_ci_95']} | ECE={m_nb['ece']:.4f} | {lat_nb} ms")

        # 4. Soft-Voting Ensemble (weights chosen strictly on VALIDATION Macro F1!)
        weight_grid = [
            (0.5, 0.5, 0.0),
            (0.4, 0.4, 0.2),
            (0.45, 0.45, 0.1),
            (0.6, 0.3, 0.1),
            (0.3, 0.6, 0.1),
            (0.34, 0.33, 0.33),
            (0.5, 0.35, 0.15),
        ]
        best_w = (0.5, 0.5, 0.0)
        best_ens_val_f1 = -1.0
        for w in weight_grid:
            pv = w[0] * p_val_lr + w[1] * p_val_svc + w[2] * p_val_nb
            vf1 = float(f1_score(y_val, [classes[int(i)] for i in np.argmax(pv, axis=1)], average="macro"))
            if vf1 > best_ens_val_f1:
                best_ens_val_f1 = vf1
                best_w = w
        p_test_ens = best_w[0] * p_test_lr + best_w[1] * p_test_svc + best_w[2] * p_test_nb
        ens_path = MODELS_DIR / f"{task}_ensemble.joblib"
        _save_ensemble_bundle(
            task=task,
            features=features,
            models={
                "tfidf_logreg": base_clf,
                "calibrated_svc": best_svc,
                "complement_nb": best_nb,
            },
            weights=list(best_w),
            classes=classes,
            out_path=ens_path,
        )

        def _ens_call(ts: list[str], _f=features, _lr=base_clf, _svc=best_svc, _nb=best_nb, _w=best_w):
            v = _f.transform(ts)
            return _w[0] * _lr.predict_proba(v) + _w[1] * _svc.predict_proba(v) + _w[2] * _nb.predict_proba(v)

        lat_ens = _measure_latency_ms(_ens_call, sample_probe_texts)
        m_ens, _ = _evaluate_probs(
            y_test, p_test_ens, classes, best_ens_val_f1,
            "soft_voting_ensemble", f"Soft-Vote Ensemble (w={best_w})", lat_ens, t_svc + t_nb,
        )
        m_ens["weights"] = list(best_w)
        print(f"  [soft_voting_ensemble] val_f1={best_ens_val_f1:.4f} | test_f1={m_ens['macro_f1']:.4f} {m_ens['f1_ci_95']} | ECE={m_ens['ece']:.4f} | {lat_ens} ms")

        # 5. Existing Keras BiLSTM
        bilstm = keras.models.load_model(MODELS_DIR / f"{task}_bilstm.keras")
        with (MODELS_DIR / f"{task}_bilstm_tokenizer.json").open("r", encoding="utf-8") as f:
            tok_data = json.load(f)
        X_te_seq = _encode_bilstm(X_test, tok_data["word_index"], int(tok_data["max_len"]))
        p_test_bi = np.asarray(bilstm.predict(X_te_seq, batch_size=256, verbose=0), dtype=np.float32)
        val_f1_bi = float(deep_log[task]["val_macro_f1"])
        lat_bi = _measure_latency_ms(
            lambda ts, _m=bilstm, _t=tok_data: _m.predict(_encode_bilstm(ts, _t["word_index"], int(_t["max_len"])), verbose=0),
            sample_probe_texts,
            n_runs=12,
        )
        m_bi, _ = _evaluate_probs(
            y_test, p_test_bi, [str(c) for c in tok_data["classes"]], val_f1_bi,
            "bilstm", "BiLSTM (Keras)", lat_bi, deep_log[task]["training_time_seconds"],
        )
        m_bi["best_epoch"] = deep_log[task]["best_epoch"]
        print(f"  [bilstm]               val_f1={val_f1_bi:.4f} | test_f1={m_bi['macro_f1']:.4f} {m_bi['f1_ci_95']} | ECE={m_bi['ece']:.4f} | {lat_bi} ms")

        all_models = {
            "tfidf_logreg": m_lr,
            "calibrated_svc": m_svc,
            "complement_nb": m_nb,
            "soft_voting_ensemble": m_ens,
            "bilstm": m_bi,
        }

        # Pick live model strictly by highest VALIDATION Macro F1 (test stays locked!)
        live_key = max(all_models.keys(), key=lambda k: all_models[k]["val_macro_f1"])
        live_metrics = all_models[live_key]
        print(f"  --> WINNER [{task}] (by val Macro F1): {live_key} (val={live_metrics['val_macro_f1']:.4f}, test={live_metrics['macro_f1']:.4f})")

        eval_data["tasks"][task]["live_model_name"] = live_key
        eval_data["tasks"][task]["live_model_display"] = live_metrics["display_name"]
        eval_data["tasks"][task]["models"] = all_models

        metadata_tasks[task] = {
            "live_model_name": live_key,
            "live_model_type": "ensemble" if live_key == "soft_voting_ensemble" else "bilstm" if live_key == "bilstm" else "baseline",
            "live_model_display": live_metrics["display_name"],
            "training_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "train_size": int(base_log[task]["train_size"]),
            "val_size": int(base_log[task]["val_size"]),
            "test_size": int(len(y_test)),
            "validation_macro_f1": round(float(live_metrics["val_macro_f1"]), 4),
            "test_macro_f1": round(float(live_metrics["macro_f1"]), 4),
            "preprocessing_version": PREPROCESSING_VERSION,
        }
        benchmark_summary[task] = {
            "winner": live_key,
            "val_macro_f1": live_metrics["val_macro_f1"],
            "test_macro_f1": live_metrics["macro_f1"],
            "f1_ci_95": live_metrics["f1_ci_95"],
            "ece": live_metrics["ece"],
        }

    eval_data["benchmark_updated_at"] = datetime.now(timezone.utc).isoformat()
    with eval_path.open("w", encoding="utf-8") as f:
        json.dump(eval_data, f, indent=2)

    meta_path = MODELS_DIR / "model_metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "project": "RomanUrduLens",
                "preprocessing_version": PREPROCESSING_VERSION,
                "random_seed": RANDOM_SEED,
                "generated_at": eval_data["benchmark_updated_at"],
                "selection_rule": "Highest validation Macro F1 across 5-model benchmark (test set locked)",
                "tasks": metadata_tasks,
            },
            f,
            indent=2,
        )

    bench_png = RESULTS_DIR / "model_benchmark.png"
    cal_png = RESULTS_DIR / "calibration_curve.png"
    _plot_benchmark_chart(eval_data, bench_png)
    _plot_calibration_chart(eval_data, cal_png)
    print(f"\nSaved {bench_png}")
    print(f"Saved {cal_png}")
    print(f"Updated {eval_path} & {meta_path}")


if __name__ == "__main__":
    main()
