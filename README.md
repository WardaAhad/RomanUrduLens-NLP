# RomanUrduLens

**Context-aware sentiment & emotion analysis for Roman Urdu comments — 5-model benchmark, live Arena, explainability, calibration audit & Dark Mode, running 100% locally with Flask.**

![Python](https://img.shields.io/badge/Python-3.11-0B6B63?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1.3-0B1E1D?style=flat-square&logo=flask&logoColor=white)
![Models](https://img.shields.io/badge/Models-5--Model%20Benchmark-0B6B63?style=flat-square)
![Sentiment F1](https://img.shields.io/badge/Sentiment%20Macro%20F1-0.7040-059669?style=flat-square)
![Emotion F1](https://img.shields.io/badge/Emotion%20Macro%20F1-0.9278-059669?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-22%2F22%20pytest%20Passing-059669?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-0B1E1D?style=flat-square)

RomanUrduLens goes far beyond a notebook demo: it is a **complete, reproducible, research-grade local NLP application** built for Pakistani Roman Urdu and code-mixed (Roman Urdu + English) text — **no external AI APIs, no database, no user tracking, and no Streamlit**.

---

## Live Demo Walkthrough

![RomanUrduLens Live Demo Walkthrough](assets/demo.gif)

> **Full HD Walkthrough Video (1280×720, ~30s):** [Download / Play `demo_walkthrough.mp4` (12.3 MB)](https://github.com/WardaAhad/RomanUrduLens-NLP/raw/main/assets/demo_walkthrough.mp4)

---

## What Makes RomanUrduLens Stand Out

| Capability | Why It Stands Out |
|---|---|
| **5-Model Scientific Benchmark** | Compares `Soft-Vote Ensemble`, `Calibrated LinearSVC`, `TF-IDF + LogReg`, `Complement NB`, and `Keras BiLSTM` on identical locked splits (`seed=42`) with **95% Bootstrap Confidence Intervals**, **Expected Calibration Error (ECE)**, and **median CPU latency (ms)** |
| **Live 5-Model Arena** | Click **Compare All 5 Models** on any Roman Urdu comment to see every model's prediction & confidence side by side in real time |
| **Leakage-Audited Data Pipeline** | Pre-split deduplication caught **1,344 duplicate emotion rows** and **213 sentiment rows**; `source_dataset` dropped to prevent RUSAD Neutral-class leakage (`0/0/0` overlap) |
| **Explainability + What-If** | Batched leave-one-word-out highlights + probability-drop deltas (`pp`) + one-click **What-If: Remove Top Word** test |
| **Live Normalization Trace** | 6-step visual trace revealing raw → noise stripped → emoji tokens → repeat collapse → punctuation → spelling normalization |
| **Honest Context Evaluation** | Separate 64-pair curated evaluation (`46.9% → 64.1%`, `+17.2 pp`) — never merged into held-out test metrics, zero fake sarcasm claims |
| **Clean Executive Dashboard + Dark Mode** | Redesigned minimal UI (`#0B1E1D` / `#F6F4EF` / `#0B6B63`) with slim single-line navbar (`Overview`, `Analyze`, `Context`, `Bulk CSV`, `Metrics`, `About`), SVG ring KPIs, **Obsidian Night Dark Mode** toggle, `Ctrl+Enter` shortcut, collapsible Trace & JSON viewer |
| **In-Memory Bulk CSV** | Up to 5,000 rows processed in `~0.48 s` strictly in memory, `skipped_empty` preserved, distribution charts, downloadable CSV |
| **One-Click Launch & Tests** | `run.bat` Windows launcher + `22/22 pytest` suite verified locally |

---

## Architecture Overview

```mermaid
flowchart LR
    A["Raw Roman Urdu Text\n(+ optional context)"] --> B["Shared clean_text()\n& Normalization Map"]
    B --> C["6-Step Trace\n(/api/trace)"]
    B --> D["5 Trained Models\n(seed = 42, locked splits)"]
    D --> E["Live Selection by\nValidation Macro F1"]
    E --> F["Soft-Vote Ensemble\nSentiment 0.7040 · Emotion 0.9278"]
    F --> G["LOO Explainability\n& What-If Simulator"]
    D --> H["Live 5-Model Arena\n(/api/compare)"]
    F --> I["In-Memory Bulk CSV\n(<= 5,000 rows, ~0.48s)"]
```

---

## Real 5-Model Benchmark (Locked Held-Out Test Sets, Seed 42)

| Task | Model | Val F1 | Test Acc. | Test Macro F1 | 95% Bootstrap CI | ECE ↓ | CPU ms | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Sentiment** (`n=4,538`) | **Soft-Vote Ensemble** | **0.7001** | **0.7074** | **0.7040** | `[0.6916, 0.7163]` | 0.0504 | 12.25 | **Live ★** |
| Sentiment | Calibrated LinearSVC | 0.6963 | 0.7065 | 0.7017 | `[0.6889, 0.7145]` | 0.0458 | 11.31 | Compared |
| Sentiment | TF-IDF + Logistic Regression | 0.6951 | 0.7005 | 0.6983 | `[0.6847, 0.7114]` | 0.0522 | 3.75 | Compared |
| Sentiment | BiLSTM (Keras, best ep 1) | 0.6730 | 0.6844 | 0.6830 | `[0.6693, 0.6958]` | **0.0286** | 197.36 | Compared |
| Sentiment | Complement Naive Bayes | 0.6630 | 0.6761 | 0.6669 | `[0.6541, 0.6808]` | 0.0549 | 7.30 | Compared |
| **Emotion** (`n=3,997`) | **Soft-Vote Ensemble** | **0.9354** | **0.9277** | **0.9278** | `[0.9200, 0.9355]` | 0.0468 | 15.84 | **Live ★** |
| Emotion | TF-IDF + Logistic Regression | 0.9339 | 0.9277 | 0.9278 | `[0.9197, 0.9354]` | **0.0186** | 3.70 | Compared |
| Emotion | Calibrated LinearSVC | 0.9315 | 0.9272 | 0.9272 | `[0.9191, 0.9355]` | 0.0534 | 11.93 | Compared |
| Emotion | BiLSTM (Keras, best ep 3) | 0.9191 | 0.9094 | 0.9096 | `[0.9007, 0.9182]` | 0.0327 | 203.65 | Compared |
| Emotion | Complement Naive Bayes | 0.8446 | 0.8386 | 0.8368 | `[0.8261, 0.8474]` | 0.0857 | 5.87 | Compared |

*Live models are chosen strictly by highest **validation Macro F1** (`models/model_metadata.json`). Full exact per-class metrics, reliability bins, and accuracy values live in [`results/evaluation_metrics.json`](results/evaluation_metrics.json).*

### Benchmark & Probability Calibration Charts

![5-Model Benchmark with 95% Bootstrap CI](results/model_benchmark.png)

![Reliability Diagrams and Expected Calibration Error](results/calibration_curve.png)

### Confusion Matrices

![Sentiment Confusion Matrices](results/confusion_matrix_sentiment.png)

![Emotion Confusion Matrices](results/confusion_matrix_emotion.png)

---

## Datasets & Leakage Audit

| Task | Dataset | Raw Rows | Dupes Removed | Short/Empty | Clean Rows | Splits (70 / 15 / 15) | Licence |
|---|---|---:|---:|---:|---:|---|---|
| **Sentiment** | [`junaid008/pak_roman_urdu_sentiment`](https://huggingface.co/datasets/junaid008/pak_roman_urdu_sentiment) (UCI 458 + RUSAD 854) | 30,512 | 213 | 52 | **30,247** | 21,172 / 4,537 / 4,538 | CC BY 4.0 |
| **Emotion** | [`Khubaib01/RUEmoCorp`](https://huggingface.co/datasets/Khubaib01/RUEmoCorp) (`RUEmoCorpus.csv`, gold) | 28,002 | 1,344 | 12 | **26,646** | 18,652 / 3,997 / 3,997 | CC BY 4.0 |
| **Context Eval** | `data/context_pairs.csv` *(eval & demo only)* | 64 | — | — | **64** | Never trained on | MIT |

**Separate Context-Pair Evaluation:** Sentiment accuracy improved from **46.9%** (reply-only) to **64.1%** (with context, **+17.2 pp**, **14 pairs flipped**); emotion shifted **35.9% → 39.1%**.

---

## Screenshots (Redesigned Local Dashboard — Dec 29, 2026)

### 1. Executive Overview Dashboard (Light Mode)
![RomanUrduLens Overview Dashboard](screenshots/01_home.png)

### 2. Obsidian Night Dark Mode
![RomanUrduLens Dark Mode](screenshots/08_dark_mode.png)

### 3. Analyze + Key Words + Live 5-Model Arena + Normalization Trace
![RomanUrduLens Analyze and 5-Model Arena](screenshots/02_analyze_single.png)

### 4. Context Comparison — Real Flip (`Positive → Negative`)
![RomanUrduLens Context Flip](screenshots/03b_analyze_context_flip.png)

*Honest sarcasm-style limitation (`"wah bohat acha!"` after `"bijli phir chali gayi, teesri dafa hai aaj"`):*

![RomanUrduLens Sarcasm Limitation](screenshots/03_analyze_context.png)

### 5. Context Demo (6 Live Side-by-Side Pairs)
![RomanUrduLens Context Demo](screenshots/04_context_demo.png)

### 6. Bulk CSV Analysis (In-Memory Upload + Charts + Download)
![RomanUrduLens Bulk CSV](screenshots/05_bulk_csv.png)

### 7. Metrics, Calibration & Audit
![RomanUrduLens Metrics](screenshots/06_performance.png)

### 8. About & Specs
![RomanUrduLens About](screenshots/07_about.png)

---

## Quick Start (Windows PowerShell)

**One-click launch (after setup):** double-click [`run.bat`](run.bat), or run:

```powershell
# 1. Create virtual environment (optional, recommended)
python -m venv env
.\env\Scripts\Activate.ps1

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Prepare & audit datasets (see data/README.md for raw downloads)
python -m training.prepare_data
python -m training.audit_datasets

# 4. Train baseline, deep BiLSTM, evaluate, and run 5-model benchmark
python -m training.train_baseline
python -m training.train_deep
python -m training.evaluate
python -m training.benchmark_models

# 5. Verify automated tests (22/22)
python -m pytest -q

# 6. Start locally -> http://127.0.0.1:5000
python app.py
```

### API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/predict` | `POST` | Sentiment, emotion, probabilities, top-5 LOO highlights, 6-step preprocessing trace, optional context comparison |
| `/api/compare` | `POST` | Live side-by-side predictions across all 5 trained model families |
| `/api/trace` | `POST` | Step-by-step Roman Urdu normalization trace |
| `/api/bulk` | `POST` | In-memory UTF-8/BOM CSV batch analysis (max 5 MB, 5,000 rows) |
| `/api/sample-csv` | `GET` | Download a ready-made 12-row Roman Urdu sample CSV |

---

## Honest Limitations & Future Work

- **No sarcasm-detection claim:** Sarcasm-style examples are included strictly in the Context Demo and error analysis.
- **Single-comment training corpora:** Primary datasets do not contain multi-turn conversations; context evaluation is reported separately on 64 curated pairs.
- **Neutral boundary & emotion subjectivity:** 50% of reviewed sentiment errors occur on `neutral_vs_polar_boundary`; RUEmoCorp annotations are subjective.
- **Optional GPU extension:** See [`notebooks/README.md`](notebooks/README.md) for fine-tuning `xlm-roberta-base` on Colab/Kaggle GPU (no transformer metrics are claimed until actually executed).

---

## Owner & Licence

- **Owner:** Warda Ahad
- **Code Licence:** MIT ([`LICENSE`](LICENSE))
