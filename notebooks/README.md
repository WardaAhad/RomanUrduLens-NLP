# Optional GPU Extension — Fine-Tuning XLM-RoBERTa (Option A)

Because the local build environment is CPU-only (no NVIDIA GPU / CUDA), the live
project benchmarks **TF-IDF + Logistic Regression**, **Calibrated LinearSVC**,
**Complement Naive Bayes**, **Soft-Vote Ensemble**, and **Keras BiLSTM (Option B)**.

If you have access to a free GPU (Google Colab or Kaggle), you can optionally
fine-tune `xlm-roberta-base` on the exact same locked `data/processed/` splits
(`seed=42`, max length 128, batch 32, lr `2e-5`, up to 4 epochs, early stopping
on validation Macro F1) using Hugging Face `Trainer`.

> **Honesty rule:** No XLM-RoBERTa metrics are reported in `README.md` or the UI
> until the model is actually fine-tuned and evaluated on the locked test split.
