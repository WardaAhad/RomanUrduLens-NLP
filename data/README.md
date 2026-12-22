# Datasets — RomanUrduLens

Both datasets are real, publicly available, human-labelled Roman Urdu corpora. Raw files live in `data/raw/` (local only) and deterministic stratified splits (70% train / 15% val / 15% test, `seed=42`) are saved in `data/processed/`.

---

## 1. Sentiment Dataset (Primary)

- **Name:** Roman Urdu sentiment (`junaid008/pak_roman_urdu_sentiment`, part of pakdata)
- **Source downloaded:** Hugging Face — https://huggingface.co/datasets/junaid008/pak_roman_urdu_sentiment (`csv/pak_roman_urdu_sentiment.csv`)
- **Alternative mirror (not used):** Kaggle — https://www.kaggle.com/datasets/junaidaslam00/pakistan-roman-urdu-sentiment
- **Original corpora combined:**
  1. UCI Machine Learning Repository — *Roman Urdu Data Set* (id 458, Zareen Sharf, doi:10.24432/C58325)
  2. UCI Machine Learning Repository — *Roman Urdu Sentiment Analysis Dataset (RUSAD)* (id 854, Khawar Mehmood, Daryl Essam, Muhammad Kamran Malik, doi:10.24432/C59046)
- **Licence (verified from dataset card):** Creative Commons Attribution 4.0 International (**CC BY 4.0**), https://creativecommons.org/licenses/by/4.0/
- **Schema:** `text`, `sentiment`, `source_dataset`, `source_row`
- **Explicit mapping:** `text` -> `text`, `sentiment` -> `label` (`positive`, `negative`, `neutral`).
- **Leakage guard:** `source_dataset` and `source_row` are **dropped before splitting and training** because RUSAD contains only `positive`/`negative` labels (`neutral` exists only in UCI 458).

---

## 2. Emotion Dataset

- **Name:** RUEmoCorp (Roman Urdu Emotion Corpus)
- **Source downloaded:** Hugging Face — https://huggingface.co/datasets/Khubaib01/RUEmoCorp (`RUEmoCorpus.csv`, gold annotated subset; the 134K silver subset is **not** used)
- **Archive:** Harvard Dataverse — https://doi.org/10.7910/DVN/BPWHOZ
- **Licence (verified from dataset card):** YAML metadata & body state **CC BY 4.0** (the Hugging Face README header also displays an Apache 2.0 badge; credit the RUEmoCorp authors when redistributing or publishing results).
- **Schema:** `message`, `emotion_label`
- **Explicit mapping:**
  - `message` -> `text`
  - `emotion_label` -> `label`, with canonical names matching Ekman / project spec:
    - `happy` -> `joy`
    - `sad` -> `sadness`
    - `anger` -> `anger`
    - `fear` -> `fear`
    - `disgust` -> `disgust`
    - `surprise` -> `surprise`
    - `none` -> `none`

---

## 3. Curated Context Evaluation Set

- **File:** `data/context_pairs.csv`
- **Purpose:** Evaluation and Context Demo **only** — **never used for training**.
- **Columns:** `context`, `reply`, `expected_sentiment_with_context`, `expected_emotion_with_context`, `shifts_from_reply_only`, `example_type`

---

## 4. Download Instructions

If reproducing from a fresh setup:

```powershell
python -c "import os, shutil; from huggingface_hub import hf_hub_download; os.makedirs('data/raw', exist_ok=True); shutil.copy2(hf_hub_download('junaid008/pak_roman_urdu_sentiment', 'csv/pak_roman_urdu_sentiment.csv', repo_type='dataset'), 'data/raw/pak_roman_urdu_sentiment.csv'); shutil.copy2(hf_hub_download('Khubaib01/RUEmoCorp', 'RUEmoCorpus.csv', repo_type='dataset'), 'data/raw/RUEmoCorpus.csv')"
python -m training.prepare_data
python -m training.audit_datasets
```
