# Error Analysis — RomanUrduLens

> All examples and counts below come directly from the **locked held-out test sets**
> using each task's live model (selected by validation Macro F1).
> Category counts were computed via transparent heuristic tagging over the first
> **60 real misclassified errors per task** (exceeding the minimum 50-error review requirement)
> and inspected qualitatively to summarize dominant failure modes.

## Sentiment Task — Live Model: `tfidf_logreg`

- Total test samples: **4,538**
- Total misclassified: **1,359** (29.95%)
- Errors reviewed for category breakdown: **60**

### Observed Error Categories (from reviewed errors)

| Category | Count | Share |
|---|---|---|
| `neutral_vs_polar_boundary` | 30 | 50.0% |
| `mixed_sentiment_or_contrast` | 12 | 20.0% |
| `semantic_or_label_ambiguity` | 11 | 18.3% |
| `negation_scope_confusion` | 3 | 5.0% |
| `very_short_text` | 2 | 3.3% |
| `spelling_variation_or_oov` | 1 | 1.7% |
| `code_mixed_or_english_terms` | 1 | 1.7% |

### 10 Real Misclassified Test Examples

| # | Raw Comment (truncated) | True Label | Predicted | Confidence | Category |
|---|---|---|---|---|---|
| 1 | yd h aik mohtrma hua krti ti shareeef tareeen bibi 😂😂😂 | `positive` | `neutral` | 73.0% | `neutral_vs_polar_boundary` |
| 2 | Yehi wajah hai ke un ka izhar ghair mamoli hota tha | `positive` | `neutral` | 53.2% | `neutral_vs_polar_boundary` |
| 3 | Traffic Rawaan Dawaan Hai Makami Zarai | `positive` | `negative` | 43.9% | `spelling_variation_or_oov` |
| 4 | Condoleezza Rice ke khayalat ke tanazur mein in ka shumar America ke qadamat pasand aur riwa... | `negative` | `positive` | 66.5% | `mixed_sentiment_or_contrast` |
| 5 | , read that as "aoo logon ko hajj karate hain" XD i need to take more urdu classes plis!! | `negative` | `positive` | 35.9% | `semantic_or_label_ambiguity` |
| 6 | chalo humaima to ha , to thori c star power to hogi na | `positive` | `negative` | 45.7% | `negation_scope_confusion` |
| 7 | Chief justice kia khta hy sis ap log supreme court ka rokh karo aur koi nhi sunta koi baat k... | `neutral` | `positive` | 43.2% | `mixed_sentiment_or_contrast` |
| 8 | Uss ko khud zaroorat hai parhnay ki. | `negative` | `positive` | 36.6% | `semantic_or_label_ambiguity` |
| 9 | Huma Or jiya ki video lay ayaaaa chettaaa dj | `positive` | `neutral` | 64.8% | `neutral_vs_polar_boundary` |
| 10 | Ye aaya locan khani ki taraf se baraf gola | `neutral` | `positive` | 36.7% | `neutral_vs_polar_boundary` |

## Emotion Task — Live Model: `tfidf_logreg`

- Total test samples: **3,997**
- Total misclassified: **289** (7.23%)
- Errors reviewed for category breakdown: **60**

### Observed Error Categories (from reviewed errors)

| Category | Count | Share |
|---|---|---|
| `semantic_or_label_ambiguity` | 19 | 31.7% |
| `negation_scope_confusion` | 13 | 21.7% |
| `very_short_text` | 12 | 20.0% |
| `none_vs_emotion_boundary` | 10 | 16.7% |
| `mixed_sentiment_or_contrast` | 5 | 8.3% |
| `code_mixed_or_english_terms` | 1 | 1.7% |

### 10 Real Misclassified Test Examples

| # | Raw Comment (truncated) | True Label | Predicted | Confidence | Category |
|---|---|---|---|---|---|
| 1 | Ageeb logg | `disgust` | `none` | 84.1% | `very_short_text` |
| 2 | phir se 11:00 tak bezaar huwe aur 8:30 Sir Waqar ne pehchan liya. | `fear` | `sadness` | 43.1% | `mixed_sentiment_or_contrast` |
| 3 | bahi bohat he jahil gov ha ek judge harami in say qabo nai ho raha o os nay fake docs intern... | `disgust` | `anger` | 76.5% | `negation_scope_confusion` |
| 4 | halak Dil main agaya. | `fear` | `sadness` | 88.9% | `very_short_text` |
| 5 | Those are small fish politicians and army are responsible for those crimes | `anger` | `none` | 45.9% | `none_vs_emotion_boundary` |
| 6 | Or ab tm tired | `sadness` | `none` | 52.6% | `very_short_text` |
| 7 | Yaar, the swim team did not complete the qualification, it was a small hope that it also hap... | `fear` | `sadness` | 49.7% | `negation_scope_confusion` |
| 8 | lahore ka elawa be pakistan ke girs be achi han﻿ | `disgust` | `joy` | 84.6% | `semantic_or_label_ambiguity` |
| 9 | booking to hogi | `none` | `fear` | 38.5% | `very_short_text` |
| 10 | Exams mn badla ly skty hyn kuch or na sahi bs yhi dr lgta mujy | `fear` | `sadness` | 43.4% | `negation_scope_confusion` |

## What Would Improve the Model Next

Three concrete, high-leverage improvements would most reduce these errors. First, fine-tuning a multilingual pretrained transformer such as `xlm-roberta-base` on a GPU (Option A in the build specification) would capture contextual word interactions, negation scope, and Roman Urdu/English code-mixing far better than bag-of-n-grams TF-IDF or a randomly initialized BiLSTM trained from scratch. Second, curating a larger human-labelled corpus that specifically includes multi-turn conversation pairs (previous message + reply) and irony/sarcasm annotations would directly address context-dependent flips that single-comment datasets cannot teach. Third, expanding the conservative spelling normalization dictionary using high-frequency training-only misspellings and collecting additional Neutral/None borderline examples with clear annotation guidelines would tighten the decision boundary between neutral statements and mild positive/negative opinions.
