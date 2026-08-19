# Customer Support Ticket Classifier — Design

**Date:** 2026-08-18  
**Approach:** A (approved) — TF-IDF + Logistic Regression, bake-off vs Naive Bayes and Linear SVM  
**Constraints:** Python 3.8.10, CPU-only, ~100 labeled examples, 5 classes

## Purpose

Classify a short customer support message into Billing, Technical, Account, Delivery, or General. Serve a `predict()` function and a small REST API. Optionally route low-confidence predictions to an LLM.

## Why this model

Support tickets are short and keyword-dense. With N ≈ 100, a linear model on TF-IDF is the statistically honest choice: few parameters relative to sample size, native probabilities for a confidence threshold, and readable coefficients for error analysis (the Billing follow-up). Transformers and embedding models add capacity we cannot regularize with this labeled set.

Production model is **always Logistic Regression**, even if Linear SVM edges a metric by ~1 point. SVM lacks native `predict_proba`; calibration would consume more of an already tiny dataset. Naive Bayes is the speed baseline, not the production model.

## Architecture

```
raw text
  -> validate length / emptiness
  -> clean_text (lowercase, URL/email tokens, whitespace)
  -> TfidfVectorizer (word unigrams+bigrams, sublinear_tf, no English stop list)
  -> LogisticRegression (class_weight=balanced)
  -> if max(proba) < threshold or (top1-top2) < margin:
        optional LLM fallback, else return ML label with source=ml_low_confidence
```

Single sklearn `Pipeline` so the vectorizer is fit only on training folds. Stratified 80/20 split plus 5-fold CV on train.

## Components

| Module | Responsibility |
|--------|----------------|
| `preprocess` | Deterministic text cleaning |
| `data` | Load CSV, label allowlist |
| `models` | Pipeline builders for LR / NB / LinearSVC |
| `train` | Split, bake-off, persist LR pipeline + metrics |
| `predict` | `predict(text) -> Prediction` |
| `fallback` | Optional OpenAI-compatible LLM call |
| `api` | FastAPI `POST /predict`, `GET /health` |

## Explicitly out of scope

Priority prediction, ticket reply generation, database, auth, Docker/AWS, transformer fine-tuning.

## References

- sklearn `Pipeline` + `TfidfVectorizer` (no test leakage)
- ticket-triage: confidence routing
- ksploitx/support-ticket-classifier: ML then LLM fallback
- Lin et al. 2023: linear TF-IDF remains a strong text baseline
