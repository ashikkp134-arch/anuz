# Ticket Classifier Specification

## Purpose

Accept a customer support message and return one of five categories with a confidence score and prediction source.

## Inputs

| Input | Type | Required | Constraints | Default |
|-------|------|----------|-------------|---------|
| message | string | yes | 1–4000 chars after strip | — |
| use_llm_fallback | bool | no | ignored if no API key | false |
| confidence_threshold | float | no | (0, 1) | 0.50 |

## Outputs

| Scenario | Output | Shape |
|----------|--------|-------|
| Success | category, confidence, source, probabilities | Prediction |
| Empty / too long | validation error | ValueError / HTTP 422 |
| Model missing | clear error | FileNotFoundError / HTTP 503 |
| LLM failure | ML label, source=`ml_low_confidence` | Prediction |

Categories (exact strings): `Billing`, `Technical`, `Account`, `Delivery`, `General`.

`source` is one of: `ml`, `llm`, `ml_low_confidence`.

## Behavior

### Standard path

1. Validate message.
2. Clean text.
3. Run the persisted sklearn pipeline.
4. If confident, return `source=ml`.
5. If not confident and fallback enabled with a key, call LLM; on success return `source=llm`.
6. Otherwise return the ML label with `source=ml_low_confidence`.

### Edge cases

| Case | Expected |
|------|----------|
| `""`, whitespace | validation error |
| 4001+ characters | validation error |
| URLs / emails in text | replaced with `url` / `email` tokens |
| Ambiguous two-class message | low margin triggers fallback path |
| LLM timeout / invalid JSON | keep ML prediction |

## Acceptance criteria

- Dataset has ≥100 labeled rows, all five classes, ≥18 examples each.
- Train/test split is stratified.
- Bake-off reports Accuracy, Precision, Recall, F1 for LR, MultinomialNB, LinearSVC.
- Production artifact is TF-IDF + Logistic Regression.
- `predict("I was charged twice")` returns `Billing`.
- `predict("I cannot reset my password")` returns `Account`.
- `predict("My application keeps crashing when I upload a PDF")` returns `Technical`.
- Empty input is rejected.
- Per-class metrics and a confusion matrix are written to `reports/`.

## Explicitly excluded

Auth, persistence, auto-replies, multi-label tickets, non-English models.
