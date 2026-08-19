# Ticket Classifier Implementation Plan

> **For Claude:** Execute in this session (tightly coupled train/eval path). TDD per module.

**Goal:** Ship a small, defensible support-ticket classifier with `predict()`, FastAPI, metrics, and optional LLM fallback.

**Architecture:** sklearn Pipeline (clean → TF-IDF → Logistic Regression). Bake-off vs Naive Bayes and Linear SVM. Confidence + margin gate for optional LLM.

**Tech Stack:** Python 3.8, scikit-learn 1.3.2, FastAPI, pytest, ruff.

---

### Task 1: Bootstrap

**Files:** `.gitignore`, `pyproject.toml`, `requirements.txt`, `.env.example`, `pytest.ini`, `ruff.toml`, `.github/workflows/ci.yml`, `tests/test_sanity.py`

**Verify:** `python3 -m venv .venv && pip install -e ".[dev]"` then `pytest -q` passes a placeholder.

### Task 2: Preprocess (TDD)

**Files:** `tests/test_preprocess.py`, `src/ticket_classifier/preprocess.py`

Cover: lowercase, URL/email tokens, whitespace, empty/None.

### Task 3: Data + models + predict (TDD)

**Files:** `data/tickets.csv`, `tests/fixtures/mini_tickets.csv`, `src/ticket_classifier/{config,data,models,predict,fallback,train}.py`, matching tests.

`predict("I was charged twice")` on a model trained from the mini fixture (and later the full set) → Billing.

### Task 4: API (TDD)

**Files:** `src/ticket_classifier/api.py`, `tests/test_api.py`

POST `/predict` 200 / 422; GET `/health`.

### Task 5: Train, evaluate, document

Run `python -m ticket_classifier.train`. Write `README.md` with model critique and the Billing follow-up answer. Persist `models/classifier.joblib` and `reports/*`.
