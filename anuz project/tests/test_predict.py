from pathlib import Path

import pytest

from ticket_classifier.data import load_tickets
from ticket_classifier.models import build_logistic_pipeline
from ticket_classifier.predict import MessageValidationError, explain, predict

MINI_DATA = Path(__file__).parent / "fixtures" / "mini_tickets.csv"


@pytest.fixture(scope="module")
def mini_model():
    texts, labels = load_tickets(MINI_DATA)
    pipeline = build_logistic_pipeline()
    pipeline.fit(texts, labels)
    return pipeline


def test_predict_rejects_empty_message(mini_model):
    with pytest.raises(MessageValidationError):
        predict("   ", model=mini_model)


def test_predict_rejects_none(mini_model):
    with pytest.raises(MessageValidationError):
        predict(None, model=mini_model)


def test_predict_rejects_overlong_message(mini_model):
    with pytest.raises(MessageValidationError):
        predict("x" * 4001, model=mini_model)


def test_predict_charged_twice_is_billing(mini_model):
    result = predict("I was charged twice", model=mini_model)
    assert str(result) == "Billing"
    assert result.category == "Billing"
    assert result.source in {"ml", "ml_low_confidence"}
    assert 0.0 <= result.confidence <= 1.0
    assert result.probabilities["Billing"] >= result.probabilities["Technical"]


def test_predict_password_reset_is_account(mini_model):
    result = predict("I cannot reset my password", model=mini_model)
    assert result.category == "Account"


def test_predict_pdf_crash_is_technical(mini_model):
    result = predict("My application keeps crashing when I upload a PDF", model=mini_model)
    assert result.category == "Technical"


def test_llm_fallback_used_when_confidence_is_forced_low(mini_model):
    result = predict(
        "I was charged twice",
        model=mini_model,
        use_llm_fallback=True,
        confidence_threshold=1.0,
        margin_threshold=1.0,
        llm_fn=lambda _text: "Billing",
    )
    assert result.source == "llm"
    assert result.category == "Billing"


def test_llm_failure_keeps_ml_label(mini_model):
    def boom(_text):
        raise RuntimeError("offline")

    result = predict(
        "I was charged twice",
        model=mini_model,
        use_llm_fallback=True,
        confidence_threshold=1.0,
        llm_fn=boom,
    )
    assert result.category == "Billing"
    assert result.source == "ml_low_confidence"


def test_explain_returns_positive_weights_for_billing(mini_model):
    features = explain("I was charged twice for my subscription", model=mini_model)
    assert features
    joined = " ".join(features)
    assert "charg" in joined or "subscript" in joined or "twice" in joined
