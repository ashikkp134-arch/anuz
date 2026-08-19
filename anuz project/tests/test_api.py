from pathlib import Path

from fastapi.testclient import TestClient

from ticket_classifier.api import create_app
from ticket_classifier.data import load_tickets
from ticket_classifier.models import build_logistic_pipeline

MINI_DATA = Path(__file__).parent / "fixtures" / "mini_tickets.csv"


def _client():
    texts, labels = load_tickets(MINI_DATA)
    model = build_logistic_pipeline()
    model.fit(texts, labels)
    return TestClient(create_app(model))


def test_health_ok():
    response = _client().get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_endpoint_returns_billing():
    response = _client().post("/predict", json={"message": "I was charged twice"})
    assert response.status_code == 200
    body = response.json()
    assert body["category"] == "Billing"
    assert "confidence" in body
    assert "probabilities" in body


def test_predict_endpoint_rejects_empty_message():
    response = _client().post("/predict", json={"message": ""})
    assert response.status_code == 422
