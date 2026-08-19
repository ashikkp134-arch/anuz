from pathlib import Path

from ticket_classifier.data import load_tickets
from ticket_classifier.models import build_logistic_pipeline
from ticket_classifier.predict import predict

FULL_DATA = Path(__file__).resolve().parents[1] / "data" / "tickets.csv"


def test_required_examples_from_brief():
    texts, labels = load_tickets(FULL_DATA)
    model = build_logistic_pipeline()
    model.fit(texts, labels)
    assert predict("I was charged twice for my subscription", model=model).category == "Billing"
    assert predict("I cannot reset my password", model=model).category == "Account"
    assert (
        predict(
            "My application keeps crashing when I upload a PDF",
            model=model,
        ).category
        == "Technical"
    )
    assert predict("I was charged twice", model=model).category == "Billing"
