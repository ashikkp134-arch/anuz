from pathlib import Path

import pytest

from ticket_classifier.data import load_tickets

ROOT = Path(__file__).resolve().parents[1]
FULL_DATA = ROOT / "data" / "tickets.csv"
MINI_DATA = Path(__file__).parent / "fixtures" / "mini_tickets.csv"


def test_full_dataset_has_at_least_100_rows_and_five_classes():
    texts, labels = load_tickets(FULL_DATA)
    assert len(texts) >= 100
    counts = labels.value_counts()
    for category in ("Billing", "Technical", "Account", "Delivery", "General"):
        assert counts[category] >= 18


def test_mini_dataset_loads():
    texts, labels = load_tickets(MINI_DATA)
    assert len(texts) == 25
    assert set(labels) == {"Billing", "Technical", "Account", "Delivery", "General"}


def test_unknown_label_is_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("text,label\nhello,Unknown\n")
    with pytest.raises(ValueError, match="Unknown labels"):
        load_tickets(path)
