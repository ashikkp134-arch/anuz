from ticket_classifier.config import CATEGORIES


def test_five_categories_are_defined():
    assert CATEGORIES == ("Billing", "Technical", "Account", "Delivery", "General")
