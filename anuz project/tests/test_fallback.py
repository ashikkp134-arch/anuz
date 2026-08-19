from ticket_classifier.fallback import is_low_confidence


def test_low_confidence_when_max_proba_below_threshold():
    assert is_low_confidence(0.40, 0.30, 0.50, 0.12) is True


def test_low_confidence_when_margin_is_thin():
    assert is_low_confidence(0.80, 0.05, 0.50, 0.12) is True


def test_confident_when_both_gates_pass():
    assert is_low_confidence(0.80, 0.40, 0.50, 0.12) is False
