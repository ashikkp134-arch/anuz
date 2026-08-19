from ticket_classifier.preprocess import clean_text, clean_texts


def test_clean_text_lowercases():
    assert clean_text("I Was Charged TWICE") == "i was charged twice"


def test_clean_text_replaces_urls_and_emails():
    text = "See https://help.example.com or mail me@example.com please"
    cleaned = clean_text(text)
    assert "https://" not in cleaned
    assert "me@example.com" not in cleaned
    assert "url" in cleaned
    assert "email" in cleaned


def test_clean_text_collapses_whitespace():
    assert clean_text("  charged   twice \n today ") == "charged twice today"


def test_clean_text_keeps_digits_and_currency_words():
    assert "49.99" in clean_text("duplicate charge of $49.99") or "49" in clean_text(
        "duplicate charge of $49.99"
    )


def test_clean_text_none_and_empty():
    assert clean_text(None) == ""
    assert clean_text("   ") == ""


def test_clean_texts_maps_a_list():
    assert clean_texts(["Hello", "WORLD"]) == ["hello", "world"]
