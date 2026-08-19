from __future__ import annotations

import re
from typing import Iterable, List

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
WS_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, replace URLs/emails, collapse whitespace. Keep digits and negation."""
    if text is None:
        return ""
    cleaned = str(text).lower()
    cleaned = URL_RE.sub(" url ", cleaned)
    cleaned = EMAIL_RE.sub(" email ", cleaned)
    return WS_RE.sub(" ", cleaned).strip()


def clean_texts(texts: Iterable[str]) -> List[str]:
    return [clean_text(text) for text in texts]
