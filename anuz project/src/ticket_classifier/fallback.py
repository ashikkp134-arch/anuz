from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Callable, Optional

from ticket_classifier.config import CATEGORIES

LlmFn = Callable[[str], str]


def is_low_confidence(
    max_proba: float,
    margin: float,
    confidence_threshold: float,
    margin_threshold: float,
) -> bool:
    return max_proba < confidence_threshold or margin < margin_threshold


def classify_with_llm(
    message: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: int = 20,
) -> str:
    key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    model_name = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
    endpoint = "{}/chat/completions".format(url)
    payload = {
        "model": model_name,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Classify the customer support message into exactly one category: "
                    + ", ".join(CATEGORIES)
                    + ". Reply with only the category name."
                ),
            },
            {"role": "user", "content": message},
        ],
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer {}".format(key),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, ValueError, TimeoutError) as exc:
        raise RuntimeError("LLM request failed: {}".format(exc)) from exc
    try:
        content = body["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, AttributeError, TypeError) as exc:
        raise RuntimeError("Unexpected LLM response") from exc
    for category in CATEGORIES:
        if category.lower() in content.lower():
            return category
    raise RuntimeError("LLM returned an unknown category: {}".format(content))
