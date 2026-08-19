from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Mapping, Optional

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from ticket_classifier.config import (
    CATEGORIES,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MARGIN_THRESHOLD,
    MAX_MESSAGE_CHARS,
    MODEL_PATH,
)
from ticket_classifier.fallback import LlmFn, classify_with_llm, is_low_confidence


class MessageValidationError(ValueError):
    pass


@dataclass
class Prediction:
    category: str
    confidence: float
    source: str
    probabilities: Dict[str, float] = field(default_factory=dict)

    def __str__(self) -> str:
        return self.category


def validate_message(text: str) -> str:
    if text is None or not str(text).strip():
        raise MessageValidationError("Message must be a non-empty string")
    message = str(text).strip()
    if len(message) > MAX_MESSAGE_CHARS:
        raise MessageValidationError(
            "Message exceeds {} characters".format(MAX_MESSAGE_CHARS)
        )
    return message


def load_model(path: Path = MODEL_PATH) -> Pipeline:
    if not path.exists():
        raise FileNotFoundError(
            "Trained model not found at {}. Run: python -m ticket_classifier.train".format(
                path
            )
        )
    return joblib.load(path)


def _probabilities(pipeline: Pipeline, message: str) -> Dict[str, float]:
    clf = pipeline.named_steps["clf"]
    if not hasattr(clf, "predict_proba"):
        label = pipeline.predict([message])[0]
        return {category: (1.0 if category == label else 0.0) for category in CATEGORIES}
    raw = pipeline.predict_proba([message])[0]
    classes = list(clf.classes_)
    return {str(cls): float(prob) for cls, prob in zip(classes, raw)}


def _margin(probs: Mapping[str, float]) -> float:
    ordered = sorted(probs.values(), reverse=True)
    if len(ordered) < 2:
        return 1.0
    return float(ordered[0] - ordered[1])


def predict(
    text: str,
    model: Optional[Pipeline] = None,
    use_llm_fallback: bool = False,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
    llm_fn: Optional[LlmFn] = None,
) -> Prediction:
    """Classify a support message. Example: predict('I was charged twice') -> Billing."""
    message = validate_message(text)
    pipeline = model if model is not None else load_model()
    probs = _probabilities(pipeline, message)
    category = max(probs, key=probs.get)
    confidence = float(probs[category])
    margin = _margin(probs)

    if not is_low_confidence(
        confidence, margin, confidence_threshold, margin_threshold
    ):
        return Prediction(category, confidence, "ml", probs)

    if use_llm_fallback:
        caller = llm_fn if llm_fn is not None else classify_with_llm
        try:
            llm_category = caller(message)
            if llm_category in CATEGORIES:
                return Prediction(llm_category, confidence, "llm", probs)
        except Exception:
            pass

    return Prediction(category, confidence, "ml_low_confidence", probs)


def explain(text: str, model: Optional[Pipeline] = None, top_k: int = 8) -> Dict[str, float]:
    """Return the highest-weighted n-grams for the predicted class (LR only)."""
    message = validate_message(text)
    pipeline = model if model is not None else load_model()
    clf = pipeline.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return {}
    transformed = pipeline[:-1].transform([message])
    predicted = pipeline.predict([message])[0]
    class_index = list(clf.classes_).index(predicted)
    feature_names = np.array(pipeline.named_steps["tfidf"].get_feature_names_out())
    weights = transformed.toarray()[0] * clf.coef_[class_index]
    top_idx = np.argsort(weights)[::-1][:top_k]
    return {
        feature_names[i]: float(weights[i])
        for i in top_idx
        if weights[i] > 0
    }
