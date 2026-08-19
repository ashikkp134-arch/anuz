from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from ticket_classifier.preprocess import clean_texts


def _vectorizer() -> TfidfVectorizer:
    # No English stop-word list: "not" / "cannot" are signal in tickets.
    # min_df=1 because N is small; rare class-specific tokens still matter.
    return TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        max_df=0.9,
        max_features=5000,
        lowercase=False,
        strip_accents="unicode",
    )


def _cleaner() -> FunctionTransformer:
    return FunctionTransformer(clean_texts, validate=False)


def build_logistic_pipeline(C: float = 4.0) -> Pipeline:
    return Pipeline(
        [
            ("clean", _cleaner()),
            ("tfidf", _vectorizer()),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    class_weight="balanced",
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ]
    )


def build_naive_bayes_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("clean", _cleaner()),
            ("tfidf", _vectorizer()),
            ("clf", MultinomialNB()),
        ]
    )


def build_linear_svc_pipeline(C: float = 1.0) -> Pipeline:
    return Pipeline(
        [
            ("clean", _cleaner()),
            ("tfidf", _vectorizer()),
            (
                "clf",
                LinearSVC(
                    C=C,
                    class_weight="balanced",
                    dual=True,
                    max_iter=2000,
                    random_state=42,
                ),
            ),
        ]
    )
