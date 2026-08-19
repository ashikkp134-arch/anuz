from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from ticket_classifier.config import (
    CATEGORIES,
    DATA_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
)
from ticket_classifier.data import load_tickets
from ticket_classifier.models import (
    build_linear_svc_pipeline,
    build_logistic_pipeline,
    build_naive_bayes_pipeline,
)


def _metrics(y_true, y_pred) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def evaluate_split(pipeline, x_train, y_train, x_test, y_test) -> Dict:
    min_class = int(y_train.value_counts().min())
    n_splits = min(5, min_class)
    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
        cv_f1 = cross_val_score(pipeline, x_train, y_train, cv=cv, scoring="f1_macro")
    else:
        cv_f1 = np.array([np.nan])
    pipeline.fit(x_train, y_train)
    y_pred = pipeline.predict(x_test)
    report = classification_report(
        y_test, y_pred, labels=list(CATEGORIES), zero_division=0, output_dict=True
    )
    matrix = confusion_matrix(y_test, y_pred, labels=list(CATEGORIES))
    return {
        "cv_f1_macro_mean": None if np.isnan(cv_f1).all() else float(np.nanmean(cv_f1)),
        "cv_f1_macro_std": None if np.isnan(cv_f1).all() else float(np.nanstd(cv_f1)),
        "test": _metrics(y_test, y_pred),
        "per_class": {
            label: {
                "precision": report[label]["precision"],
                "recall": report[label]["recall"],
                "f1": report[label]["f1-score"],
                "support": report[label]["support"],
            }
            for label in CATEGORIES
        },
        "confusion_matrix": matrix.tolist(),
        "predictions": list(y_pred),
    }


def train_and_evaluate(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    reports_dir: Path = REPORTS_DIR,
) -> Dict:
    texts, labels = load_tickets(data_path)
    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    candidates = {
        "logistic_regression": build_logistic_pipeline(),
        "multinomial_nb": build_naive_bayes_pipeline(),
        "linear_svc": build_linear_svc_pipeline(),
    }
    bakeoff = {}
    for name, pipeline in candidates.items():
        bakeoff[name] = evaluate_split(pipeline, x_train, y_train, x_test, y_test)

    # Hold-out metrics stay honest. Ship a model refit on all labeled rows.
    production = build_logistic_pipeline()
    production.fit(texts, labels)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(production, model_path)

    full_cv = {}
    n_splits = min(5, int(labels.value_counts().min()))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    for name, builder in (
        ("logistic_regression", build_logistic_pipeline),
        ("multinomial_nb", build_naive_bayes_pipeline),
        ("linear_svc", build_linear_svc_pipeline),
    ):
        scores = {
            "f1_macro": cross_val_score(builder(), texts, labels, cv=cv, scoring="f1_macro"),
            "accuracy": cross_val_score(builder(), texts, labels, cv=cv, scoring="accuracy"),
        }
        full_cv[name] = {
            "f1_macro_mean": float(scores["f1_macro"].mean()),
            "f1_macro_std": float(scores["f1_macro"].std()),
            "accuracy_mean": float(scores["accuracy"].mean()),
            "accuracy_std": float(scores["accuracy"].std()),
        }

    reports_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "n_samples": int(len(texts)),
        "class_counts": labels.value_counts().reindex(CATEGORIES).fillna(0).astype(int).to_dict(),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "production_model": "logistic_regression",
        "production_fit": "all_labeled_data",
        "full_data_cv": full_cv,
        "bakeoff": {
            name: {
                "cv_f1_macro_mean": result["cv_f1_macro_mean"],
                "cv_f1_macro_std": result["cv_f1_macro_std"],
                "test": result["test"],
                "per_class": result["per_class"],
                "confusion_matrix": result["confusion_matrix"],
            }
            for name, result in bakeoff.items()
        },
    }
    (reports_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    _write_text_report(reports_dir / "classification_report.txt", summary, y_test)
    _write_errors(
        reports_dir / "test_errors.csv",
        x_test,
        y_test,
        bakeoff["logistic_regression"]["predictions"],
    )
    return summary


def _write_text_report(path: Path, summary: Dict, y_test) -> None:
    lines: List[str] = []
    lines.append("Customer Support Ticket Classifier — Evaluation")
    lines.append("Production model: Logistic Regression (TF-IDF unigram+bigram)")
    lines.append("")
    if "full_data_cv" in summary:
        lines.append("5-fold stratified CV on all labeled data (more stable than one split)")
        lines.append(
            "{:<22} {:>12} {:>10}".format("model", "acc mean±std", "f1 mean±std")
        )
        for name, result in summary["full_data_cv"].items():
            lines.append(
                "{:<22} {:>5.3f}±{:<5.3f} {:>5.3f}±{:<5.3f}".format(
                    name,
                    result["accuracy_mean"],
                    result["accuracy_std"],
                    result["f1_macro_mean"],
                    result["f1_macro_std"],
                )
            )
        lines.append("")
    lines.append("Bake-off (held-out test, stratified 80/20; n_test is small — treat as noisy)")
    lines.append(
        "{:<22} {:>9} {:>10} {:>8} {:>8}".format(
            "model", "accuracy", "precision", "recall", "f1"
        )
    )
    for name, result in summary["bakeoff"].items():
        test = result["test"]
        lines.append(
            "{:<22} {:>9.3f} {:>10.3f} {:>8.3f} {:>8.3f}".format(
                name,
                test["accuracy"],
                test["precision_macro"],
                test["recall_macro"],
                test["f1_macro"],
            )
        )
    lr = summary["bakeoff"]["logistic_regression"]
    lines.append("")
    lines.append("Logistic Regression per-class (test)")
    for label in CATEGORIES:
        row = lr["per_class"][label]
        lines.append(
            "  {:<12} P={:.3f} R={:.3f} F1={:.3f} n={}".format(
                label, row["precision"], row["recall"], row["f1"], int(row["support"])
            )
        )
    labels = list(CATEGORIES)
    matrix = np.array(lr["confusion_matrix"])
    lines.append("")
    lines.append("Confusion matrix rows=true, cols=pred: {}".format(labels))
    for i, label in enumerate(labels):
        lines.append("  {:<12} {}".format(label, matrix[i].tolist()))
    path.write_text("\n".join(lines) + "\n")


def _write_errors(path: Path, x_test, y_test, y_pred) -> None:
    frame = pd.DataFrame({"text": list(x_test), "true": list(y_test), "pred": list(y_pred)})
    errors = frame.loc[frame["true"] != frame["pred"]]
    errors.to_csv(path, index=False)


def main() -> None:
    summary = train_and_evaluate()
    report = (REPORTS_DIR / "classification_report.txt").read_text()
    print(report)
    print("Saved model to", MODEL_PATH)
    print("Saved metrics to", REPORTS_DIR / "metrics.json")
    _ = summary


if __name__ == "__main__":
    main()
