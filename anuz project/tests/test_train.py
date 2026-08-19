from pathlib import Path

from ticket_classifier.train import train_and_evaluate

MINI_DATA = Path(__file__).parent / "fixtures" / "mini_tickets.csv"


def test_train_and_evaluate_writes_artifacts_and_bakeoff(tmp_path):
    model_path = tmp_path / "classifier.joblib"
    reports_dir = tmp_path / "reports"
    summary = train_and_evaluate(MINI_DATA, model_path, reports_dir)
    assert model_path.exists()
    assert (reports_dir / "metrics.json").exists()
    assert (reports_dir / "classification_report.txt").exists()
    assert summary["production_model"] == "logistic_regression"
    assert "full_data_cv" in summary
    assert set(summary["bakeoff"]) == {
        "logistic_regression",
        "multinomial_nb",
        "linear_svc",
    }
    for result in summary["bakeoff"].values():
        assert 0.0 <= result["test"]["accuracy"] <= 1.0
        assert "f1_macro" in result["test"]
