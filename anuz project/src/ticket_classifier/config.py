from __future__ import annotations

from pathlib import Path

CATEGORIES = ("Billing", "Technical", "Account", "Delivery", "General")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "tickets.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "classifier.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"

MAX_MESSAGE_CHARS = 4000
DEFAULT_CONFIDENCE_THRESHOLD = 0.50
DEFAULT_MARGIN_THRESHOLD = 0.12
TEST_SIZE = 0.20
RANDOM_STATE = 42
