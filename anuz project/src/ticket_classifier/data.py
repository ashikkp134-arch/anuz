from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd

from ticket_classifier.config import CATEGORIES, DATA_PATH


def load_tickets(path: Path = DATA_PATH) -> Tuple[pd.Series, pd.Series]:
    if not path.exists():
        raise FileNotFoundError("Ticket dataset not found: {}".format(path))
    frame = pd.read_csv(path)
    if list(frame.columns)[:2] != ["text", "label"]:
        raise ValueError("Dataset must have columns: text,label")
    frame["text"] = frame["text"].astype(str).str.strip()
    frame["label"] = frame["label"].astype(str).str.strip()
    unknown = sorted(set(frame["label"]) - set(CATEGORIES))
    if unknown:
        raise ValueError("Unknown labels: {}".format(unknown))
    empty = frame["text"].eq("")
    if empty.any():
        raise ValueError("Dataset contains empty messages")
    return frame["text"], frame["label"]
