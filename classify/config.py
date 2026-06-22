"""Shared settings."""
from pathlib import Path

RANDOM_SEED = 42

# Folder names double as class labels.
KNOWN_CLASSES = ["Balance Sheets", "Cash Flow", "Income Statement", "Notes"]
OTHERS_DIRNAME = "Others"
UNKNOWN_LABEL = "unknown"

DEFAULT_MODEL_PATH = Path("models/model.joblib")

WORD_NGRAMS = (1, 2)
CHAR_NGRAMS = (3, 5)
MIN_DF = 2

# Rejection rule (see model.py).
KNN_K = 5
REJECT_PERCENTILE = 2.5

USE_STRUCTURE = False
