
import logging
import os
from datetime import datetime, timedelta

import numpy as np
import random

# ── Reproducibility ────────────────────────────────────────────────────────────
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)

# ── Year constraints ───────────────────────────────────────────────────────────
MIN_YEAR = 2009
MAX_YEAR = 2025
HOLDOUT_YEAR = 2025
EPSILON  = 1e-3

# ── IDSP source ────────────────────────────────────────────────────────────────
BASE_URL = (
    "https://idsp.mohfw.gov.in/index4.php"
    "?lang=1&level=0&linkid=406&lid=3689"
)

# ── Directory structure ────────────────────────────────────────────────────────
PROJECT_ROOT   = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
DATA_DIR       = os.path.join(PROJECT_ROOT, "data")
RAW_DIR        = os.path.join(DATA_DIR, "raw")
EXTRACTED_DIR  = os.path.join(DATA_DIR, "extracted")
CLEANED_DIR    = os.path.join(DATA_DIR, "cleaned")
PROCESSED_DIR  = os.path.join(DATA_DIR, "processed")
MODELS_DIR     = os.path.join(PROJECT_ROOT, "models")
LOGS_DIR       = os.path.join(PROJECT_ROOT, "logs")

# ── File paths ─────────────────────────────────────────────────────────────────
RAW_EXTRACTED_PATH   = os.path.join(EXTRACTED_DIR, "raw_extracted.csv")
DOWNLOAD_LOG_PATH    = os.path.join(EXTRACTED_DIR, "extraction_log.json")
CLEAN_CSV_PATH       = os.path.join(CLEANED_DIR,   "idsp_clean.csv")
DISEASE_MAPPING_PATH = os.path.join(CLEANED_DIR,   "disease_mapping.json")
FEATURES_PATH        = os.path.join(PROCESSED_DIR, "features.csv")

# ── Model paths ────────────────────────────────────────────────────────────────
XGB_MODEL_PATH      = os.path.join(MODELS_DIR, "xgb_bundle.pkl")
LSTM_MODEL_PATH     = os.path.join(MODELS_DIR, "lstm_bundle.pth")
GRU_MODEL_PATH      = os.path.join(MODELS_DIR, "gru_bundle.pth")
MODEL_METADATA_PATH = os.path.join(MODELS_DIR, "model_metadata.json")



def ensure_dirs() -> None:
    """Create all required project directories."""
    dirs = [
        DATA_DIR, RAW_DIR, EXTRACTED_DIR, CLEANED_DIR, PROCESSED_DIR,
        MODELS_DIR, LOGS_DIR,
    ]
    dirs += [os.path.join(RAW_DIR, str(y)) for y in range(MIN_YEAR, MAX_YEAR + 1)]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


ensure_dirs()


def assert_valid_year(year: int) -> None:
    assert year <= MAX_YEAR, f"Year {year} exceeds maximum allowed year ({MAX_YEAR})"
    assert year >= MIN_YEAR, f"Year {year} is below minimum allowed year ({MIN_YEAR})"


def get_logger(name: str, log_file: str) -> logging.Logger:
    """Create a logger writing to logs/<log_file>."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    fh = logging.FileHandler(os.path.join(LOGS_DIR, log_file), encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def iso_week_start(year: int, week: int) -> datetime:
    """Return Monday of the given ISO year/week (safe fallback)."""
    try:
        return datetime.fromisocalendar(year, week, 1)
    except ValueError:
        return datetime(year, 1, 1) + timedelta(weeks=max(0, week - 1))
