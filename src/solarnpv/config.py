"""Project-wide configuration: paths, seed, analysis window and credentials.

Every module imports from here, so there is exactly one place that decides where
data lives and which random seed is used.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

# joblib/loky cannot count physical cores on some Windows setups and prints a long warning
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"              # API responses (cache) - git-ignored
INTERIM_DIR = DATA_DIR / "interim"      # parsed tables - git-ignored
PROCESSED_DIR = DATA_DIR / "processed"  # model outputs used by the app/README
REFERENCE_DIR = DATA_DIR / "reference"  # small, versioned reference data (assumptions, geo)
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

for _d in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, REFERENCE_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# One seed for CV splits, LightGBM, background samples and Monte Carlo.
SEED = 20240601


def set_global_seed(seed: int = SEED) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


TIMEZONE = "Europe/Madrid"
# Historical window for prices/drivers (REE spot data checked available from 2019).
HIST_START_YEAR = 2019
HIST_END_YEAR = 2025          # last full calendar year
PROJECTION_YEARS = list(range(2027, 2032))  # 3-5 year horizon for price projections
PROJECT_START_YEAR = 2027     # first operating year of a plant decided today

load_dotenv(PROJECT_ROOT / ".env")


def esios_token() -> str | None:
    """Optional ESIOS token (only needed for the official surplus-compensation price)."""
    tok = os.getenv("ESIOS_API_KEY", "").strip()
    return tok or None
