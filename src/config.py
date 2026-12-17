"""Project configuration and market convention constants."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
RATES_CACHE_PATH = PROCESSED_DATA_DIR / "fred_rates_cache.csv"
SAMPLE_RESULTS_PATH = OUTPUTS_DIR / "sample_results.csv"

TREASURY_SERIES = [
    "DGS1MO",
    "DGS3MO",
    "DGS6MO",
    "DGS1",
    "DGS2",
    "DGS3",
    "DGS5",
    "DGS7",
    "DGS10",
    "DGS20",
    "DGS30",
]

RATE_SERIES = TREASURY_SERIES + ["SOFR"]

MATURITY_MAP = {
    "DGS1MO": 1.0 / 12.0,
    "DGS3MO": 0.25,
    "DGS6MO": 0.5,
    "DGS1": 1.0,
    "DGS2": 2.0,
    "DGS3": 3.0,
    "DGS5": 5.0,
    "DGS7": 7.0,
    "DGS10": 10.0,
    "DGS20": 20.0,
    "DGS30": 30.0,
}

CURVE_SERIES = list(MATURITY_MAP.keys())

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
DEFAULT_START_DATE = "2020-01-01"


def ensure_directories() -> None:
    """Create project data/output directories if they do not exist."""

    for path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, OUTPUTS_DIR, PLOTS_DIR]:
        path.mkdir(parents=True, exist_ok=True)

