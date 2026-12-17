"""Market-data loading, cleaning, caching, and deterministic fallback generation."""

from __future__ import annotations

from datetime import date
from io import StringIO

import numpy as np
import pandas as pd
import requests

from .config import FRED_CSV_URL, RATE_SERIES, RATES_CACHE_PATH, ensure_directories


def _clean_rates(raw: pd.DataFrame, series_ids: list[str]) -> pd.DataFrame:
    """Clean FRED-style percentage data and convert to decimal rates."""

    if raw.empty:
        raise ValueError("No rate data returned.")
    df = raw.copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df.sort_index()
    for series in series_ids:
        if series not in df.columns:
            df[series] = np.nan
    df = df[series_ids].replace(".", np.nan).apply(pd.to_numeric, errors="coerce")
    df = df.ffill().bfill()
    if df.isna().any().any():
        raise ValueError("Rate data still contains missing values after cleaning.")
    return df / 100.0


def fetch_fred_series(
    series_ids: list[str],
    start_date: str | date,
    end_date: str | date,
    timeout: int = 60,
) -> pd.DataFrame:
    """Fetch public FRED graph CSV series without requiring an API key.

    The FRED graph endpoint returns percentage yields for Treasury and SOFR
    series. Values are cleaned, aligned by date, forward/back filled, then
    converted to decimal rates.
    """

    response = requests.get(
        FRED_CSV_URL,
        params={"id": ",".join(series_ids), "cosd": str(start_date), "coed": str(end_date)},
        timeout=timeout,
    )
    response.raise_for_status()
    combined = pd.read_csv(StringIO(response.text))
    date_col = "observation_date" if "observation_date" in combined.columns else "DATE"
    missing = [c for c in [date_col, *series_ids] if c not in combined.columns]
    if missing:
        raise ValueError(f"Unexpected FRED response, missing columns: {missing}")
    combined[date_col] = pd.to_datetime(combined[date_col])
    combined = combined.set_index(date_col)[series_ids].sort_index()
    combined = combined.loc[
        (combined.index >= pd.Timestamp(start_date)) & (combined.index <= pd.Timestamp(end_date))
    ]
    return _clean_rates(combined, series_ids)


def generate_sample_rates(
    start_date: str | date = "2020-01-01",
    end_date: str | date | None = None,
    series_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Generate deterministic Treasury/SOFR-like rates when network data is unavailable."""

    series = series_ids or RATE_SERIES
    end = pd.Timestamp(end_date or pd.Timestamp.today()).normalize()
    dates = pd.date_range(pd.Timestamp(start_date), end, freq="B")
    if len(dates) == 0:
        dates = pd.date_range(pd.Timestamp(start_date), periods=1, freq="B")

    t = np.linspace(0.0, 1.0, len(dates))
    hiking_cycle = 0.004 + 0.045 / (1 + np.exp(-12 * (t - 0.58)))
    recession_dip = -0.010 * np.exp(-((t - 0.18) / 0.14) ** 2)
    cyclical = 0.0025 * np.sin(2 * np.pi * t * 2.2)
    short_base = np.clip(hiking_cycle + recession_dip + cyclical, 0.0005, 0.065)

    tenor_years = {
        "DGS1MO": 1 / 12,
        "DGS3MO": 0.25,
        "DGS6MO": 0.5,
        "DGS1": 1,
        "DGS2": 2,
        "DGS3": 3,
        "DGS5": 5,
        "DGS7": 7,
        "DGS10": 10,
        "DGS20": 20,
        "DGS30": 30,
    }

    data: dict[str, np.ndarray] = {}
    for sid in series:
        if sid == "SOFR":
            data[sid] = np.clip(short_base - 0.0008 + 0.0005 * np.sin(12 * np.pi * t), 0.0001, None)
            continue
        tenor = tenor_years.get(sid, 5.0)
        term_premium = 0.002 + 0.010 * (1 - np.exp(-tenor / 8.0))
        inversion = -0.017 * np.exp(-((t - 0.78) / 0.22) ** 2) * (tenor / (tenor + 2.0))
        long_anchor = 0.010 * (1 - np.exp(-tenor / 4.0))
        data[sid] = np.clip(short_base + term_premium + long_anchor + inversion, 0.0005, 0.075)

    df = pd.DataFrame(data, index=dates)
    return df[series]


def _cache_covers_range(cache: pd.DataFrame, start_date: pd.Timestamp, end_date: pd.Timestamp) -> bool:
    if cache.empty:
        return False
    return cache.index.min() <= start_date and cache.index.max() >= end_date


def load_or_fetch_rates(
    start_date: str | date,
    end_date: str | date,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load cleaned rates from cache or FRED, falling back to generated data.

    ``attrs["source"]`` of the result is "FRED" or "sample". Sample data is never cached.
    """

    ensure_directories()
    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()
    if end < start:
        raise ValueError("end_date must be on or after start_date.")

    if RATES_CACHE_PATH.exists() and not force_refresh:
        try:
            cached = pd.read_csv(RATES_CACHE_PATH, parse_dates=["date"]).set_index("date")
            cached.index = cached.index.normalize()
            cached = cached.sort_index()
            if _cache_covers_range(cached, start, end) and set(RATE_SERIES).issubset(cached.columns):
                cached = cached.loc[start:end, RATE_SERIES]
                cached.attrs["source"] = "FRED"
                return cached
        except Exception:
            pass

    source = "FRED"
    try:
        rates = fetch_fred_series(RATE_SERIES, start, end)
    except Exception:
        source = "sample"
        rates = generate_sample_rates(start, end, RATE_SERIES)

    rates = _clean_rates(rates * 100.0, RATE_SERIES) if rates.max().max() < 1.0 else _clean_rates(rates, RATE_SERIES)
    rates.index.name = "date"
    if source == "FRED":
        rates.reset_index().to_csv(RATES_CACHE_PATH, index=False)
    rates = rates.loc[start:end, RATE_SERIES]
    rates.attrs["source"] = source
    return rates

