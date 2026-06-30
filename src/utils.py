"""General date and numerical helpers used across the project."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Iterable

import numpy as np
import pandas as pd


def to_timestamp(value: str | date | datetime | pd.Timestamp) -> pd.Timestamp:
    """Convert common date representations to a normalized pandas Timestamp."""

    return pd.Timestamp(value).normalize()


def year_fraction(
    start: str | date | datetime | pd.Timestamp,
    end: str | date | datetime | pd.Timestamp,
    convention: str = "ACT/365",
) -> float:
    """Return a simple year fraction between two dates."""

    start_ts = to_timestamp(start)
    end_ts = to_timestamp(end)
    days = (end_ts - start_ts).days
    conv = convention.upper()
    if conv in {"30/360", "30E/360"}:
        d1 = min(start_ts.day, 30)
        d2 = min(end_ts.day, 30)
        return (
            (end_ts.year - start_ts.year) * 360
            + (end_ts.month - start_ts.month) * 30
            + (d2 - d1)
        ) / 360.0
    return days / 365.0


def frequency_to_months(frequency: int | str) -> int:
    """Map coupon frequency to months between payments."""

    if isinstance(frequency, str):
        label = frequency.lower()
        aliases = {
            "annual": 12,
            "1": 12,
            "semiannual": 6,
            "semi-annual": 6,
            "2": 6,
            "quarterly": 3,
            "4": 3,
            "monthly": 1,
            "12": 1,
        }
        if label not in aliases:
            raise ValueError(f"Unsupported frequency: {frequency}")
        return aliases[label]
    if frequency <= 0:
        raise ValueError("Coupon frequency must be positive.")
    return int(round(12 / frequency))


def frequency_to_periods_per_year(frequency: int | str) -> int:
    """Return number of coupon periods per year."""

    months = frequency_to_months(frequency)
    return int(round(12 / months))


def generate_schedule(
    start_date: str | date | datetime | pd.Timestamp,
    maturity_date: str | date | datetime | pd.Timestamp,
    frequency: int | str = 2,
) -> list[pd.Timestamp]:
    """Generate forward coupon dates from start date to maturity date."""

    start = to_timestamp(start_date)
    maturity = to_timestamp(maturity_date)
    if maturity <= start:
        raise ValueError("Maturity date must be after start date.")

    months = frequency_to_months(frequency)
    dates: list[pd.Timestamp] = []
    current = start
    while current < maturity:
        current = current + pd.DateOffset(months=months)
        if current > maturity:
            current = maturity
        dates.append(current.normalize())
    return dates


def remaining_cashflow_dates(
    issue_date: str | date | datetime | pd.Timestamp,
    maturity_date: str | date | datetime | pd.Timestamp,
    valuation_date: str | date | datetime | pd.Timestamp,
    frequency: int | str = 2,
) -> list[pd.Timestamp]:
    """Return coupon dates strictly after valuation date."""

    valuation = to_timestamp(valuation_date)
    return [d for d in generate_schedule(issue_date, maturity_date, frequency) if d > valuation]


def bracketed_root(
    fn,
    low: float = -0.05,
    high: float = 0.25,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> float:
    """Robust bisection root finder for monotonic pricing functions."""

    f_low = fn(low)
    f_high = fn(high)
    expand = 0
    while f_low * f_high > 0 and expand < 20:
        low -= 0.05
        high += 0.10
        f_low = fn(low)
        f_high = fn(high)
        expand += 1
    if f_low * f_high > 0:
        raise ValueError("Could not bracket root.")

    for _ in range(max_iter):
        mid = (low + high) / 2.0
        f_mid = fn(mid)
        if abs(f_mid) < tol or abs(high - low) < tol:
            return mid
        if f_low * f_mid <= 0:
            high = mid
            f_high = f_mid
        else:
            low = mid
            f_low = f_mid
    return (low + high) / 2.0


def finite_or_zero(value: float) -> float:
    """Return a finite float, using zero for NaN/inf values."""

    value = float(value)
    return value if np.isfinite(value) else 0.0


@dataclass(frozen=True)
class RateShock:
    """Named rate-shock scenario in basis points."""

    name: str
    description: str
    shock_type: str
    shock_bps: float


def format_bps(rate: float) -> float:
    """Convert decimal rate/spread to basis points."""

    return float(rate) * 10_000.0

