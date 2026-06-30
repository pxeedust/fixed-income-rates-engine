"""Yield-curve construction and shock utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import CURVE_SERIES, MATURITY_MAP


@dataclass
class YieldCurveBuilder:
    """Treasury par-yield curve wrapper with simple zero/discount approximations.

    The project intentionally uses a transparent linear interpolation and
    continuously compounded zero-rate approximation so calculations are easy to
    audit in interviews. This is not a full Treasury bootstrap.
    """

    rates: pd.DataFrame
    valuation_date: str | pd.Timestamp
    curve_type: str = "Treasury par curve"
    override_rates: pd.Series | None = None

    def __post_init__(self) -> None:
        if self.override_rates is not None:
            row = self.override_rates.copy()
            row.index = row.index.astype(str)
            self._rate_row = row[CURVE_SERIES].astype(float)
            self.as_of_date = pd.Timestamp(self.valuation_date).normalize()
            return

        if self.rates.empty:
            raise ValueError("Rates DataFrame cannot be empty.")
        df = self.rates.copy()
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        df = df.sort_index()
        missing = [c for c in CURVE_SERIES if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required curve columns: {missing}")

        val_date = pd.Timestamp(self.valuation_date).normalize()
        eligible = df.loc[df.index <= val_date]
        if eligible.empty:
            chosen_date = df.index.min()
        else:
            chosen_date = eligible.index.max()
        self.as_of_date = chosen_date
        self._rate_row = df.loc[chosen_date, CURVE_SERIES].astype(float)

    @property
    def rate_row(self) -> pd.Series:
        """Curve rates as decimal yields keyed by FRED series ID."""

        return self._rate_row.copy()

    def get_curve_points(self) -> pd.DataFrame:
        """Return curve maturity/yield points sorted by maturity."""

        rows = [
            {"series": sid, "maturity": MATURITY_MAP[sid], "quoted_yield": float(self._rate_row[sid])}
            for sid in CURVE_SERIES
        ]
        return pd.DataFrame(rows).sort_values("maturity").reset_index(drop=True)

    def interpolate_rate(self, target_maturity: float) -> float:
        """Linearly interpolate a decimal rate for the requested maturity."""

        points = self.get_curve_points()
        maturity = max(float(target_maturity), 1e-8)
        return float(np.interp(maturity, points["maturity"], points["quoted_yield"]))

    def zero_rate(self, maturity: float) -> float:
        """Return interpolated zero-rate approximation."""

        return self.interpolate_rate(maturity)

    def discount_factor(self, maturity: float) -> float:
        """Return continuously compounded discount factor exp(-r*T)."""

        t = max(float(maturity), 0.0)
        if t == 0:
            return 1.0
        rate = self.zero_rate(t)
        return float(math.exp(-rate * t))

    def forward_rate(self, t1: float, t2: float) -> float:
        """Return simple continuously compounded forward rate from discount factors."""

        if t2 <= t1:
            raise ValueError("t2 must be greater than t1.")
        df1 = self.discount_factor(t1)
        df2 = self.discount_factor(t2)
        return float(-math.log(df2 / df1) / (t2 - t1))

    def build_curve_table(self) -> pd.DataFrame:
        """Return par-yield, zero-rate, and discount-factor table."""

        points = self.get_curve_points()
        points["par_yield"] = points["quoted_yield"]
        points["zero_rate"] = points["maturity"].map(self.zero_rate)
        points["discount_factor"] = points["maturity"].map(self.discount_factor)
        return points[["series", "maturity", "par_yield", "zero_rate", "discount_factor"]]

    def build_forward_table(self) -> pd.DataFrame:
        """Return forward rates between adjacent curve maturities."""

        maturities = self.get_curve_points()["maturity"].to_list()
        rows = []
        for start, end in zip(maturities[:-1], maturities[1:]):
            rows.append(
                {
                    "forward_start": start,
                    "forward_end": end,
                    "period_years": end - start,
                    "forward_rate": self.forward_rate(start, end),
                }
            )
        return pd.DataFrame(rows)

    def curve_slope_metrics(self) -> dict[str, float]:
        """Return common rates desk curve slope and curvature metrics."""

        r_3m = self.zero_rate(0.25)
        r_2y = self.zero_rate(2.0)
        r_5y = self.zero_rate(5.0)
        r_10y = self.zero_rate(10.0)
        r_30y = self.zero_rate(30.0)
        return {
            "2s10s": r_10y - r_2y,
            "5s30s": r_30y - r_5y,
            "3M10Y": r_10y - r_3m,
            "2s5s10s": 2.0 * r_5y - r_2y - r_10y,
        }

    def _tenor_weighted_shock(self, maturity: float, shock_type: str, shock: float) -> float:
        stype = shock_type.lower()
        if stype == "parallel_up":
            return shock
        if stype == "parallel_down":
            return -shock
        if stype == "steepener":
            return shock * np.interp(maturity, [0.25, 2.0, 10.0, 30.0], [-0.5, -0.2, 0.7, 1.0])
        if stype == "flattener":
            return shock * np.interp(maturity, [0.25, 2.0, 10.0, 30.0], [0.7, 0.4, -0.4, -0.8])
        if stype == "bull_steepener":
            return shock * np.interp(maturity, [0.25, 2.0, 10.0, 30.0], [-1.0, -0.9, -0.4, -0.1])
        if stype == "bear_steepener":
            return shock * np.interp(maturity, [0.25, 2.0, 10.0, 30.0], [0.1, 0.3, 0.8, 1.1])
        if stype == "bull_flattener":
            return shock * np.interp(maturity, [0.25, 2.0, 10.0, 30.0], [-0.2, -0.4, -0.9, -1.1])
        if stype == "bear_flattener":
            return shock * np.interp(maturity, [0.25, 2.0, 10.0, 30.0], [1.1, 0.9, 0.4, 0.2])

        key_map = {
            "key_rate_2y": 2.0,
            "key_rate_5y": 5.0,
            "key_rate_10y": 10.0,
            "key_rate_30y": 30.0,
        }
        if stype in key_map:
            key = key_map[stype]
            width = max(1.5, key * 0.35)
            distance = abs(maturity - key)
            return shock * max(0.0, 1.0 - distance / width)
        raise ValueError(f"Unsupported shock type: {shock_type}")

    def shock_curve(self, shock_type: str, shock_bps: float) -> "YieldCurveBuilder":
        """Return a shocked copy of the curve."""

        shock = float(shock_bps) / 10_000.0
        shocked = self._rate_row.copy()
        for sid, maturity in MATURITY_MAP.items():
            shocked[sid] = max(0.000001, shocked[sid] + self._tenor_weighted_shock(maturity, shock_type, shock))
        return YieldCurveBuilder(
            rates=self.rates,
            valuation_date=self.as_of_date,
            curve_type=f"{self.curve_type} shocked {shock_type} {shock_bps}bps",
            override_rates=shocked,
        )
