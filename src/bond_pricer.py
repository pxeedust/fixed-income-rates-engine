"""Fixed-rate bond pricing, risk, and portfolio analytics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

try:  # QuantLib is included for resume relevance, with manual DCF as fallback.
    import QuantLib as ql  # noqa: F401

    QUANTLIB_AVAILABLE = True
except Exception:  # pragma: no cover - depends on local environment
    QUANTLIB_AVAILABLE = False

from .curve_builder import YieldCurveBuilder
from .utils import (
    bracketed_root,
    frequency_to_periods_per_year,
    remaining_cashflow_dates,
    to_timestamp,
    year_fraction,
)


@dataclass
class FixedRateBondPricer:
    """Price and risk a fixed-rate bond using transparent DCF formulas."""

    valuation_date: str | pd.Timestamp
    issue_date: str | pd.Timestamp
    maturity_date: str | pd.Timestamp
    face_value: float = 100.0
    coupon_rate: float = 0.04
    coupon_frequency: int = 2
    yield_rate: float | None = None
    curve: YieldCurveBuilder | None = None
    day_count: str = "ACT/365"
    settlement_days: int = 0

    def __post_init__(self) -> None:
        self.valuation_date = to_timestamp(self.valuation_date) + pd.Timedelta(days=self.settlement_days)
        self.issue_date = to_timestamp(self.issue_date)
        self.maturity_date = to_timestamp(self.maturity_date)
        if self.maturity_date <= self.valuation_date:
            raise ValueError("Maturity date must be after valuation date.")
        if self.issue_date >= self.maturity_date:
            raise ValueError("Issue date must be before maturity date.")
        self.face_value = float(self.face_value)
        self.coupon_rate = float(self.coupon_rate)
        self.coupon_frequency = int(self.coupon_frequency)

    @property
    def periods_per_year(self) -> int:
        return frequency_to_periods_per_year(self.coupon_frequency)

    @property
    def coupon_amount(self) -> float:
        return self.face_value * self.coupon_rate / self.periods_per_year

    def _effective_yield(self) -> float:
        if self.yield_rate is not None:
            return float(self.yield_rate)
        if self.curve is None:
            raise ValueError("Either yield_rate or curve must be supplied.")
        maturity = year_fraction(self.valuation_date, self.maturity_date, self.day_count)
        return self.curve.zero_rate(maturity)

    def cashflow_schedule(self) -> pd.DataFrame:
        """Return remaining coupon and principal cashflows."""

        dates = remaining_cashflow_dates(
            self.issue_date, self.maturity_date, self.valuation_date, self.periods_per_year
        )
        rows = []
        for dt in dates:
            coupon = self.coupon_amount
            principal = self.face_value if dt == self.maturity_date else 0.0
            rows.append(
                {
                    "payment_date": dt,
                    "years": year_fraction(self.valuation_date, dt, self.day_count),
                    "coupon": coupon,
                    "principal": principal,
                    "cashflow": coupon + principal,
                }
            )
        return pd.DataFrame(rows)

    def accrued_interest(self) -> float:
        """Calculate simple coupon accrued interest as of valuation date."""

        full_schedule = remaining_cashflow_dates(self.issue_date, self.maturity_date, self.issue_date - pd.Timedelta(days=1), self.periods_per_year)
        future_dates = [d for d in full_schedule if d > self.valuation_date]
        if not future_dates:
            return 0.0
        next_coupon = future_dates[0]
        previous_candidates = [d for d in full_schedule if d <= self.valuation_date]
        previous_coupon = previous_candidates[-1] if previous_candidates else self.issue_date
        period_days = max((next_coupon - previous_coupon).days, 1)
        accrued_days = max((self.valuation_date - previous_coupon).days, 0)
        return float(self.coupon_amount * min(accrued_days / period_days, 1.0))

    def _dirty_price_from_yield(self, yield_rate: float) -> float:
        cfs = self.cashflow_schedule()
        if cfs.empty:
            return 0.0
        freq = self.periods_per_year
        discount_base = 1.0 + float(yield_rate) / freq
        if discount_base <= 0:
            raise ValueError("Yield produces non-positive discount base.")
        cfs = cfs.copy()
        cfs["discount_factor"] = discount_base ** (-freq * cfs["years"])
        return float((cfs["cashflow"] * cfs["discount_factor"]).sum())

    def price_from_yield(self, yield_rate: float | None = None) -> dict[str, float]:
        """Calculate clean price, dirty price, and accrued interest."""

        ytm = self._effective_yield() if yield_rate is None else float(yield_rate)
        dirty = self._dirty_price_from_yield(ytm)
        accrued = self.accrued_interest()
        return {
            "clean_price": dirty - accrued,
            "dirty_price": dirty,
            "accrued_interest": accrued,
        }

    def yield_to_maturity(self, clean_price: float | None = None) -> float:
        """Solve YTM for a provided clean price, or return the configured yield."""

        if clean_price is None:
            return self._effective_yield()
        accrued = self.accrued_interest()
        target_dirty = float(clean_price) + accrued
        return bracketed_root(lambda y: self._dirty_price_from_yield(y) - target_dirty)

    def macaulay_duration(self, yield_rate: float | None = None) -> float:
        """Return Macaulay duration in years."""

        ytm = self._effective_yield() if yield_rate is None else float(yield_rate)
        cfs = self.cashflow_schedule()
        if cfs.empty:
            return 0.0
        freq = self.periods_per_year
        discount_base = 1.0 + ytm / freq
        cfs = cfs.copy()
        cfs["pv"] = cfs["cashflow"] * discount_base ** (-freq * cfs["years"])
        total_pv = cfs["pv"].sum()
        return float((cfs["years"] * cfs["pv"]).sum() / total_pv)

    def modified_duration(self, yield_rate: float | None = None) -> float:
        """Return modified duration in years."""

        ytm = self._effective_yield() if yield_rate is None else float(yield_rate)
        return self.macaulay_duration(ytm) / (1.0 + ytm / self.periods_per_year)

    def convexity(self, yield_rate: float | None = None, bump: float = 0.0001) -> float:
        """Approximate convexity via symmetric bump-and-reprice."""

        ytm = self._effective_yield() if yield_rate is None else float(yield_rate)
        p0 = self._dirty_price_from_yield(ytm)
        p_up = self._dirty_price_from_yield(ytm + bump)
        p_down = self._dirty_price_from_yield(ytm - bump)
        return float((p_down + p_up - 2.0 * p0) / (p0 * bump * bump))

    def dv01(self, yield_rate: float | None = None) -> float:
        """Dollar value of a 1bp yield move, positive for long fixed-rate bonds."""

        ytm = self._effective_yield() if yield_rate is None else float(yield_rate)
        p_up = self._dirty_price_from_yield(ytm + 0.0001)
        p_down = self._dirty_price_from_yield(ytm - 0.0001)
        return float((p_down - p_up) / 2.0)

    def price_under_shift(self, shift_bps: float) -> dict[str, float]:
        """Price bond after a parallel yield shift in basis points."""

        shifted_yield = self._effective_yield() + float(shift_bps) / 10_000.0
        result = self.price_from_yield(shifted_yield)
        result["yield_rate"] = shifted_yield
        result["shift_bps"] = float(shift_bps)
        return result

    def summary(self) -> dict[str, float]:
        """Return headline price and risk analytics."""

        ytm = self._effective_yield()
        price = self.price_from_yield(ytm)
        return {
            **price,
            "ytm": ytm,
            "macaulay_duration": self.macaulay_duration(ytm),
            "modified_duration": self.modified_duration(ytm),
            "convexity": self.convexity(ytm),
            "dv01": self.dv01(ytm),
        }


@dataclass
class BondPortfolio:
    """Portfolio wrapper for multiple fixed-rate bond positions."""

    bonds: list[dict]
    valuation_date: str | pd.Timestamp
    curve: YieldCurveBuilder | None = None
    default_yield: float = 0.04

    def _build_pricer(self, bond: dict, curve: YieldCurveBuilder | None = None, shift_bps: float = 0.0) -> FixedRateBondPricer:
        yld = bond.get("yield_rate")
        use_curve = curve or self.curve
        if use_curve is None:
            base_yield = self.default_yield if yld is None else float(yld)
            yld = base_yield + shift_bps / 10_000.0
        elif yld is not None:
            yld = float(yld) + shift_bps / 10_000.0
            use_curve = None
        return FixedRateBondPricer(
            valuation_date=self.valuation_date,
            issue_date=bond["issue_date"],
            maturity_date=bond["maturity_date"],
            face_value=float(bond.get("notional", bond.get("face_value", 100.0))),
            coupon_rate=float(bond["coupon_rate"]),
            coupon_frequency=int(bond.get("coupon_frequency", 2)),
            yield_rate=yld,
            curve=use_curve,
        )

    def position_summaries(self) -> pd.DataFrame:
        """Return one row per bond position with price/risk analytics."""

        rows = []
        for bond in self.bonds:
            pricer = self._build_pricer(bond)
            summary = pricer.summary()
            rows.append(
                {
                    "name": bond.get("name", "Bond"),
                    "notional": float(bond.get("notional", bond.get("face_value", 100.0))),
                    "coupon_rate": float(bond["coupon_rate"]),
                    "maturity_date": pd.Timestamp(bond["maturity_date"]),
                    **summary,
                }
            )
        return pd.DataFrame(rows)

    def portfolio_summary(self) -> dict[str, float]:
        """Return aggregate market value, duration, convexity, and DV01."""

        positions = self.position_summaries()
        total_mv = float(positions["dirty_price"].sum())
        if total_mv == 0:
            return {"total_market_value": 0.0, "weighted_duration": 0.0, "weighted_convexity": 0.0, "total_dv01": 0.0}
        weights = positions["dirty_price"] / total_mv
        return {
            "total_market_value": total_mv,
            "weighted_duration": float((weights * positions["modified_duration"]).sum()),
            "weighted_convexity": float((weights * positions["convexity"]).sum()),
            "total_dv01": float(positions["dv01"].sum()),
        }

    def portfolio_pnl_under_shocks(self, shock_scenarios: Iterable[float]) -> pd.DataFrame:
        """Return bond portfolio P&L under parallel yield shifts."""

        base_value = float(self.position_summaries()["dirty_price"].sum())
        rows = []
        for shock in shock_scenarios:
            if self.curve is not None:
                shifted_curve = self.curve.shock_curve("parallel_up" if shock >= 0 else "parallel_down", abs(float(shock)))
                shifted_value = sum(self._build_pricer(b, curve=shifted_curve).price_from_yield()["dirty_price"] for b in self.bonds)
            else:
                shifted_value = sum(self._build_pricer(b, shift_bps=float(shock)).price_from_yield()["dirty_price"] for b in self.bonds)
            rows.append({"shock_bps": float(shock), "portfolio_value": shifted_value, "pnl": shifted_value - base_value})
        return pd.DataFrame(rows)

    def value_with_curve(self, curve: YieldCurveBuilder) -> float:
        """Return portfolio value using a supplied curve."""

        return float(sum(self._build_pricer(b, curve=curve).price_from_yield()["dirty_price"] for b in self.bonds))

    def key_rate_duration(self) -> pd.DataFrame:
        """Approximate key-rate DV01 exposure for 2Y, 5Y, 10Y, and 30Y."""

        if self.curve is None:
            raise ValueError("Key-rate duration requires a curve.")
        base_value = self.value_with_curve(self.curve)
        rows = []
        for key in [2, 5, 10, 30]:
            shocked_curve = self.curve.shock_curve(f"key_rate_{key}y", 1.0)
            shocked_value = self.value_with_curve(shocked_curve)
            rows.append(
                {
                    "key_rate": f"{key}Y",
                    "dv01": base_value - shocked_value,
                    "shocked_value": shocked_value,
                }
            )
        return pd.DataFrame(rows)

