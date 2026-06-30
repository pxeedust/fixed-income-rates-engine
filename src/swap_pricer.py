"""Vanilla fixed-for-floating interest-rate swap pricing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    import QuantLib as ql  # noqa: F401

    QUANTLIB_AVAILABLE = True
except Exception:  # pragma: no cover - depends on local environment
    QUANTLIB_AVAILABLE = False

from .curve_builder import YieldCurveBuilder
from .utils import generate_schedule, to_timestamp, year_fraction


@dataclass
class VanillaSwapPricer:
    """Simplified vanilla swap pricer using a single discount/forward curve."""

    valuation_date: str | pd.Timestamp
    start_date: str | pd.Timestamp
    maturity_date: str | pd.Timestamp
    notional: float = 1_000_000.0
    fixed_rate: float = 0.04
    fixed_leg_frequency: int = 2
    floating_leg_frequency: int = 4
    pay_fixed: bool = True
    curve: YieldCurveBuilder | None = None
    flat_rate: float | None = None

    def __post_init__(self) -> None:
        self.valuation_date = to_timestamp(self.valuation_date)
        self.start_date = to_timestamp(self.start_date)
        self.maturity_date = to_timestamp(self.maturity_date)
        self.notional = float(self.notional)
        self.fixed_rate = float(self.fixed_rate)
        if self.maturity_date <= self.start_date:
            raise ValueError("Swap maturity must be after start date.")
        if self.curve is None and self.flat_rate is None:
            self.flat_rate = 0.04

    def _discount_factor(self, payment_date: pd.Timestamp, curve: YieldCurveBuilder | None = None) -> float:
        t = max(year_fraction(self.valuation_date, payment_date), 0.0)
        active_curve = curve or self.curve
        if active_curve is not None:
            return active_curve.discount_factor(t)
        return float(np.exp(-float(self.flat_rate) * t))

    def _forward_rate(self, start: pd.Timestamp, end: pd.Timestamp, curve: YieldCurveBuilder | None = None) -> float:
        active_curve = curve or self.curve
        if active_curve is not None:
            t1 = max(year_fraction(self.valuation_date, start), 0.0)
            t2 = max(year_fraction(self.valuation_date, end), 1e-8)
            if t2 <= t1:
                t1 = max(t2 - year_fraction(start, end), 0.0)
            return active_curve.forward_rate(t1, t2)
        return float(self.flat_rate)

    def fixed_leg_cashflows(self) -> pd.DataFrame:
        """Return remaining fixed-leg coupon cashflows."""

        dates = [d for d in generate_schedule(self.start_date, self.maturity_date, self.fixed_leg_frequency) if d > self.valuation_date]
        rows = []
        previous = self.start_date
        for dt in dates:
            accrual = year_fraction(max(previous, self.valuation_date), dt)
            cashflow = self.notional * self.fixed_rate * accrual
            rows.append({"payment_date": dt, "accrual": accrual, "fixed_rate": self.fixed_rate, "cashflow": cashflow})
            previous = dt
        return pd.DataFrame(rows)

    def floating_leg_cashflows(self) -> pd.DataFrame:
        """Return approximate projected floating-leg cashflows from forward rates."""

        dates = [d for d in generate_schedule(self.start_date, self.maturity_date, self.floating_leg_frequency) if d > self.valuation_date]
        rows = []
        previous = self.start_date
        for dt in dates:
            accrual_start = max(previous, self.valuation_date)
            accrual = year_fraction(accrual_start, dt)
            fwd = self._forward_rate(accrual_start, dt)
            rows.append(
                {
                    "payment_date": dt,
                    "accrual": accrual,
                    "forward_rate": fwd,
                    "cashflow": self.notional * fwd * accrual,
                }
            )
            previous = dt
        return pd.DataFrame(rows)

    def fixed_leg_pv(self, fixed_rate: float | None = None, curve: YieldCurveBuilder | None = None) -> float:
        """Present value of the fixed leg."""

        original_rate = self.fixed_rate
        if fixed_rate is not None:
            self.fixed_rate = float(fixed_rate)
        cfs = self.fixed_leg_cashflows()
        self.fixed_rate = original_rate
        if cfs.empty:
            return 0.0
        return float(sum(row.cashflow * self._discount_factor(row.payment_date, curve) for row in cfs.itertuples()))

    def floating_leg_pv(self, curve: YieldCurveBuilder | None = None) -> float:
        """Approximate floating-leg PV as par floater value."""

        active_curve = curve or self.curve
        if active_curve is not None:
            start_t = max(year_fraction(self.valuation_date, max(self.start_date, self.valuation_date)), 0.0)
            mat_t = max(year_fraction(self.valuation_date, self.maturity_date), 0.0)
            return self.notional * (active_curve.discount_factor(start_t) - active_curve.discount_factor(mat_t))

        cfs = self.floating_leg_cashflows()
        if cfs.empty:
            return 0.0
        return float(sum(row.cashflow * self._discount_factor(row.payment_date, curve) for row in cfs.itertuples()))

    def fixed_leg_annuity(self, curve: YieldCurveBuilder | None = None) -> float:
        """PV01 annuity basis: sum accrual * DF * notional."""

        cfs = self.fixed_leg_cashflows()
        if cfs.empty:
            return 0.0
        return float(sum(row.accrual * self.notional * self._discount_factor(row.payment_date, curve) for row in cfs.itertuples()))

    def par_swap_rate(self) -> float:
        """Fixed rate that makes simplified swap NPV approximately zero."""

        annuity = self.fixed_leg_annuity()
        if annuity == 0:
            return 0.0
        return float(self.floating_leg_pv() / annuity)

    def npv(self, fixed_rate: float | None = None, curve: YieldCurveBuilder | None = None) -> float:
        """Return signed swap NPV. Positive means the position gains value."""

        fixed_pv = self.fixed_leg_pv(fixed_rate=fixed_rate, curve=curve)
        float_pv = self.floating_leg_pv(curve=curve)
        pay_fixed_npv = float_pv - fixed_pv
        return float(pay_fixed_npv if self.pay_fixed else -pay_fixed_npv)

    def pv01(self) -> float:
        """Swap value change for a 1bp increase in the fixed coupon."""

        bumped = self.npv(fixed_rate=self.fixed_rate + 0.0001)
        return float(bumped - self.npv())

    def dv01(self) -> float:
        """Signed swap value change for a 1bp upward curve shift."""

        if self.curve is None:
            base_rate = float(self.flat_rate)
            base = self.npv()
            self.flat_rate = base_rate + 0.0001
            shifted = self.npv()
            self.flat_rate = base_rate
            return float(shifted - base)
        shifted_curve = self.curve.shock_curve("parallel_up", 1.0)
        return float(self.npv(curve=shifted_curve) - self.npv())

    def pnl_under_shift(self, shift_bps: float) -> float:
        """Return swap P&L under a parallel curve shift."""

        base = self.npv()
        if self.curve is not None:
            stype = "parallel_up" if shift_bps >= 0 else "parallel_down"
            shifted_curve = self.curve.shock_curve(stype, abs(float(shift_bps)))
            return float(self.npv(curve=shifted_curve) - base)
        base_rate = float(self.flat_rate)
        self.flat_rate = base_rate + float(shift_bps) / 10_000.0
        shifted = self.npv()
        self.flat_rate = base_rate
        return float(shifted - base)

    def summary(self) -> dict[str, float]:
        """Return fixed leg PV, floating leg PV, NPV, par rate, PV01, and DV01."""

        return {
            "fixed_leg_pv": self.fixed_leg_pv(),
            "floating_leg_pv": self.floating_leg_pv(),
            "net_npv": self.npv(),
            "par_swap_rate": self.par_swap_rate(),
            "pv01": self.pv01(),
            "dv01": self.dv01(),
        }
