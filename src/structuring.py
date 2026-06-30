"""Rates structuring and hedge recommendation utilities."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .curve_builder import YieldCurveBuilder


@dataclass
class RateShockHedgeRecommendation:
    """Recommend swap notional needed to hedge a target percentage of DV01."""

    portfolio_total_dv01: float
    swap_dv01_per_1_notional: float
    hedge_direction: str = "pay-fixed"
    target_hedge_pct: float = 1.0

    def calculate(self) -> dict[str, float | str]:
        """Return hedge notional, before/after DV01, and +/-100bp P&L estimates."""

        if abs(self.swap_dv01_per_1_notional) < 1e-12:
            raise ValueError("Swap DV01 per $1 notional is too small to size a hedge.")

        before_dv01 = float(self.portfolio_total_dv01)
        required_notional = self.target_hedge_pct * before_dv01 / float(self.swap_dv01_per_1_notional)
        after_dv01 = before_dv01 - required_notional * float(self.swap_dv01_per_1_notional)

        before_pnl_up_100 = -before_dv01 * 100.0
        after_pnl_up_100 = -after_dv01 * 100.0
        before_pnl_down_100 = before_dv01 * 100.0
        after_pnl_down_100 = after_dv01 * 100.0

        direction = self.hedge_direction.lower()
        explanation = (
            f"Use a {direction} vanilla swap notional of {required_notional:,.0f} to hedge "
            f"{self.target_hedge_pct:.0%} of the portfolio DV01. The hedge is sized so the "
            "swap gains when the long fixed-rate bond portfolio loses under a rate selloff."
        )
        return {
            "required_swap_notional": required_notional,
            "before_hedge_dv01": before_dv01,
            "after_hedge_dv01": after_dv01,
            "before_hedge_pnl_plus_100bps": before_pnl_up_100,
            "after_hedge_pnl_plus_100bps": after_pnl_up_100,
            "before_hedge_pnl_minus_100bps": before_pnl_down_100,
            "after_hedge_pnl_minus_100bps": after_pnl_down_100,
            "hedge_explanation": explanation,
        }


def recommend_rate_shock_hedge(
    portfolio_total_dv01: float,
    swap_dv01_per_1_notional: float,
    hedge_direction: str = "pay-fixed",
    target_hedge_pct: float = 1.0,
) -> dict[str, float | str]:
    """Convenience wrapper for rate-shock hedge recommendation."""

    return RateShockHedgeRecommendation(
        portfolio_total_dv01=portfolio_total_dv01,
        swap_dv01_per_1_notional=swap_dv01_per_1_notional,
        hedge_direction=hedge_direction,
        target_hedge_pct=target_hedge_pct,
    ).calculate()


def two_ten_steepener_trade(curve: YieldCurveBuilder, history: pd.DataFrame | None = None) -> dict[str, object]:
    """Return 2s10s spread and basic steepener/flattening intuition."""

    two_year = curve.zero_rate(2.0)
    ten_year = curve.zero_rate(10.0)
    spread = ten_year - two_year
    result: dict[str, object] = {
        "2y_yield": two_year,
        "10y_yield": ten_year,
        "2s10s_spread": spread,
        "intuition": (
            "A 2s10s steepener benefits when the 10Y yield rises relative to the 2Y yield "
            "or when the 2Y yield rallies more than the 10Y."
        ),
    }
    if history is not None and {"DGS2", "DGS10"}.issubset(history.columns):
        result["historical_spread"] = (history["DGS10"] - history["DGS2"]).dropna()
    return result

