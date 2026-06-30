"""Scenario risk engine for fixed-income portfolios and vanilla swaps."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .bond_pricer import BondPortfolio
from .curve_builder import YieldCurveBuilder
from .swap_pricer import VanillaSwapPricer
from .utils import RateShock


DEFAULT_RATE_SCENARIOS = [
    RateShock("Parallel +25 bps", "Rates rise 25 bps across the curve", "parallel_up", 25),
    RateShock("Parallel -25 bps", "Rates fall 25 bps across the curve", "parallel_down", 25),
    RateShock("Parallel +100 bps", "Rates rise 100 bps across the curve", "parallel_up", 100),
    RateShock("Parallel -100 bps", "Rates fall 100 bps across the curve", "parallel_down", 100),
    RateShock("Bull steepener", "Front-end rallies more than the long end", "bull_steepener", 25),
    RateShock("Bear steepener", "Long-end sells off more than the front end", "bear_steepener", 25),
    RateShock("Bull flattener", "Long-end rallies more than the front end", "bull_flattener", 25),
    RateShock("Bear flattener", "Front-end sells off more than the long end", "bear_flattener", 25),
    RateShock("2Y key-rate +25 bps", "2Y tenor shock", "key_rate_2y", 25),
    RateShock("5Y key-rate +25 bps", "5Y tenor shock", "key_rate_5y", 25),
    RateShock("10Y key-rate +25 bps", "10Y tenor shock", "key_rate_10y", 25),
    RateShock("30Y key-rate +25 bps", "30Y tenor shock", "key_rate_30y", 25),
]


@dataclass
class RiskEngine:
    """Run rate-shock scenarios across a bond portfolio and optional swap."""

    yield_curve: YieldCurveBuilder
    bond_portfolio: BondPortfolio
    swap_position: VanillaSwapPricer | None = None

    def _bond_pnl(self, shocked_curve: YieldCurveBuilder) -> float:
        base_value = self.bond_portfolio.value_with_curve(self.yield_curve)
        shocked_value = self.bond_portfolio.value_with_curve(shocked_curve)
        return float(shocked_value - base_value)

    def _swap_pnl(self, shocked_curve: YieldCurveBuilder) -> float:
        if self.swap_position is None:
            return 0.0
        base = self.swap_position.npv()
        shifted = self.swap_position.npv(curve=shocked_curve)
        return float(shifted - base)

    def _interpret(self, scenario: RateShock, bond_pnl: float, swap_pnl: float, total_pnl: float) -> tuple[str, str]:
        dominant = "Bond portfolio" if abs(bond_pnl) >= abs(swap_pnl) else "Swap position"
        if total_pnl < 0:
            hedge = "Consider adding pay-fixed swap DV01 or reducing long-duration cash bonds."
        elif total_pnl > 0:
            hedge = "Current positioning benefits from this move; hedge only if the exposure is unintended."
        else:
            hedge = "Scenario is close to neutral."
        interpretation = (
            f"{scenario.description}. {dominant} drives the result; "
            f"total scenario P&L is {total_pnl:,.0f}. {hedge}"
        )
        return dominant, interpretation

    def run_scenarios(self, scenarios: list[RateShock] | None = None) -> pd.DataFrame:
        """Return scenario P&L table for the configured portfolio."""

        rows = []
        for scenario in scenarios or DEFAULT_RATE_SCENARIOS:
            shocked_curve = self.yield_curve.shock_curve(scenario.shock_type, scenario.shock_bps)
            bond_pnl = self._bond_pnl(shocked_curve)
            swap_pnl = self._swap_pnl(shocked_curve)
            total_pnl = bond_pnl + swap_pnl
            dominant, interpretation = self._interpret(scenario, bond_pnl, swap_pnl, total_pnl)
            rows.append(
                {
                    "scenario": scenario.name,
                    "shock_description": scenario.description,
                    "bond_pnl": bond_pnl,
                    "swap_pnl": swap_pnl,
                    "total_pnl": total_pnl,
                    "approx_dv01_contribution": total_pnl / scenario.shock_bps if scenario.shock_bps else 0.0,
                    "dominant_risk": dominant,
                    "interpretation": interpretation,
                }
            )
        return pd.DataFrame(rows)

    def key_rate_risk(self) -> pd.DataFrame:
        """Return bond key-rate DV01 and optional swap key-rate P&L contribution."""

        bond_krd = self.bond_portfolio.key_rate_duration()
        rows = []
        for row in bond_krd.itertuples(index=False):
            key = str(row.key_rate).lower().replace("y", "y")
            shocked_curve = self.yield_curve.shock_curve(f"key_rate_{key}", 1.0)
            swap_dv01 = self._swap_pnl(shocked_curve) if self.swap_position is not None else 0.0
            rows.append(
                {
                    "key_rate": row.key_rate,
                    "bond_dv01": row.dv01,
                    "swap_dv01": swap_dv01,
                    "total_dv01": row.dv01 + swap_dv01,
                }
            )
        return pd.DataFrame(rows)

