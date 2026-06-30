import pandas as pd

from src.bond_pricer import BondPortfolio
from src.config import CURVE_SERIES, MATURITY_MAP
from src.curve_builder import YieldCurveBuilder
from src.risk_engine import RiskEngine
from src.structuring import recommend_rate_shock_hedge
from src.swap_pricer import VanillaSwapPricer


def sample_curve():
    row = {sid: 0.04 + 0.0001 * MATURITY_MAP[sid] for sid in CURVE_SERIES}
    rates = pd.DataFrame([row], index=[pd.Timestamp("2024-01-02")])
    return YieldCurveBuilder(rates, "2024-01-02")


def sample_portfolio(curve):
    valuation = pd.Timestamp("2024-01-02")
    bonds = [
        {
            "name": "5Y note",
            "issue_date": valuation,
            "maturity_date": valuation + pd.DateOffset(years=5),
            "coupon_rate": 0.04,
            "coupon_frequency": 2,
            "notional": 1_000_000,
        },
        {
            "name": "10Y note",
            "issue_date": valuation,
            "maturity_date": valuation + pd.DateOffset(years=10),
            "coupon_rate": 0.045,
            "coupon_frequency": 2,
            "notional": 1_000_000,
        },
    ]
    return BondPortfolio(bonds=bonds, valuation_date=valuation, curve=curve)


def test_plus_100bps_shock_causes_negative_pnl_for_long_fixed_rate_bonds():
    curve = sample_curve()
    portfolio = sample_portfolio(curve)
    risk = RiskEngine(curve, portfolio)
    table = risk.run_scenarios()
    pnl = float(table.loc[table["scenario"].eq("Parallel +100 bps"), "bond_pnl"].iloc[0])
    assert pnl < 0


def test_hedge_recommendation_reduces_absolute_dv01():
    curve = sample_curve()
    portfolio = sample_portfolio(curve)
    portfolio_dv01 = portfolio.portfolio_summary()["total_dv01"]
    unit_swap = VanillaSwapPricer(
        valuation_date="2024-01-02",
        start_date="2024-01-02",
        maturity_date="2029-01-02",
        notional=1.0,
        fixed_rate=0.04,
        pay_fixed=True,
        curve=curve,
    )
    hedge = recommend_rate_shock_hedge(portfolio_dv01, unit_swap.dv01(), target_hedge_pct=1.0)
    assert abs(float(hedge["after_hedge_dv01"])) < abs(float(hedge["before_hedge_dv01"]))

