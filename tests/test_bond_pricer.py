import pandas as pd

from src.bond_pricer import FixedRateBondPricer


def make_bond(maturity_years=5, yield_rate=0.04, face_value=1_000_000):
    valuation = pd.Timestamp("2024-01-02")
    return FixedRateBondPricer(
        valuation_date=valuation,
        issue_date=valuation,
        maturity_date=valuation + pd.DateOffset(years=maturity_years),
        face_value=face_value,
        coupon_rate=0.04,
        coupon_frequency=2,
        yield_rate=yield_rate,
    )


def test_bond_price_falls_when_yield_rises():
    bond = make_bond(5, 0.04)
    base = bond.price_from_yield()["dirty_price"]
    shifted = bond.price_under_shift(100)["dirty_price"]
    assert shifted < base


def test_longer_maturity_bond_has_higher_dv01_than_shorter_bond():
    short_bond = make_bond(2, 0.04)
    long_bond = make_bond(10, 0.04)
    assert long_bond.dv01() > short_bond.dv01()


def test_accrued_interest_is_non_negative():
    bond = FixedRateBondPricer(
        valuation_date="2024-03-01",
        issue_date="2024-01-01",
        maturity_date="2029-01-01",
        face_value=1_000_000,
        coupon_rate=0.05,
        coupon_frequency=2,
        yield_rate=0.045,
    )
    assert bond.accrued_interest() >= 0


def test_duration_is_positive():
    bond = make_bond(7, 0.04)
    assert bond.modified_duration() > 0

