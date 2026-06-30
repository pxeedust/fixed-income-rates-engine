import pandas as pd

from src.config import CURVE_SERIES, MATURITY_MAP
from src.curve_builder import YieldCurveBuilder
from src.swap_pricer import VanillaSwapPricer


def sample_curve():
    row = {sid: 0.035 + 0.0002 * MATURITY_MAP[sid] for sid in CURVE_SERIES}
    rates = pd.DataFrame([row], index=[pd.Timestamp("2024-01-02")])
    return YieldCurveBuilder(rates, "2024-01-02")


def make_swap(pay_fixed=True, fixed_rate=0.04):
    curve = sample_curve()
    return VanillaSwapPricer(
        valuation_date="2024-01-02",
        start_date="2024-01-02",
        maturity_date="2029-01-02",
        notional=1_000_000,
        fixed_rate=fixed_rate,
        fixed_leg_frequency=2,
        floating_leg_frequency=4,
        pay_fixed=pay_fixed,
        curve=curve,
    )


def test_swap_npv_close_to_zero_when_fixed_rate_equals_par_rate():
    swap = make_swap()
    par = swap.par_swap_rate()
    par_swap = make_swap(pay_fixed=True, fixed_rate=par)
    assert abs(par_swap.npv()) < 1e-6


def test_pay_fixed_swap_gains_when_rates_rise():
    swap = make_swap(pay_fixed=True, fixed_rate=make_swap().par_swap_rate())
    assert swap.pnl_under_shift(100) > 0


def test_receive_fixed_swap_gains_when_rates_fall():
    swap = make_swap(pay_fixed=False, fixed_rate=make_swap().par_swap_rate())
    assert swap.pnl_under_shift(-100) > 0

