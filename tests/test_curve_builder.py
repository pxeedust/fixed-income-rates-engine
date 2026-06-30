import numpy as np
import pandas as pd

from src.config import CURVE_SERIES, MATURITY_MAP
from src.curve_builder import YieldCurveBuilder


def sample_rates():
    row = {sid: 0.02 + 0.0005 * MATURITY_MAP[sid] for sid in CURVE_SERIES}
    return pd.DataFrame([row], index=[pd.Timestamp("2024-01-02")])


def test_discount_factor_decreases_with_maturity_for_positive_rates():
    curve = YieldCurveBuilder(sample_rates(), "2024-01-02")
    short_df = curve.discount_factor(1.0)
    long_df = curve.discount_factor(10.0)
    assert long_df < short_df < 1.0


def test_forward_rates_return_finite_values():
    curve = YieldCurveBuilder(sample_rates(), "2024-01-02")
    forward = curve.forward_rate(2.0, 5.0)
    assert np.isfinite(forward)


def test_2s10s_slope_is_calculated_correctly():
    rates = sample_rates()
    curve = YieldCurveBuilder(rates, "2024-01-02")
    slopes = curve.curve_slope_metrics()
    expected = float(rates.loc[pd.Timestamp("2024-01-02"), "DGS10"] - rates.loc[pd.Timestamp("2024-01-02"), "DGS2"])
    assert np.isclose(slopes["2s10s"], expected)

