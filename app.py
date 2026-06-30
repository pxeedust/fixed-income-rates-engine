"""Streamlit application for the Fixed Income & Rates Structuring Risk Engine."""

from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st

from src.bond_pricer import BondPortfolio, FixedRateBondPricer
from src.config import RATE_SERIES, SAMPLE_RESULTS_PATH, ensure_directories
from src.curve_builder import YieldCurveBuilder
from src.data_loader import load_or_fetch_rates
from src.risk_engine import RiskEngine
from src.structuring import recommend_rate_shock_hedge, two_ten_steepener_trade
from src.swap_pricer import VanillaSwapPricer


st.set_page_config(
    page_title="Fixed Income & Rates Structuring Risk Engine",
    page_icon="FI",
    layout="wide",
)


def pct(x: float) -> str:
    return f"{x:.2%}"


def money(x: float) -> str:
    return f"${x:,.0f}"


def bps(x: float) -> str:
    return f"{x * 10_000:,.1f} bps"


@st.cache_data(show_spinner=False)
def cached_rates(start_date: date, end_date: date, force_refresh: bool) -> pd.DataFrame:
    return load_or_fetch_rates(start_date, end_date, force_refresh=force_refresh)


def sample_bonds(valuation_date: pd.Timestamp) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "name": "2Y Treasury note",
                "issue_date": valuation_date.date(),
                "maturity_date": (valuation_date + pd.DateOffset(years=2)).date(),
                "coupon_rate": 0.0425,
                "coupon_frequency": 2,
                "notional": 2_000_000,
            },
            {
                "name": "5Y Treasury note",
                "issue_date": valuation_date.date(),
                "maturity_date": (valuation_date + pd.DateOffset(years=5)).date(),
                "coupon_rate": 0.0400,
                "coupon_frequency": 2,
                "notional": 1_500_000,
            },
            {
                "name": "10Y Treasury note",
                "issue_date": valuation_date.date(),
                "maturity_date": (valuation_date + pd.DateOffset(years=10)).date(),
                "coupon_rate": 0.0450,
                "coupon_frequency": 2,
                "notional": 1_000_000,
            },
        ]
    )


def bonds_from_editor(df: pd.DataFrame) -> list[dict]:
    bonds = []
    for row in df.to_dict("records"):
        bonds.append(
            {
                "name": row["name"],
                "issue_date": pd.Timestamp(row["issue_date"]),
                "maturity_date": pd.Timestamp(row["maturity_date"]),
                "coupon_rate": float(row["coupon_rate"]),
                "coupon_frequency": int(row["coupon_frequency"]),
                "notional": float(row["notional"]),
            }
        )
    return bonds


def make_portfolio(editor_df: pd.DataFrame, valuation_date: pd.Timestamp, curve: YieldCurveBuilder) -> BondPortfolio:
    return BondPortfolio(bonds=bonds_from_editor(editor_df), valuation_date=valuation_date, curve=curve)


ensure_directories()

with st.sidebar:
    st.title("Rates Risk Engine")
    st.markdown(
        """
        Front-office style analytics for Treasury curves, fixed-rate bonds,
        vanilla swaps, scenario risk, and DV01 hedge sizing.

        **Desk relevance**
        Fixed Income Quant, Rates Structuring, Bond Quant, Derivative
        Structuring, Front Office Risk, Index Structuring, and Public Finance IB.
        """
    )
    st.caption("Data source: FRED public CSV endpoint with deterministic fallback data.")

st.title("Fixed Income & Rates Structuring Risk Engine")
st.caption("Python, QuantLib-Python, Pandas, Streamlit, Plotly, local cache, and pytest validation.")

control_cols = st.columns(4)
with control_cols[0]:
    start_date = st.date_input("Start date", value=date(2020, 1, 1))
with control_cols[1]:
    end_date = st.date_input("End date", value=pd.Timestamp.today().date())
with control_cols[2]:
    valuation_date_input = st.date_input("Valuation date", value=min(end_date, pd.Timestamp.today().date()))
with control_cols[3]:
    force_refresh = st.button("Refresh market data")

rates = cached_rates(start_date, end_date, force_refresh)
valuation_date = pd.Timestamp(valuation_date_input).normalize()
curve = YieldCurveBuilder(rates, valuation_date)

default_portfolio_df = sample_bonds(curve.as_of_date)

tab_market, tab_curve, tab_bond, tab_portfolio, tab_swap, tab_risk, tab_structuring = st.tabs(
    [
        "Market Data",
        "Yield Curve",
        "Bond Pricer",
        "Bond Portfolio",
        "Swap Pricer",
        "Risk Dashboard",
        "Structuring / Hedge",
    ]
)

with tab_market:
    st.subheader("Cleaned Treasury and SOFR Rate Data")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Rows", f"{len(rates):,}")
    metric_cols[1].metric("Series", f"{len(rates.columns)}")
    metric_cols[2].metric("Cache coverage", f"{rates.index.min().date()} to {rates.index.max().date()}")
    metric_cols[3].metric("Selected curve date", str(curve.as_of_date.date()))

    show_rates = rates.tail(20).copy() * 100
    st.dataframe(show_rates.style.format("{:.3f}%"), use_container_width=True)

    missing = rates.isna().sum().rename("missing_values").reset_index().rename(columns={"index": "series"})
    st.write("Missing value summary after cleaning")
    st.dataframe(missing, use_container_width=True, hide_index=True)

    selected_series = st.multiselect(
        "History series",
        options=RATE_SERIES,
        default=["SOFR", "DGS2", "DGS10", "DGS30"],
    )
    history = (rates[selected_series] * 100).reset_index().melt(id_vars="date", var_name="series", value_name="rate_pct")
    fig = px.line(history, x="date", y="rate_pct", color="series", title="SOFR and Treasury Yield History")
    fig.update_layout(yaxis_title="Rate (%)", xaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

with tab_curve:
    st.subheader("Treasury Par Curve and Derived Rates")
    st.write(f"Selected valuation date: **{curve.as_of_date.date()}**")
    curve_table = curve.build_curve_table()
    display_curve = curve_table.copy()
    for col in ["par_yield", "zero_rate"]:
        display_curve[col] = display_curve[col] * 100
    st.dataframe(
        display_curve.style.format({"maturity": "{:.2f}", "par_yield": "{:.3f}%", "zero_rate": "{:.3f}%", "discount_factor": "{:.6f}"}),
        use_container_width=True,
        hide_index=True,
    )

    c1, c2 = st.columns(2)
    fig_par = px.line(display_curve, x="maturity", y="par_yield", markers=True, title="Par Yield Curve")
    fig_par.update_layout(xaxis_title="Maturity (years)", yaxis_title="Yield (%)")
    c1.plotly_chart(fig_par, use_container_width=True)
    fig_zero = px.line(display_curve, x="maturity", y="zero_rate", markers=True, title="Zero Curve Approximation")
    fig_zero.update_layout(xaxis_title="Maturity (years)", yaxis_title="Zero rate (%)")
    c2.plotly_chart(fig_zero, use_container_width=True)

    fig_df = px.area(curve_table, x="maturity", y="discount_factor", title="Discount Factors")
    fig_df.update_layout(xaxis_title="Maturity (years)", yaxis_title="Discount factor")
    st.plotly_chart(fig_df, use_container_width=True)

    forward_table = curve.build_forward_table()
    forward_display = forward_table.copy()
    forward_display["forward_rate"] = forward_display["forward_rate"] * 100
    st.write("Forward-rate table")
    st.dataframe(
        forward_display.style.format(
            {"forward_start": "{:.2f}", "forward_end": "{:.2f}", "period_years": "{:.2f}", "forward_rate": "{:.3f}%"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    slopes = curve.curve_slope_metrics()
    slope_cols = st.columns(4)
    for col, (name, value) in zip(slope_cols, slopes.items()):
        col.metric(name, bps(value))
    st.caption("Slope and curvature metrics are shown in basis points and use interpolated zero-rate approximations.")

with tab_bond:
    st.subheader("Single Fixed-Rate Bond Pricer")
    bcols = st.columns(6)
    with bcols[0]:
        face_value = st.number_input("Face value", min_value=1_000.0, value=1_000_000.0, step=100_000.0)
    with bcols[1]:
        coupon_rate = st.number_input("Coupon rate (%)", min_value=0.0, value=4.25, step=0.05) / 100
    with bcols[2]:
        issue_date = st.date_input("Bond issue date", value=curve.as_of_date.date())
    with bcols[3]:
        maturity_date = st.date_input("Bond maturity date", value=(curve.as_of_date + pd.DateOffset(years=7)).date())
    with bcols[4]:
        frequency = st.selectbox("Coupon frequency", [1, 2, 4], index=1)
    with bcols[5]:
        yield_rate = st.number_input("Yield to maturity (%)", min_value=0.0, value=4.50, step=0.05) / 100

    try:
        bond = FixedRateBondPricer(
            valuation_date=curve.as_of_date,
            issue_date=issue_date,
            maturity_date=maturity_date,
            face_value=face_value,
            coupon_rate=coupon_rate,
            coupon_frequency=frequency,
            yield_rate=yield_rate,
        )
        bond_summary = bond.summary()
        mcols = st.columns(7)
        mcols[0].metric("Clean price", money(bond_summary["clean_price"]))
        mcols[1].metric("Dirty price", money(bond_summary["dirty_price"]))
        mcols[2].metric("Accrued", money(bond_summary["accrued_interest"]))
        mcols[3].metric("YTM", pct(bond_summary["ytm"]))
        mcols[4].metric("Mod duration", f"{bond_summary['modified_duration']:.2f}y")
        mcols[5].metric("Convexity", f"{bond_summary['convexity']:.2f}")
        mcols[6].metric("DV01", money(bond_summary["dv01"]))

        cfs = bond.cashflow_schedule()
        st.write("Cashflow schedule")
        st.dataframe(cfs.style.format({"years": "{:.2f}", "coupon": "${:,.0f}", "principal": "${:,.0f}", "cashflow": "${:,.0f}"}), use_container_width=True, hide_index=True)

        shifts = [-100, -50, -25, 25, 50, 100]
        sensitivity = []
        base_dirty = bond_summary["dirty_price"]
        for shock in shifts:
            shifted = bond.price_under_shift(shock)
            sensitivity.append({"shift_bps": shock, "dirty_price": shifted["dirty_price"], "pnl": shifted["dirty_price"] - base_dirty})
        st.write("Price sensitivity")
        st.dataframe(pd.DataFrame(sensitivity).style.format({"dirty_price": "${:,.0f}", "pnl": "${:,.0f}"}), use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(f"Bond input error: {exc}")

with tab_portfolio:
    st.subheader("Editable Bond Portfolio")
    portfolio_editor = st.data_editor(
        default_portfolio_df,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "coupon_rate": st.column_config.NumberColumn("coupon_rate", format="%.4f"),
            "notional": st.column_config.NumberColumn("notional", format="$%d"),
        },
        key="portfolio_editor",
    )
    portfolio = make_portfolio(portfolio_editor, curve.as_of_date, curve)
    portfolio_summary = portfolio.portfolio_summary()
    pcols = st.columns(4)
    pcols[0].metric("Market value", money(portfolio_summary["total_market_value"]))
    pcols[1].metric("Weighted duration", f"{portfolio_summary['weighted_duration']:.2f}y")
    pcols[2].metric("Weighted convexity", f"{portfolio_summary['weighted_convexity']:.2f}")
    pcols[3].metric("Total DV01", money(portfolio_summary["total_dv01"]))

    st.write("Position analytics")
    positions = portfolio.position_summaries()
    st.dataframe(
        positions.style.format(
            {
                "notional": "${:,.0f}",
                "coupon_rate": "{:.2%}",
                "clean_price": "${:,.0f}",
                "dirty_price": "${:,.0f}",
                "ytm": "{:.2%}",
                "modified_duration": "{:.2f}",
                "convexity": "{:.2f}",
                "dv01": "${:,.0f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    pnl_table = portfolio.portfolio_pnl_under_shocks([-100, -50, -25, 25, 50, 100])
    st.write("Portfolio P&L under parallel shocks")
    st.dataframe(pnl_table.style.format({"portfolio_value": "${:,.0f}", "pnl": "${:,.0f}"}), use_container_width=True, hide_index=True)

with tab_swap:
    st.subheader("Vanilla Fixed-for-Floating Swap Pricer")
    scols = st.columns(6)
    with scols[0]:
        swap_notional = st.number_input("Swap notional", min_value=1_000.0, value=5_000_000.0, step=250_000.0)
    with scols[1]:
        swap_maturity_years = st.selectbox("Swap maturity", [2, 5, 7, 10, 30], index=1)
    with scols[2]:
        fixed_rate = st.number_input("Fixed rate (%)", min_value=0.0, value=4.00, step=0.05) / 100
    with scols[3]:
        pay_fixed = st.selectbox("Direction", ["Pay fixed", "Receive fixed"], index=0) == "Pay fixed"
    with scols[4]:
        fixed_freq = st.selectbox("Fixed freq", [1, 2], index=1)
    with scols[5]:
        float_freq = st.selectbox("Float freq", [4, 12], index=0)

    swap = VanillaSwapPricer(
        valuation_date=curve.as_of_date,
        start_date=curve.as_of_date,
        maturity_date=curve.as_of_date + pd.DateOffset(years=swap_maturity_years),
        notional=swap_notional,
        fixed_rate=fixed_rate,
        fixed_leg_frequency=fixed_freq,
        floating_leg_frequency=float_freq,
        pay_fixed=pay_fixed,
        curve=curve,
    )
    swap_summary = swap.summary()
    sm = st.columns(6)
    sm[0].metric("Fixed leg PV", money(swap_summary["fixed_leg_pv"]))
    sm[1].metric("Floating leg PV", money(swap_summary["floating_leg_pv"]))
    sm[2].metric("Net NPV", money(swap_summary["net_npv"]))
    sm[3].metric("Par swap rate", pct(swap_summary["par_swap_rate"]))
    sm[4].metric("PV01", money(swap_summary["pv01"]))
    sm[5].metric("DV01", money(swap_summary["dv01"]))

    swap_pnl = pd.DataFrame({"shift_bps": [-100, -50, -25, 25, 50, 100]})
    swap_pnl["pnl"] = swap_pnl["shift_bps"].map(swap.pnl_under_shift)
    fig_swap = px.bar(swap_pnl, x="shift_bps", y="pnl", title="Swap P&L Under Parallel Shifts")
    fig_swap.update_layout(xaxis_title="Shift (bps)", yaxis_title="P&L")
    st.plotly_chart(fig_swap, use_container_width=True)

    cf1, cf2 = st.columns(2)
    cf1.write("Fixed leg cashflows")
    cf1.dataframe(swap.fixed_leg_cashflows().style.format({"accrual": "{:.4f}", "fixed_rate": "{:.2%}", "cashflow": "${:,.0f}"}), use_container_width=True, hide_index=True)
    cf2.write("Floating leg cashflows")
    cf2.dataframe(swap.floating_leg_cashflows().style.format({"accrual": "{:.4f}", "forward_rate": "{:.2%}", "cashflow": "${:,.0f}"}), use_container_width=True, hide_index=True)

with tab_risk:
    st.subheader("Scenario Risk Dashboard")
    portfolio = make_portfolio(portfolio_editor, curve.as_of_date, curve)
    risk_engine = RiskEngine(curve, portfolio, swap)
    risk_table = risk_engine.run_scenarios()
    st.dataframe(
        risk_table.style.format(
            {
                "bond_pnl": "${:,.0f}",
                "swap_pnl": "${:,.0f}",
                "total_pnl": "${:,.0f}",
                "approx_dv01_contribution": "${:,.0f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    fig_risk = px.bar(risk_table, x="scenario", y="total_pnl", color="total_pnl", title="Total P&L by Rate Scenario")
    fig_risk.update_layout(xaxis_title="", yaxis_title="P&L")
    st.plotly_chart(fig_risk, use_container_width=True)

    krd = risk_engine.key_rate_risk()
    fig_krd = px.bar(krd, x="key_rate", y=["bond_dv01", "swap_dv01", "total_dv01"], barmode="group", title="Key-Rate Risk")
    fig_krd.update_layout(xaxis_title="Tenor", yaxis_title="Approx DV01")
    st.plotly_chart(fig_krd, use_container_width=True)
    st.info(risk_table.loc[risk_table["scenario"].eq("Parallel +100 bps"), "interpretation"].iloc[0])

with tab_structuring:
    st.subheader("Rate-Shock Hedge Recommendation")
    portfolio = make_portfolio(portfolio_editor, curve.as_of_date, curve)
    portfolio_summary = portfolio.portfolio_summary()
    unit_swap = VanillaSwapPricer(
        valuation_date=curve.as_of_date,
        start_date=curve.as_of_date,
        maturity_date=curve.as_of_date + pd.DateOffset(years=swap_maturity_years),
        notional=1.0,
        fixed_rate=swap.par_swap_rate(),
        pay_fixed=True,
        curve=curve,
    )
    target_pct = st.slider("Target DV01 hedge percentage", min_value=0.0, max_value=1.5, value=1.0, step=0.05)
    hedge = recommend_rate_shock_hedge(
        portfolio_total_dv01=portfolio_summary["total_dv01"],
        swap_dv01_per_1_notional=unit_swap.dv01(),
        hedge_direction="pay-fixed",
        target_hedge_pct=target_pct,
    )
    hcols = st.columns(4)
    hcols[0].metric("Required swap notional", money(float(hedge["required_swap_notional"])))
    hcols[1].metric("Before hedge DV01", money(float(hedge["before_hedge_dv01"])))
    hcols[2].metric("After hedge DV01", money(float(hedge["after_hedge_dv01"])))
    hcols[3].metric("P&L improvement +100 bps", money(float(hedge["after_hedge_pnl_plus_100bps"]) - float(hedge["before_hedge_pnl_plus_100bps"])))

    before_after = pd.DataFrame(
        [
            {
                "case": "Before hedge",
                "dv01": hedge["before_hedge_dv01"],
                "+100bps_pnl": hedge["before_hedge_pnl_plus_100bps"],
                "-100bps_pnl": hedge["before_hedge_pnl_minus_100bps"],
            },
            {
                "case": "After hedge",
                "dv01": hedge["after_hedge_dv01"],
                "+100bps_pnl": hedge["after_hedge_pnl_plus_100bps"],
                "-100bps_pnl": hedge["after_hedge_pnl_minus_100bps"],
            },
        ]
    )
    st.dataframe(before_after.style.format({"dv01": "${:,.0f}", "+100bps_pnl": "${:,.0f}", "-100bps_pnl": "${:,.0f}"}), use_container_width=True, hide_index=True)
    st.write(hedge["hedge_explanation"])

    st.write("Optional 2s10s steepener context")
    steepener = two_ten_steepener_trade(curve, rates)
    s2 = st.columns(3)
    s2[0].metric("2Y yield", pct(float(steepener["2y_yield"])))
    s2[1].metric("10Y yield", pct(float(steepener["10y_yield"])))
    s2[2].metric("2s10s spread", bps(float(steepener["2s10s_spread"])))
    if "historical_spread" in steepener:
        spread_hist = (steepener["historical_spread"] * 10_000).rename("2s10s_bps").reset_index()
        fig_spread = px.line(spread_hist, x="date", y="2s10s_bps", title="Historical 2s10s Spread")
        fig_spread.update_layout(xaxis_title="", yaxis_title="Spread (bps)")
        st.plotly_chart(fig_spread, use_container_width=True)
    st.caption(str(steepener["intuition"]))

try:
    latest_risk = RiskEngine(curve, make_portfolio(portfolio_editor, curve.as_of_date, curve), swap).run_scenarios()
    latest_risk.to_csv(SAMPLE_RESULTS_PATH, index=False)
except Exception:
    pass

