# Fixed Income & Rates Structuring Risk Engine

Python, QuantLib-Python, Pandas, NumPy, Streamlit, Plotly, Requests, local CSV cache, and pytest.

This project is a front-office style fixed-income analytics application for Treasury curve construction, bond pricing, vanilla swap valuation, rate-risk scenarios, key-rate exposure, and DV01 hedge sizing. It is intentionally transparent: the models use simplified but auditable discounted-cash-flow logic so interviewers can inspect how curve shocks flow through pricing, P&L, and structuring recommendations.

## Desk Relevance

- Fixed Income Quant: curve interpolation, discount factors, forwards, and pricing/risk functions.
- Bond Quant: clean/dirty price, accrued interest, YTM, duration, convexity, and DV01.
- Rates Structuring: swap-based DV01 hedge sizing and 2s10s steepener context.
- Derivative Structuring: fixed-for-floating swap valuation, par swap rate, PV01, and curve DV01.
- Front Office Risk: scenario P&L, key-rate risk, dominant driver, and hedge interpretation.
- Index Structuring: Treasury curve and bucket-risk analytics relevant to fixed-income index exposures.
- Public Finance IB: rate-shock analytics for long-duration bond portfolios and hedge discussion.

## Features

- Fetches and caches public FRED-compatible Treasury and SOFR data.
- Uses 11 Treasury tenors plus SOFR: `DGS1MO`, `DGS3MO`, `DGS6MO`, `DGS1`, `DGS2`, `DGS3`, `DGS5`, `DGS7`, `DGS10`, `DGS20`, `DGS30`, and `SOFR`.
- Falls back to deterministic realistic sample rates if the network is unavailable.
- Builds par-yield, zero-rate, discount-factor, and forward-rate tables.
- Calculates 2s10s, 5s30s, 3M10Y, and 2s5s10s curvature.
- Prices fixed-rate bonds with accrued interest, YTM solving, duration, convexity, DV01, and shock P&L.
- Aggregates editable bond portfolios and calculates weighted duration, convexity, total DV01, parallel-shock P&L, and key-rate DV01.
- Prices vanilla fixed-for-floating swaps with fixed-leg PV, floating-leg PV, NPV, par swap rate, PV01, DV01, and shock P&L.
- Runs 12 rate scenarios across bonds and swaps: parallel, bull/bear steepeners, bull/bear flatteners, and key-rate shocks.
- Recommends pay-fixed swap notional to neutralize a target percentage of bond portfolio DV01.

## Data Sources

The data layer uses the public FRED graph CSV endpoint, which does not require an API key:

- Treasury constant maturity yields: `DGS1MO`, `DGS3MO`, `DGS6MO`, `DGS1`, `DGS2`, `DGS3`, `DGS5`, `DGS7`, `DGS10`, `DGS20`, `DGS30`
- Secured Overnight Financing Rate: `SOFR`

Cleaned data is saved to `data/processed/rates_cache.csv`. Missing values are forward-filled and then backward-filled, dates are aligned across series, and percent quotes are converted to decimal rates.

## Install

```bash
cd fixed-income-rates-engine
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activate with:

```bash
source .venv/bin/activate
```

## Run

```bash
streamlit run app.py
```

## Test

```bash
pytest
```

## Screenshots

Place screenshots in `outputs/plots/` after running the app:

- `outputs/plots/market_data.png`
- `outputs/plots/yield_curve.png`
- `outputs/plots/risk_dashboard.png`
- `outputs/plots/structuring_hedge.png`

## Methodology

### Yield Curve Construction

Treasury yields are mapped to maturities from 1 month to 30 years. The `YieldCurveBuilder` linearly interpolates rates between observed tenors. For resume and interview clarity, the quoted par yield is also used as a zero-rate approximation.

### Discount Factors

Discount factors use continuous compounding:

```text
DF(T) = exp(-r(T) * T)
```

Forward rates are derived from discount factors:

```text
f(t1, t2) = -ln(DF(t2) / DF(t1)) / (t2 - t1)
```

### Bond Pricing

The fixed-rate bond pricer creates coupon schedules, discounts coupon and principal cashflows, separates clean price from dirty price using accrued interest, and solves YTM with a bracketed root finder when a clean price is supplied.

### Duration, Convexity, and DV01

Macaulay duration is calculated from time-weighted present values. Modified duration adjusts Macaulay duration for coupon compounding. Convexity and DV01 use symmetric bump-and-reprice approximations.

### Swap PV and PV01

The swap pricer uses a single-curve simplification:

- Fixed leg: discounted fixed coupon cashflows.
- Floating leg: approximate par floating-leg PV as `notional * (DF_start - DF_maturity)`.
- Pay-fixed NPV: `floating_leg_pv - fixed_leg_pv`.
- Receive-fixed NPV: sign is reversed.

PV01 is the NPV change from bumping the fixed coupon by 1 bp. DV01 is the signed value change from a 1 bp upward curve shock.

### Scenario Analysis

The risk engine shocks the curve and reprices positions instead of relying only on duration approximations. Scenarios include parallel shocks, steepeners, flatteners, and 2Y/5Y/10Y/30Y key-rate shocks.

### Hedging Logic

The structuring layer sizes a pay-fixed swap hedge to offset a target percentage of a long fixed-rate bond portfolio's DV01. A long fixed-rate bond portfolio loses when rates rise; a pay-fixed swap gains when rates rise.

## Limitations

- Simplified curve bootstrapping: quoted Treasury yields are used as zero-rate approximations.
- Public data is used instead of live dealer curves.
- Simplified SOFR swap assumptions with a single discount/forward curve.
- No collateral, CSA, multi-curve, or funding framework yet.
- Business-day calendars, holiday adjustment, and stub conventions are simplified.

## Future Improvements

- Real OIS curve bootstrapping.
- Treasury bootstrapping from bills, notes, and bonds.
- Callable bond analytics.
- Swaptions and volatility surfaces.
- Monte Carlo short-rate models.
- PCA curve shocks.
- Historical VaR and expected shortfall.

## Repository Layout

```text
fixed-income-rates-engine/
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- data/
|   |-- raw/
|   `-- processed/
|-- src/
|   |-- __init__.py
|   |-- config.py
|   |-- data_loader.py
|   |-- curve_builder.py
|   |-- bond_pricer.py
|   |-- swap_pricer.py
|   |-- risk_engine.py
|   |-- structuring.py
|   `-- utils.py
|-- tests/
|   |-- test_curve_builder.py
|   |-- test_bond_pricer.py
|   |-- test_swap_pricer.py
|   `-- test_risk_engine.py
`-- outputs/
    |-- plots/
    `-- sample_results.csv
```

