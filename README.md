# Fixed income rates engine

A small Python library and Streamlit app for US Treasury curves, bond and swap pricing, and interest-rate risk.

![Risk dashboard: profit and loss of a sample bond and swap position under twelve rate scenarios](docs/risk_dashboard.png)

## What it does

- **Curve:** downloads 11 Treasury yields and SOFR from FRED, and derives zero rates, discount factors, forward rates and the usual spreads (2s10s, 5s30s, 3m10y).
- **Bonds:** price, accrued interest, yield to maturity, duration, convexity and DV01, for single bonds or an editable portfolio.
- **Swaps:** value, par rate, PV01 and DV01 of a vanilla fixed-for-floating swap.
- **Risk:** full repricing under 12 scenarios (parallel shifts, steepeners, flatteners, key-rate shocks).
- **Hedging:** the pay-fixed swap notional that offsets a chosen share of the portfolio's DV01.

## Run it

```bash
python -m venv .venv          # then activate it
pip install -r requirements.txt
streamlit run app.py
pytest
```

No API key is needed. If FRED cannot be reached, the app uses generated sample rates and shows a warning.

## Method

| Quantity | Calculation |
|---|---|
| Discount factor | `DF(T) = exp(-r(T) T)`, with yields interpolated linearly between tenors |
| Forward rate | `f(t1, t2) = -ln(DF(t2) / DF(t1)) / (t2 - t1)` |
| Yield to maturity | bracketed root finding on the dirty price |
| DV01, convexity | symmetric bump and reprice |
| Floating leg | `notional * (DF_start - DF_maturity)` |
| Scenarios | shock the curve, then reprice every position |

## Simplifications

- Quoted par yields are used directly as continuously compounded zero rates. There is no bootstrap.
- One curve both discounts and projects. A production swap pricer would use separate curves.
- Business-day calendars, holidays, stubs and collateral are ignored.

## Layout

`src/` holds the curve, bond, swap, risk and hedging modules, `app.py` is the Streamlit front end, and
`tests/` covers the curve, both pricers and the risk engine.

MIT licence.
