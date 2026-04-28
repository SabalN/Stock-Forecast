# Stock Price Visualisation & Linear Forecast

Practice project for the **Simple tier** of the COS6031-D Applied AI Professional portfolio (Element 3).

The goal is to demonstrate a clean end-to-end data-science workflow on real financial data — fetch, visualise, model, and **honestly evaluate** — using the simplest possible model. The honest evaluation is the point: a linear regression cannot meaningfully forecast stock prices, and the project is structured to surface that fact rather than hide it.

## Author
Sabal Nemkul · BSc (Hons) Applied Artificial Intelligence, University of Bradford

## What this project covers

- Pulling 5 years of daily price history with `yfinance`
- Visualising closing price, 50/200-day moving averages, and the daily-returns distribution
- Fitting a linear regression on a 180-day lookback window
- Forecasting 30 days ahead (with a naive ±8 % confidence band)
- **Walk-forward (out-of-sample) evaluation** across 6 folds — the appropriate test for a forecasting model
- Reporting RMSE, RMSE-as-percentage-of-price, and **direction accuracy**

## Structure

```
stock-forecast/
├── data/                # Cached CSVs (gitignored)
├── notebooks/
│   └── stock_forecast.ipynb     # Same workflow as a notebook
├── results/             # Generated plots and metrics JSON
├── src/
│   └── forecast.py      # Main script
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

```bash
# Set up
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Default (AAPL, 5 years, 180-day lookback, 30-day forecast)
python src/forecast.py

# Custom ticker and horizons
python src/forecast.py --ticker MSFT --years 3 --lookback 90 --forecast 14
```

The notebook version (`notebooks/stock_forecast.ipynb`) covers the same workflow interactively.

## Outputs

After running:

- `results/{TICKER}_history.png` — closing price + moving averages + returns distribution
- `results/{TICKER}_forecast.png` — 180-day fit and 30-day forecast
- `results/{TICKER}_walkforward.png` — 6-fold walk-forward validation
- `results/{TICKER}_metrics.json` — full metrics dump

## Honest framing — important

This is a **learning project**, not a trading tool. A simple linear regression cannot reliably forecast stock prices because:

1. Stock prices behave close to a random walk over short horizons (Efficient Market Hypothesis).
2. Linear models cannot capture volatility clustering, regime changes, or non-stationarity.
3. Past trends do not extrapolate forward across regime changes (recessions, earnings shocks, macro events).

The walk-forward evaluation in this repo typically shows:

- **In-sample R²** of 0.85–0.95 — looks great but is misleading
- **Walk-forward RMSE** of 10–20 % of price — too large to be useful
- **Directional accuracy** near 50 % — no better than a coin flip

That gap between in-sample and out-of-sample performance is the most valuable thing to learn from this project.

## What would a real forecast need?

- **ARIMA / SARIMAX** — handles non-stationarity and seasonality
- **LSTM / Transformer** — sequence modelling on raw price + technical indicators
- **Feature-based classifiers** — predict direction (up/down) from technical features rather than predict price
- **Regime-aware models** — separate models for trending vs. mean-reverting periods

Even strong models in this space achieve marginal advantage; the literature on quantitative finance reflects this.

## Reflection (lessons learnt)

The most useful lesson from this project, and one that connects directly to my Industrial AI Project (Element 2 individual report), is that **honest critical evaluation is more valuable than a polished claim of success**. My Element 1 feedback (62 %) flagged a lack of critical depth — building this project with walk-forward validation and honest reporting from the start is a deliberate response to that feedback.

The Element 3 portfolio plan tracks this project as the Simple tier under Section 2 of the recording table.

## License

MIT — see `LICENSE` file.
