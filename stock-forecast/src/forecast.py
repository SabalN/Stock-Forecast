"""
Stock Price Visualisation & Linear Forecast
============================================

Pulls 5 years of historical stock data for a configurable ticker,
visualises trends and rolling statistics, fits a linear regression
forecast on the most recent window, and evaluates honestly using
walk-forward (out-of-sample) testing.

Author: Sabal Nemkul
Module: COS6031-D Applied AI Professional (Element 3 portfolio)
"""

import argparse
import os
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Data acquisition
# ─────────────────────────────────────────────────────────────────────────────
def fetch_stock(ticker: str, years: int = 5) -> pd.DataFrame:
    """Download daily price history for `ticker` over the last `years` years.

    Returns a DataFrame indexed by date with the standard yfinance columns.
    Cached locally as CSV so the script runs offline after the first call.
    """
    cache = DATA_DIR / f"{ticker}.csv"
    if cache.exists():
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        print(f"[data] Loaded cached data for {ticker} ({len(df)} rows)")
    else:
        end = datetime.today()
        start = end - timedelta(days=years * 365)
        df = yf.download(ticker, start=start, end=end, auto_adjust=True)
        df.to_csv(cache)
        print(f"[data] Downloaded {ticker} ({len(df)} rows) → {cache.name}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. Exploratory visualisations
# ─────────────────────────────────────────────────────────────────────────────
def plot_history(df: pd.DataFrame, ticker: str) -> Path:
    """Plot closing price + 50/200-day moving averages and daily-return distribution."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8),
                                   gridspec_kw={'height_ratios': [2, 1]})

    close = df["Close"]
    ax1.plot(close.index, close.values, label="Close", color="#1F4E79", linewidth=1.4)
    ax1.plot(close.rolling(50).mean(),  label="50-day MA",  color="#2E75B6", linewidth=1.2)
    ax1.plot(close.rolling(200).mean(), label="200-day MA", color="#C00000", linewidth=1.2)
    ax1.set_title(f"{ticker} — Closing Price & Moving Averages", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Price (USD)")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.3)

    daily_ret = close.pct_change().dropna() * 100
    ax2.hist(daily_ret, bins=80, color="#548235", edgecolor="black", alpha=0.7)
    ax2.axvline(0, color="black", linestyle="--", linewidth=0.8)
    ax2.set_title("Daily Returns Distribution (%)", fontsize=11)
    ax2.set_xlabel("Daily return (%)")
    ax2.set_ylabel("Frequency")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out = RESULTS_DIR / f"{ticker}_history.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] {out.name}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 3. Linear regression forecast (with honest framing)
# ─────────────────────────────────────────────────────────────────────────────
def linear_forecast(df: pd.DataFrame, ticker: str,
                    lookback_days: int = 180,
                    forecast_days: int = 30) -> dict:
    """Fit a linear regression to the last `lookback_days` of closing prices,
    project forward `forecast_days`, and produce diagnostic plot + metrics.

    The model is intentionally simple to expose its limitations — see README.
    """
    close = df["Close"].dropna()
    recent = close.iloc[-lookback_days:]

    # Feature: integer day index. Target: closing price.
    X_train = np.arange(len(recent)).reshape(-1, 1)
    y_train = recent.values

    model = LinearRegression()
    model.fit(X_train, y_train)

    # In-sample predictions (training fit)
    y_train_pred = model.predict(X_train)

    # Forecast the next `forecast_days` business days
    X_future = np.arange(len(recent), len(recent) + forecast_days).reshape(-1, 1)
    y_future = model.predict(X_future)

    future_dates = pd.bdate_range(
        start=recent.index[-1] + pd.Timedelta(days=1),
        periods=forecast_days,
    )

    metrics = {
        "ticker": ticker,
        "lookback_days": lookback_days,
        "forecast_days": forecast_days,
        "train_mae":  float(mean_absolute_error(y_train, y_train_pred)),
        "train_rmse": float(np.sqrt(mean_squared_error(y_train, y_train_pred))),
        "train_r2":   float(r2_score(y_train, y_train_pred)),
        "slope_per_day_usd": float(model.coef_[0]),
        "implied_annual_return_pct":
            float(model.coef_[0] * 252 / recent.values[0] * 100),
        "forecast_start_price": float(y_future[0]),
        "forecast_end_price":   float(y_future[-1]),
        "current_price":        float(close.iloc[-1]),
    }

    # Plot: history + fit + projection
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(close.index[-lookback_days * 2:],
            close.iloc[-lookback_days * 2:],
            label="Historical close", color="#1F4E79", linewidth=1.4)
    ax.plot(recent.index, y_train_pred,
            label=f"Linear fit ({lookback_days} d lookback)",
            color="#C00000", linewidth=2)
    ax.plot(future_dates, y_future,
            label=f"Linear forecast (next {forecast_days} d)",
            color="#C00000", linewidth=2, linestyle="--")
    ax.fill_between(future_dates, y_future * 0.92, y_future * 1.08,
                    color="#C00000", alpha=0.10,
                    label="Naive ±8% confidence band (illustrative)")
    ax.axvline(recent.index[-1], color="grey", linestyle=":", alpha=0.5)
    ax.set_title(
        f"{ticker} — Linear Regression Forecast\n"
        f"Train R² = {metrics['train_r2']:.3f}, "
        f"slope = ${metrics['slope_per_day_usd']:.3f}/day",
        fontsize=12, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out = RESULTS_DIR / f"{ticker}_forecast.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] {out.name}")
    metrics["plot_path"] = str(out)
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# 4. Walk-forward validation (the honest test)
# ─────────────────────────────────────────────────────────────────────────────
def walk_forward_eval(df: pd.DataFrame, ticker: str,
                      lookback_days: int = 180,
                      horizon_days: int = 30,
                      n_folds: int = 6) -> dict:
    """Slide a fixed-size lookback window through the data and, for each fold,
    forecast `horizon_days` ahead. Compare against the actual prices.

    This is the appropriate evaluation for a forecasting model — train/test
    splits with random shuffling are NOT valid for time series.
    """
    close = df["Close"].dropna()
    if len(close) < lookback_days + horizon_days * (n_folds + 1):
        raise ValueError("Not enough data for the requested fold setup")

    fold_metrics = []
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    # Place folds evenly through the second half of the history
    start_offset = len(close) - (lookback_days + horizon_days * n_folds)

    for i in range(n_folds):
        train_start = start_offset + i * horizon_days
        train_end = train_start + lookback_days
        test_end = train_end + horizon_days

        train = close.iloc[train_start:train_end]
        test  = close.iloc[train_end:test_end]

        if len(test) < horizon_days:
            break

        X_tr = np.arange(len(train)).reshape(-1, 1)
        m = LinearRegression().fit(X_tr, train.values)
        X_te = np.arange(len(train), len(train) + len(test)).reshape(-1, 1)
        y_pred = m.predict(X_te)

        mae  = mean_absolute_error(test.values, y_pred)
        rmse = np.sqrt(mean_squared_error(test.values, y_pred))
        # Direction accuracy: did we get the up/down right?
        actual_dir = np.sign(test.values[-1] - train.values[-1])
        pred_dir   = np.sign(y_pred[-1] - train.values[-1])
        dir_correct = (actual_dir == pred_dir)

        fold_metrics.append({
            "fold": i + 1,
            "train_period": f"{train.index[0].date()} → {train.index[-1].date()}",
            "test_period":  f"{test.index[0].date()} → {test.index[-1].date()}",
            "mae":  mae,
            "rmse": rmse,
            "rmse_pct_of_price": rmse / train.values[-1] * 100,
            "direction_correct": bool(dir_correct),
        })

        ax = axes[i]
        ax.plot(train.index, train.values, color="#1F4E79", label="Train", linewidth=1.3)
        ax.plot(test.index,  test.values,  color="#548235", label="Actual", linewidth=1.3)
        ax.plot(test.index,  y_pred,       color="#C00000", linestyle="--",
                label="Forecast", linewidth=1.3)
        ax.set_title(f"Fold {i+1}: RMSE = ${rmse:.2f} "
                     f"({rmse / train.values[-1] * 100:.1f}%)",
                     fontsize=10)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.suptitle(f"{ticker} — Walk-Forward Forecast Evaluation ({n_folds} folds)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = RESULTS_DIR / f"{ticker}_walkforward.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] {out.name}")

    n = len(fold_metrics)
    summary = {
        "n_folds": n,
        "mean_mae":  float(np.mean([f["mae"]  for f in fold_metrics])),
        "mean_rmse": float(np.mean([f["rmse"] for f in fold_metrics])),
        "mean_rmse_pct": float(np.mean([f["rmse_pct_of_price"] for f in fold_metrics])),
        "direction_accuracy": sum(f["direction_correct"] for f in fold_metrics) / n,
        "folds": fold_metrics,
    }
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# 5. Pipeline
# ─────────────────────────────────────────────────────────────────────────────
def run(ticker: str = "AAPL", years: int = 5,
        lookback: int = 180, forecast: int = 30) -> None:
    print(f"\n{'='*60}\nStock Forecast — {ticker}\n{'='*60}")
    df = fetch_stock(ticker, years)
    if df.empty:
        print(f"[error] No data returned for {ticker}.")
        return

    plot_history(df, ticker)
    forecast_metrics = linear_forecast(df, ticker, lookback, forecast)
    walk_metrics = walk_forward_eval(df, ticker, lookback, forecast, n_folds=6)

    print("\n" + "─" * 60 + "\nForecast (single window)\n" + "─" * 60)
    for k in ("train_r2", "train_mae", "train_rmse", "slope_per_day_usd",
              "implied_annual_return_pct", "current_price",
              "forecast_start_price", "forecast_end_price"):
        print(f"  {k:30} {forecast_metrics[k]:>10.3f}")

    print("\n" + "─" * 60 + "\nWalk-forward evaluation (the honest test)\n" + "─" * 60)
    print(f"  Folds tested:                  {walk_metrics['n_folds']}")
    print(f"  Mean MAE:                      ${walk_metrics['mean_mae']:.2f}")
    print(f"  Mean RMSE:                     ${walk_metrics['mean_rmse']:.2f} "
          f"({walk_metrics['mean_rmse_pct']:.1f}% of price)")
    print(f"  Directional accuracy:          {walk_metrics['direction_accuracy']*100:.1f}%")
    print("\n  Honest interpretation: a simple linear model captures local trend")
    print("  but is unsuitable for real trading — directional accuracy near 50%")
    print("  is no better than a coin flip for non-trending periods.")

    # Save metrics JSON
    import json
    with open(RESULTS_DIR / f"{ticker}_metrics.json", "w") as f:
        json.dump({"single_window": forecast_metrics, "walk_forward": walk_metrics},
                  f, indent=2, default=str)
    print(f"\n[ok] Metrics saved → results/{ticker}_metrics.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stock price forecast")
    parser.add_argument("--ticker",   default="AAPL",
                        help="Stock symbol (default: AAPL)")
    parser.add_argument("--years",    default=5, type=int,
                        help="Years of history (default: 5)")
    parser.add_argument("--lookback", default=180, type=int,
                        help="Days used to fit the linear model (default: 180)")
    parser.add_argument("--forecast", default=30, type=int,
                        help="Days to forecast forward (default: 30)")
    args = parser.parse_args()
    run(args.ticker, args.years, args.lookback, args.forecast)
