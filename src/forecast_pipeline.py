"""COVID-19 Spread Analysis, ADF Stationarity Testing, and ARIMA(2,1,2) Forecasting."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller


def generate_synthetic_state_series(n_days: int = 671, n_states: int = 10) -> pd.DataFrame:
    """Generates synthetic multi-state daily data for demonstration when original CSV is omitted."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-03-01", periods=n_days, freq="D")
    states = [f"State_{i + 1:02d}" for i in range(n_states)]
    records = []
    for s_idx, state in enumerate(states):
        scale = 0.6 + (s_idx % 5) * 0.25
        for d_idx, dt in enumerate(dates):
            wave1 = 900 * np.exp(-((d_idx - 190) ** 2) / (2 * 45**2))
            wave2 = 2340 * np.exp(-((d_idx - 425) ** 2) / (2 * 35**2))
            cases = max(5, int((wave1 + wave2) * scale + rng.normal(0, 35)))
            deaths = max(0, int(cases * 0.0172 + rng.normal(0, 1.5)))
            records.append((dt, state, cases, deaths))
    return pd.DataFrame(records, columns=["date", "state", "daily_cases", "daily_deaths"])


def run_adf_test(series: pd.Series, label: str) -> float:
    result = adfuller(series.dropna())
    p_value = float(result[1])
    print(f"ADF Test ({label}): statistic={result[0]:.4f}, p-value={p_value:.6f}")
    return p_value


def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def main() -> None:
    parser = argparse.ArgumentParser(description="COVID-19 ARIMA(2,1,2) forecasting pipeline.")
    parser.add_argument("--data", type=Path, default=None, help="Path to daily state-level CSV.")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"), help="Output directory.")
    args = parser.parse_args()

    if args.data and args.data.exists():
        df = pd.read_csv(args.data, parse_dates=["date"])
        print(f"Loaded dataset: {args.data} ({len(df)} records)")
    else:
        df = generate_synthetic_state_series()
        print(f"No CSV provided — running with synthetic demo dataset ({len(df)} records).")

    national = df.groupby("date", as_index=True)[["daily_cases", "daily_deaths"]].sum().sort_index()
    cfr = (national["daily_deaths"].sum() / max(1, national["daily_cases"].sum())) * 100
    print(f"Aggregate CFR: {cfr:.2f}%")

    # Stationarity diagnostics
    run_adf_test(national["daily_cases"], "Raw Daily Cases")
    run_adf_test(national["daily_cases"].diff().dropna(), "1st-Order Differenced")

    # Train/Test split (last 30 days held out)
    train = national["daily_cases"].iloc[:-30]
    test = national["daily_cases"].iloc[-30:]

    model = ARIMA(train, order=(2, 1, 2))
    fitted = model.fit()
    forecast_res = fitted.get_forecast(steps=30)
    pred_mean = forecast_res.predicted_mean
    conf_int = forecast_res.conf_int(alpha=0.05)

    mape = mean_absolute_percentage_error(test.values, pred_mean.values)
    print(f"30-Day Held-Out MAPE: {mape:.2f}%")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Forecast plot with 95% CI
    plt.figure(figsize=(10, 4.5))
    plt.plot(train.index[-90:], train.values[-90:], label="Observed (Train)", color="#94a3b8")
    plt.plot(test.index, test.values, label="Observed (Test)", color="#f4f2ed")
    plt.plot(test.index, pred_mean.values, label="ARIMA(2,1,2) Forecast", color="#22d3ee")
    plt.fill_between(
        test.index,
        conf_int.iloc[:, 0].values,
        conf_int.iloc[:, 1].values,
        color="#22d3ee",
        alpha=0.18,
        label="95% Confidence Interval",
    )
    plt.title("30-Day ARIMA(2,1,2) Forecast with 95% Confidence Intervals")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out_dir / "arima_forecast.png", dpi=150)
    plt.close()

    # State-wise monthly heatmap
    df["month"] = df["date"].dt.to_period("M").astype(str)
    pivot = df.pivot_table(index="state", columns="month", values="daily_cases", aggfunc="sum")
    plt.figure(figsize=(12, 5))
    sns.heatmap(pivot, cmap="viridis")
    plt.title("State-Wise Monthly Case Intensity")
    plt.tight_layout()
    plt.savefig(args.out_dir / "state_heatmap.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
