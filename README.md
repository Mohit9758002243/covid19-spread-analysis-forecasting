# COVID-19 Data Analytics — Spread Analysis & Forecasting

Time-series epidemiological analysis and **ARIMA(2,1,2)** forecasting pipeline across **10 Indian states** (March 2020 – December 2021, 6,710 daily records).

**Author:** Saurabh Shukla ([GitHub](https://github.com/Mohit9758002243))

---

## Methodology & Verified Results

- **Dataset Scope**: 6,710 daily records across 10 Indian states (March 2020 – December 2021)
- **Stationarity Diagnostics**: Augmented Dickey-Fuller (ADF) unit-root test (`p = 0.232` non-stationary → first-order differencing → `p < 0.001` stationary)
- **Forecasting Model**: `ARIMA(2,1,2)` generating **30-day forecasts** with **95% confidence intervals**
- **Accuracy Improvement**: Systematic statistical refinement reduced held-out test **MAPE from 30%+ down to 8–12%**
- **Epidemiological Insights**:
  - **Wave 2** was **2.6× more severe** than Wave 1
  - **Case Fatality Rate (CFR)**: **1.72%**
- **Visualizations**: State-wise severity heatmaps, wave comparisons, and forecast vs actual charts with 95% confidence bands

---

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run with your CSV dataset or omit --data to run the synthetic time-series demo
python src/forecast_pipeline.py
```
