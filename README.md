# COVID-19 Data Analytics — Spread Analysis & Forecasting

Time-series epidemiological analysis and **ARIMA(2,1,2)** forecasting pipeline across **10 Indian states** (March 2020 – December 2021, **6,710 daily records**).

**Author:** Saurabh Shukla ([GitHub](https://github.com/Mohit9758002243) · [LinkedIn](https://www.linkedin.com/in/saurabh-shukla-ab7a81137))

---

## Visual Overview & Forecast Performance

![ARIMA(2,1,2) Forecast Overview](assets/arima_forecast_overview.svg)

---

## Statistical & Forecasting Workflow

```mermaid
flowchart LR
    A["6,710 Daily Records<br/>(10 Indian States · Mar 2020–Dec 2021)"] --> B["Cleaning & Validation<br/>(Pandas, NumPy, SciPy)"]
    B --> C["ADF Stationarity Test<br/>(Raw p = 0.232 → Non-Stationary)"]
    C --> D["1st-Order Differencing (d=1)<br/>(ADF p < 0.001 → Stationary)"]
    D --> E["ARIMA(2,1,2) Model<br/>(30-Day Forecast + 95% CI)"]
    E --> F["Evaluation & Visuals<br/>(MAPE: 8–12% · State Heatmaps)"]
```

---

## Key Verified Findings

| Metric / Diagnostic | Verified Result | Notes |
| :--- | :--- | :--- |
| **Dataset Scope** | 6,710 daily records | Across 10 Indian states (Mar 2020 – Dec 2021) |
| **ADF Stationarity** | `p = 0.232` → `p < 0.001` | Confirmed stationarity after 1st-order differencing |
| **Forecast Model** | `ARIMA(2,1,2)` | 30-day out-of-sample horizon with 95% CI |
| **Held-Out Test MAPE** | **8–12%** | Improved from **30%+** baseline via refinement |
| **Wave 2 Severity** | **2.6×** more severe | Compared against Wave 1 caseloads |
| **Case Fatality Rate** | **1.72%** | Aggregate verified CFR |

---

## Repository Structure

```text
covid19-spread-analysis-forecasting/
├── assets/
│   └── arima_forecast_overview.svg
├── notebooks/
│   └── COVID19_Spread_Analysis_Forecasting.ipynb   # ADF, ARIMA(2,1,2) & CI plots
├── src/
│   └── forecast_pipeline.py                        # Reproducible Python CLI pipeline
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Open Jupyter Notebook
jupyter notebook notebooks/COVID19_Spread_Analysis_Forecasting.ipynb

# Or run via CLI (pass --data path/to/csv, or omit for synthetic demo)
python src/forecast_pipeline.py
```
