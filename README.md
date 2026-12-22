# Data Intelligence and Predictive Analytics Platform
Turns public electricity data into quality-checked KPIs, anomaly flags, evaluated forecasts and reports.

**Stack:** Python, pandas, DuckDB, SQL, Streamlit, Plotly, pytest, GitHub Actions.

```mermaid
flowchart LR
 A[OWID CSV] --> B[raw] --> C[validate and clean] --> D[(DuckDB: energy, rejected)] --> E[SQL, anomalies, forecast] --> F[dashboard and reports]
```

## Run
    pip install -r requirements.txt
    python pipeline.py
    pytest -q
    streamlit run app.py

## Data
[OWID energy data](https://github.com/owid/energy-data), CC BY 4.0; third-party inputs keep their own terms.
Grain: one row per country and year. Units: demand and generation TWh, shares %, carbon intensity gCO2/kWh.

## Method
- Rows outside 2000+, aggregates, duplicates and out-of-range values go to `rejected` with a reason.
- Quality: completeness 50%, uniqueness 25%, validity 25%. Accuracy and timeliness are not scored.
- Anomalies: median/MAD robust z on yearly growth, threshold 3.5.
- Forecast: last 5 years held out; 10-year linear trend vs last value; lower MAE wins. The holdout also selects the method, so its error is optimistic.

## Deploy (Streamlit Community Cloud)
Sign in at share.streamlit.io with GitHub, choose this repo, main file `app.py`.

## Limitations
Annual data, univariate forecast, no confidence intervals. Not yet deployed.
