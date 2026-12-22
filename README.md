# Hanoi 7-Day Air Quality Forecast (PM2.5 & AQI)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?logo=scikit-learn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Optional%20LSTM-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end **Machine Learning & Deep Learning** time-series project that forecasts daily average **PM2.5** and **US EPA AQI** in Hanoi for the next **7 days (`t+1` → `t+7`)**, complete with uncertainty quantification and a zero-dependency interactive web app.

---

## Key Features

- **Automated Data Ingestion**: Fetches free hourly air quality & weather data from **Open-Meteo APIs** (no API key required), with an offline realistic synthetic generator (`--synthetic`) for reproducibility and testing.
- **Leak-Free Feature Engineering (57 features)**:
  - Pollutant lags (`1, 2, 3, 7, 14` days) & rolling stats (mean, std, min, max)
  - Cyclical calendar encodings (`sin/cos` for day of week, month, day of year)
  - Meteorological domain features: orthogonal wind vectors (`wind_u`, `wind_v`), `stagnation_index = humidity / (wind_speed + 1)`, diurnal temperature range, and cumulative 3-day / 7-day rainfall
- **Rigorous Chronological Evaluation**:
  - 3-way time-ordered split (**Train 65% / Validation 15% / Test 20%**) — zero random shuffling or test leakage
  - **4-fold `TimeSeriesSplit` CV** on `Train + Val`
  - Domain-specific **Unhealthy-Day Recall** (`PM2.5 ≥ 55.5 µg/m³`, US EPA 2024 threshold) alongside RMSE, MAE, R², and MAPE
- **Diverse Model Suite & Ensembling**:
  - Baselines: Persistence, 7-Day Moving Average
  - Tabular ML: Ridge Regression, Random Forest, HistGradientBoosting *(auto-includes LightGBM & XGBoost if installed)*
  - Neural Net / DL: Multi-Layer Perceptron (`MLPRegressor`) + optional **PyTorch LSTM** sequence-to-multi-horizon (`seq_len=14 → 7 days`)
  - **Weighted Ensemble** with non-negative `SLSQP` weights optimized strictly on the validation split
- **Uncertainty Quantification**: Conformal residual-based **80% prediction intervals (`P10–P90`)** per forecast horizon.
- **Interactive Web App**: Standalone Python server + modern dark-mode dashboard featuring a **live What-If Weather Simulator**, Actual vs. Predicted toggle (`t+1` / `t+7`), feature importances, and sortable model benchmarks.

---

## Project Structure

```text
hanoi-air-quality-forecast/
├── app/
│   ├── server.py              # Lightweight Python API server (GET /api/dashboard, POST /api/simulate)
│   ├── index.html             # Standalone interactive dashboard (zero extra JS/CSS deps)
│   └── streamlit_app.py       # Optional Streamlit dashboard
├── data/
│   ├── raw/                   # Hourly raw CSV (gitignored)
│   └── processed/             # Daily engineered feature dataset (gitignored)
├── models/                    # Saved .joblib / .pt artifacts & feature_importance_t1.csv
├── notebooks/
│   └── 01_eda_guide.md        # Step-by-step EDA checklist
├── outputs/                   # Metrics, CV scores, test predictions & 7-day forecast CSV/JSON
├── src/
│   ├── aqi.py                 # US EPA PM2.5 -> AQI conversion (2024 breakpoints)
│   ├── config.py              # Coordinates, API URLs, constants & paths
│   ├── fetch_data.py          # Open-Meteo API fetcher + synthetic fallback
│   ├── features.py            # Daily aggregation & leak-free feature engineering
│   ├── train_ml.py            # Standalone baseline & ML trainer
│   ├── train_dl.py            # MLP Neural Net & optional PyTorch LSTM
│   ├── train_ensemble.py      # 3-way split, CV, log1p wrapper, ensemble & P10-P90 intervals
│   ├── evaluate.py            # Regression + Unhealthy-day recall metrics
│   ├── predict.py             # 7-day ahead forecast generator
│   └── weather_forecast.py    # Helper to fetch 7-day future weather covariates (Open-Meteo)
├── run_pipeline.py            # Single entry-point to run the entire pipeline
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
# Optional: enable PyTorch LSTM
pip install torch
```

### 2. Run the end-to-end pipeline
```bash
# Download 3 years of REAL Hanoi data from Open-Meteo and train all models
python run_pipeline.py --days 1095

# Or run offline with realistic synthetic demo data
python run_pipeline.py --synthetic

# Ablation flag: disable log1p target transform
python run_pipeline.py --no-log
```

### 3. Launch the interactive web app
```bash
python app/server.py
```
Then open **`http://127.0.0.1:8050`** in your browser.

*(Optional)* If you have Streamlit installed:
```bash
streamlit run app/streamlit_app.py
```

---

## Benchmark Results (Synthetic Demo Run)

> Results below are from an offline 730-day synthetic demo run (`train=460`, `val=107`, `test=142` days) with `log1p=True` to verify the pipeline end-to-end. Re-run `python run_pipeline.py --days 1095` to generate results on live Open-Meteo data.

| Model | Overall RMSE | Overall MAE | R² | MAPE (%) | Unhealthy Recall |
|---|---:|---:|---:|---:|---:|
| **HistGradientBoosting** | **10.268** | 6.201 | **0.744** | 25.48 | 0.267 |
| **Weighted Ensemble** *(74% RF + 26% Ridge)* | 10.344 | **6.063** | 0.740 | **24.98** | 0.256 |
| Random Forest | 10.371 | 6.190 | 0.739 | 24.83 | 0.244 |
| Ridge Regression | 10.855 | 6.439 | 0.714 | 28.57 | 0.311 |
| Baseline (7-Day MA) | 11.584 | 7.034 | 0.674 | 29.49 | 0.078 |
| Baseline (Persistence) | 14.547 | 8.960 | 0.486 | 36.76 | 0.222 |
| Neural Net (MLP, `log1p`) | 14.596 | 9.105 | 0.482 | 34.54 | 0.578 |

### Ablation: Raw vs. `log1p` Target Transform

| Model | Raw RMSE | Raw MAE | `log1p` RMSE | `log1p` MAE |
|---|---:|---:|---:|---:|
| Ridge Regression | **10.404** | 6.603 | 10.855 | **6.439** |
| Random Forest | **10.223** | 6.251 | 10.369 | **6.190** |
| HistGradientBoosting | **10.183** | 6.346 | 10.289 | **6.203** |
| Neural Net (MLP) | **10.051** | **6.243** | 14.596 | 9.105 |

**Key Takeaways**:
- `Weighted Ensemble` achieves the lowest **MAE** by combining complementary linear and tree-based models.
- `log1p` improves **MAE** for linear and tree models, while raw targets yield better **RMSE** (especially for MLP).
- Seasonal distribution shift between summer/autumn validation and winter test spikes highlights the need for **3+ years of real data** so validation covers full winter pollution episodes for accurate conformal interval calibration.

---

## Free Public Data Sources

| Source | Data Provided | API Key | Notes |
|---|---|---|---|
| **Open-Meteo Air Quality** *(integrated)* | Hourly `pm2_5`, `pm10`, `co`, `no2`, `so2`, `o3` | No | Free, global, coordinate-based |
| **Open-Meteo Weather Archive** *(integrated)* | Temperature, humidity, rain, pressure, wind speed & direction | No | Multi-year historical coverage |
| **Open-Meteo Forecast** *(`src/weather_forecast.py`)* | 7-day future weather forecast | No | Ideal future covariates for `t+1..t+7` |
| **OpenAQ v3** | Ground monitoring stations in Hanoi | Free key | Good for real-sensor validation |
| **WAQI / AQICN** | Real-time & historical station AQI | Free token | Great for live monitoring demos |
| **NASA FIRMS** *(advanced)* | Active fire / crop-burning hotspots | Free key | Explains sudden regional haze spikes |

---

## Future Improvements

- Merge `src/weather_forecast.py` output as **known future covariates** for each horizon (`t+1..t+7`).
- Train and validate on **3+ years of real Open-Meteo + OpenAQ ground-station data**.
- Add **Optuna** hyperparameter tuning inside `TimeSeriesSplit` CV and test residual target learning (`y(t+h) - y(t)`).
- Benchmark **PyTorch LSTM / GRU** against **LightGBM / XGBoost** on hourly sequences.

---

## Resume / CV Summary

> **Hanoi 7-Day Air Quality Forecasting (Python, scikit-learn, PyTorch, JavaScript)**
> - Built an end-to-end time-series pipeline integrating Open-Meteo air quality and weather APIs with 57 leak-free lag, rolling, cyclical, and meteorological features (`u/v` wind vectors, stagnation index).
> - Evaluated baselines, Ridge, Random Forest, HistGradientBoosting, MLP, and a validation-optimized Weighted Ensemble using a 3-way chronological split and 4-fold `TimeSeriesSplit` CV, reporting RMSE, MAE, R², MAPE, and Unhealthy-day recall (`PM2.5 ≥ 55.5 µg/m³`).
> - Calibrated conformal 80% prediction intervals (`P10–P90`) and conducted a `raw` vs. `log1p` target-transform ablation study.
> - Built a standalone interactive web dashboard with a live What-If weather simulator, test-set error visualization, and feature importance explorer.

---

## License

This project is released under the [MIT License](https://opensource.org/licenses/MIT).
