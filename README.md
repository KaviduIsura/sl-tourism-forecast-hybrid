# Forecasting Sri Lankan Tourist Arrivals via Hybrid LSTM–ML Ensemble Architectures Under Exogenous Shock Conditions

**Author:** S M K I Wijethunga (`KIC-BSCCSAI-251P-034`)  
**Programme:** BSc (Hons) in Computer Science with Artificial Intelligence — National Institute of Business Management (NIBM), Kandy Innovation Centre  
**Supervisor:** Prof. Yapa  

An end-to-end research and decision-support system for forecasting monthly international tourist arrivals to Sri Lanka (`2015–2025`) under compound exogenous shocks (the **2019 Easter Sunday Attacks**, the **2020–2021 COVID-19 Pandemic**, and the **2022 Economic & Sovereign Debt Crisis**). The system combines a **Deep LSTM** sequence model with an **Extra Trees** meta-learner, explains predictions with **TreeSHAP**, validates superiority via **Diebold-Mariano** hypothesis tests, and deploys inference through a **FastAPI** backend and **React + Vite** dashboard.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Dataset & Exploratory Measurements](#dataset--exploratory-measurements)
- [Model Specifications](#model-specifications)
- [Empirical Benchmarks & All Measurements](#empirical-benchmarks--all-measurements)
  - [1. Candidate ML Cross-Validation Benchmark (9 Models)](#1-candidate-ml-cross-validation-benchmark-9-models)
  - [2. Cross-Regime Out-of-Sample Evaluation](#2-cross-regime-out-of-sample-evaluation)
  - [3. Relative Error Reductions](#3-relative-error-reductions)
  - [4. Test-Set Residual Diagnostics](#4-test-set-residual-diagnostics)
  - [5. Diebold-Mariano Statistical Significance Tests](#5-diebold-mariano-statistical-significance-tests)
  - [6. TreeSHAP Feature Attribution (Global & Regime-Stratified)](#6-treeshap-feature-attribution-global--regime-stratified)
- [Generated Plots & Visual Artifacts](#generated-plots--visual-artifacts)
- [Full-Stack Decision-Support System](#full-stack-decision-support-system)
- [Project Structure](#project-structure)
- [Getting Started & Commands](#getting-started--commands)

---

## Architecture Overview

```mermaid
flowchart TD
    subgraph Data["1. Multi-Source Data (2015–2025, N = 132)"]
        D1["SLTDA Monthly Arrivals"] --> Prep["Preprocessing & Feature Engineering"]
        D2["CBSL USD/LKR Exchange Rate"] --> Prep
        D3["Google Trends: flights, hotels, visa"] --> Prep
        D4["Exogenous Shock Flag (0 / 1)"] --> Prep
    end

    subgraph Split["2. Chronological Partitioning"]
        Prep --> Train["Train: Jan 2015 – Dec 2021 (N = 84; 72 ml_ready)"]
        Prep --> Test["Test: Jan 2022 – Dec 2025 (N = 48: 12 Shock + 36 Stable)"]
    end

    subgraph Models["3. Two-Level Hybrid Stacking"]
        Train --> SARIMA["Baseline: SARIMA(2,1,0)(1,0,0)[12]"]
        Train --> LSTM["Level-0: LSTM Sequence Model (12x11 -> 32 -> 16 -> 1)"]
        LSTM --> LPred["lstm_pred"]
        Train --> Matrix["12-Feature Hybrid Matrix (11 Base + lstm_pred)"]
        LPred --> Matrix
        Matrix --> ET["Level-1 Meta-Learner: Extra Trees Regressor"]
    end

    subgraph Eval["4. Evaluation, Testing & Deployment"]
        SARIMA --> Bench["Cross-Regime Metrics + Diebold-Mariano Tests"]
        LSTM --> Bench
        ET --> Bench
        ET --> SHAP["TreeSHAP Interpretability"]
        ET --> API["FastAPI REST API + React Dashboard"]
        SHAP --> API
    end
```

---

## Dataset & Exploratory Measurements

The master dataset (`data/processed/tourism_dataset_final.csv`) contains **132 monthly observations** from **January 2015 to December 2025** (`18` columns), with **120 `ml_ready` rows** (`Jan 2016 – Dec 2025`) after dropping the first 12 months required to compute the 12-month seasonal lag (`arrivals_lag_12`) without synthetic imputation.

### Partitioning & Regime Breakdown

| Partition / Regime | Date Range | Total Months (`N`) | `ml_ready` Months | Description |
| :--- | :--- | :---: | :---: | :--- |
| **Full Dataset** | `2015-01` to `2025-12` | 132 | 120 | Complete 11-year multi-source series |
| **Training Set (`train`)** | `2015-01` to `2021-12` | 84 | 72 | Pre-crisis growth, Easter Attack (`1` mo), COVID-19 (`22` mos) |
| **Testing Set (`test`)** | `2022-01` to `2025-12` | 48 | 48 | Out-of-sample holdout (`12` Shock + `36` Stable months) |
| **Test — Shock Regime** | `2022-01` to `2022-12` | 12 | 12 | `shock_flag = 1` (`Economic Crisis`) |
| **Test — Stable Regime** | `2023-01` to `2025-12` | 36 | 36 | `shock_flag = 0` (Post-crisis recovery & normalization) |

- **Shock Flag Distribution (Full Dataset, `N = 132`):** `97` normal months (`73.48%`), `35` shock months (`26.52%` — `22` `COVID-19`, `12` `Economic Crisis`, `1` `Easter Attack`).

### Descriptive Statistics (`data/processed/tourism_dataset_final.csv`)

| Feature | Unit / Type | Mean | Std. Dev. | Min | Median | Max | Pearson `r` vs Arrivals |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `tourist_arrivals` | Headcount (Target) | 132,868.05 | 76,107.10 | 0.00 | 143,480.50 | 258,928.00 | `1.0000` |
| `usd_lkr_rate_monthly` | LKR per USD | 219.32 | 76.28 | 131.55 | 185.05 | 363.39 | `-0.1183` (`-0.7228` in 2022) |
| `gtrends_flights` | Index (`0–100`) | 16.20 | 11.39 | 5.00 | 14.00 | 80.00 | `+0.4760` |
| `gtrends_hotels` | Index (`0–100`) | 20.50 | 6.75 | 8.00 | 20.00 | 45.00 | `+0.6772` |
| `gtrends_visa` | Index (`0–100`) | 34.79 | 15.67 | 7.00 | 36.00 | 100.00 | `+0.6718` |
| `shock_flag` | Binary (`0` / `1`) | 0.27 | 0.44 | 0.00 | 0.00 | 1.00 | `-0.7916` |
| `arrivals_lag_1` | Headcount (`t - 1`) | 131,905.76 | 75,588.85 | 0.00 | 143,374.00 | 253,169.00 | `+0.8827` |
| `arrivals_lag_3` | Headcount (`t - 3`) | 131,019.81 | 75,777.60 | 0.00 | 143,039.00 | 253,169.00 | `+0.5953` |
| `arrivals_lag_12` | Headcount (`t - 12`) | 126,467.18 | 75,818.77 | 0.00 | 136,137.00 | 253,169.00 | `+0.6415` |
| `arrivals_rolling_mean_3` | Headcount (3-mo MA) | 131,812.70 | 71,349.02 | 0.00 | 150,526.17 | 249,813.67 | `+0.9182` |
| `month_sin` | `sin(2π · m / 12)` | — | — | `-1.00` | — | `+1.00` | — |
| `month_cos` | `cos(2π · m / 12)` | — | — | `-1.00` | — | `+1.00` | — |

> **Data Leakage Prevention:** `MinMaxScaler` instances (`models/scaler_X.pkl` and `models/scaler_y.pkl`) are fitted **exclusively on the training split** (`2016–2021`, `N = 72`).

---

## Model Specifications

| Model | Artifact | Verified Configuration |
| :--- | :--- | :--- |
| **SARIMA (Baseline)** | `models/sarima_model.pkl` | `SARIMA(2, 1, 0)(1, 0, 0)[12]`, `AIC = 1964.591` (selected via `pmdarima.auto_arima` stepwise search) |
| **LSTM (Level-0 Deep Learner)** | `models/lstm_model.keras` | Input `(None, 12, 11)` → `LSTM(32, tanh)` (`5,632` params) → `Dropout(0.2)` → `Dense(16, relu)` (`528` params) → `Dense(1)` (`17` params); **6,177 trainable params** (`18,533` total incl. Adam optimizer state); MSE loss, `EarlyStopping(patience=15)` |
| **Hybrid Ensemble (Level-1 Meta-Learner)** | `models/hybrid_model.joblib` | `ExtraTreesRegressor(n_estimators=100, max_depth=4, min_samples_split=2, min_samples_leaf=1, max_features=1.0, criterion='squared_error', random_state=42)` trained on the 12-feature hybrid matrix (`11 base + lstm_pred`) |

> **Note on Production Pipeline Scripts:** `scripts/train_pipeline.py` and `backend/model_loader.py` support automated retraining and live inference with `LOOKBACK = 24` and `ExtraTreesRegressor(n_estimators=300, max_depth=6)` if re-run from scratch, whereas the serialized research benchmark artifacts in `models/` correspond to the configurations above.

---

## Empirical Benchmarks & All Measurements

### 1. Candidate ML Cross-Validation Benchmark (9 Models)

Evaluated on the training partition (`ml_ready = 1`) using **5-fold `TimeSeriesSplit`** forward-chaining cross-validation (`results/metrics/candidate_comparison.csv`):

| Rank | Model | Mean Val RMSE | Std Val RMSE | Mean Val MAE | Std Val MAE |
| :---: | :--- | ---: | ---: | ---: | ---: |
| **1** | **Extra Trees** *(Selected Winner)* | **36,845.70** | 24,739.98 | **30,834.85** | 22,945.47 |
| 2 | XGBoost | 38,870.58 | 20,575.95 | 31,415.89 | 19,842.03 |
| 3 | ElasticNet | 42,373.84 | 7,745.08 | 35,324.57 | 4,898.59 |
| 4 | Random Forest | 43,422.26 | 32,781.75 | 35,837.49 | 29,977.02 |
| 5 | CatBoost | 45,191.36 | 33,264.87 | 38,190.26 | 31,996.08 |
| 6 | Gradient Boosting | 47,647.69 | 33,037.84 | 37,794.39 | 30,128.50 |
| 7 | HistGradientBoosting | 61,395.89 | 32,052.88 | 53,840.11 | 29,162.49 |
| 8 | LightGBM | 62,663.26 | 31,838.35 | 55,134.04 | 28,794.04 |
| 9 | SVR (RBF) | 92,944.53 | 51,718.48 | 86,741.92 | 51,668.21 |

---

### 2. Cross-Regime Out-of-Sample Evaluation

Evaluated across the 48-month out-of-sample test horizon (`2022–2025`), stratified into **Full Test (`N = 48`)**, **Stable Regime (`N = 36`)**, and **Shock Regime (`N = 12`)** (`results/metrics/model_comparison.csv`):

| Regime | `N` | Model | RMSE | MAE | MAPE (%) | $R^2$ |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: |
| **Full Test (2022–2025)** | 48 | **Hybrid Ensemble (Proposed)** | **36,776.32** | **28,574.30** | **24.24%** | **+0.6657** |
| Full Test (2022–2025) | 48 | SARIMA (Baseline) | 50,850.35 | 40,564.83 | 38.68% | +0.3609 |
| Full Test (2022–2025) | 48 | LSTM (Deep Learning) | 114,074.57 | 100,593.41 | 68.61% | -2.2165 |
| **Stable Regime (2023–2025)** | 36 | **Hybrid Ensemble (Proposed)** | **40,882.36** | **32,626.83** | **18.97%** | **+0.3189** |
| Stable Regime (2023–2025) | 36 | SARIMA (Baseline) | 53,985.65 | 41,853.32 | 22.59% | -0.1877 |
| Stable Regime (2023–2025) | 36 | LSTM (Deep Learning) | 129,037.93 | 121,675.14 | 73.49% | -5.7853 |
| **Shock Regime (2022 Crisis)** | 12 | **Hybrid Ensemble (Proposed)** | **19,896.93** | **16,416.73** | **40.07%** | **+0.4437** |
| Shock Regime (2022 Crisis) | 12 | SARIMA (Baseline) | 39,996.02 | 36,699.34 | 86.96% | -1.2479 |
| Shock Regime (2022 Crisis) | 12 | LSTM (Deep Learning) | 45,822.18 | 37,348.22 | 54.00% | -1.9506 |

---

### 3. Relative Error Reductions

| Comparison | Cohort | RMSE Reduction | MAE Reduction | MAPE Reduction (pp) |
| :--- | :--- | :---: | :---: | :---: |
| **Hybrid vs. SARIMA** | Full Test (`N = 48`) | **27.68%** | **29.56%** | **-14.44 pp** |
| **Hybrid vs. LSTM** | Full Test (`N = 48`) | **67.76%** | **71.59%** | **-44.37 pp** |
| **Hybrid vs. SARIMA** | Stable Regime (`N = 36`) | **24.27%** | **22.04%** | **-3.62 pp** |
| **Hybrid vs. LSTM** | Stable Regime (`N = 36`) | **68.32%** | **73.19%** | **-54.52 pp** |
| **Hybrid vs. SARIMA** | Shock Regime (`N = 12`) | **50.25%** | **55.27%** | **-46.89 pp** |
| **Hybrid vs. LSTM** | Shock Regime (`N = 12`) | **56.58%** | **56.04%** | **-13.93 pp** |

---

### 4. Test-Set Residual Diagnostics

Computed over `e_t = actual - predicted` across the 48 test months (`results/metrics/*_predictions.csv`):

| Model | Mean Residual | Std. Dev. Residual | Min Residual | Max Residual |
| :--- | ---: | ---: | ---: | ---: |
| **Hybrid Ensemble** | +21,289.1 | **30,305.2** | **-33,124.3** | **+87,682.1** |
| **SARIMA (Baseline)** | +15,824.3 | 48,836.9 | -59,036.9 | +115,811.6 |
| **LSTM (Deep Learning)** | +100,593.4 | 54,364.9 | +1,266.1 | +204,313.1 |

---

### 5. Diebold-Mariano Statistical Significance Tests

Squared-error loss differential tests comparing benchmark models against the **Hybrid Ensemble** (`results/metrics/diebold_mariano_tests.csv`):

| Comparison | Evaluation Cohort | Mean Loss Differential | DM Statistic | `p`-value | Statistically Significant? |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **SARIMA vs. Hybrid Ensemble** | Shock Regime (`N = 12`) | 1,316,073,006.41 | **+4.1285** | **0.00168** | **Yes (`p < 0.01`)** |
| **LSTM vs. Hybrid Ensemble** | Shock Regime (`N = 12`) | 921,546,953.58 | **+2.7548** | **0.01873** | **Yes (`p < 0.05`)** |
| **LSTM vs. Hybrid Ensemble** | Full Test (`N = 48`) | 1,096,079,932.92 | **+2.3840** | **0.02121** | **Yes (`p < 0.05`)** |
| **SARIMA vs. Hybrid Ensemble** | Full Test (`N = 48`) | 697,471,751.25 | +1.7456 | 0.08742 | No (`p >= 0.05`, marginal `p < 0.10`) |

---

### 6. TreeSHAP Feature Attribution (Global & Regime-Stratified)

Exact Shapley attributions computed via `shap.TreeExplainer` over the 48-month test horizon (`results/metrics/shap_importance.csv`):

| Rank | Feature | Mean `\|SHAP\|` (Full Test, `N = 48`) | Mean `\|SHAP\|` (Shock, `N = 12`) | Mean `\|SHAP\|` (Stable, `N = 36`) |
| :---: | :--- | ---: | ---: | ---: |
| 1 | `gtrends_hotels` | **23,827.95** | **21,993.24** | **24,439.52** |
| 2 | `gtrends_visa` | 11,066.38 | 4,009.29 | 13,418.75 |
| 3 | `gtrends_flights` | 9,654.91 | 9,142.29 | 9,825.78 |
| 4 | `usd_lkr_rate_monthly` | 8,302.29 | 6,311.36 | 8,965.94 |
| 5 | `arrivals_lag_12` | 7,958.94 | 6,032.77 | 8,600.99 |
| 6 | `arrivals_rolling_mean_3` | 7,016.43 | 9,892.99 | 6,057.58 |
| 7 | `arrivals_lag_1` | 5,838.56 | 6,186.80 | 5,722.48 |
| 8 | `shock_flag` | 3,620.49 | 5,601.56 | 2,960.13 |
| 9 | `month_cos` | 2,661.83 | 2,147.94 | 2,833.13 |
| 10 | `arrivals_lag_3` | 1,739.91 | 1,954.01 | 1,668.55 |
| 11 | `lstm_pred` | 1,141.58 | 1,215.30 | 1,117.01 |
| 12 | `month_sin` | 878.01 | 684.92 | 942.38 |

> **Backend API Snapshot:** `backend/data/shap_importance.csv` stores the production ranking served by `/shap-importance` (top 4: `gtrends_hotels` = `22,872.90`, `gtrends_visa` = `16,909.47`, `arrivals_lag_12` = `15,792.41`, `shock_flag` = `15,167.97`), while live per-request local SHAP attributions are computed dynamically via `shap.TreeExplainer` inside `POST /predict`.

---

## Generated Plots & Visual Artifacts

| Category | File | Description |
| :--- | :--- | :--- |
| **EDA** | `results/plots/01_arrivals_timeseries.png` | Monthly arrivals (2015–2025) with shaded shock periods |
| **EDA** | `results/plots/02_seasonal_decomposition.png` | Additive seasonal decomposition (`period = 12`) |
| **EDA** | `results/plots/03_correlation_heatmap.png` | Pearson correlation matrix across features and lags |
| **EDA** | `results/plots/04_exogenous_overlays.png` | Dual-axis overlays: arrivals vs USD/LKR and Google Trends |
| **EDA** | `results/plots/05_acf_pacf.png` | ACF and PACF diagnostic plots (36 lags) |
| **EDA** | `results/plots/06_monthly_seasonality.png` | Monthly seasonality boxplots across non-shock periods |
| **Modeling** | `results/plots/07_sarima_forecast.png` | SARIMA baseline forecast with 95% confidence intervals |
| **Modeling** | `results/plots/lstm_training_loss.png` | LSTM training/validation MSE convergence curve |
| **Modeling** | `results/plots/lstm_forecast.png` | Standalone LSTM out-of-sample predictions |
| **Modeling** | `results/plots/candidate_models_cv.png` | 5-fold `TimeSeriesSplit` RMSE comparison across 9 ML models |
| **Modeling** | `results/plots/hybrid_forecast.png` | Hybrid Stacking Ensemble forecast trajectory |
| **Evaluation** | `results/plots/08_forecast_comparison.png` | Actual vs SARIMA vs LSTM vs Hybrid forecast comparison |
| **Evaluation** | `results/plots/09_error_analysis.png` | Residual error decomposition and APE tracking |
| **XAI (SHAP)** | `results/shap/shap_summary.png` | Global TreeSHAP beeswarm plot (`N = 48`) |
| **XAI (SHAP)** | `results/shap/shap_shock_periods.png` | Shock regime TreeSHAP attribution (`N = 12`) |
| **XAI (SHAP)** | `results/shap/shap_stable_periods.png` | Stable regime TreeSHAP attribution (`N = 36`) |

---

## Full-Stack Decision-Support System

### FastAPI REST Endpoints (`backend/main.py`)

| Method | Route | Description |
| :---: | :--- | :--- |
| `GET` | `/` | Health check, API version (`1.0.0`), and loaded artifact status |
| `POST` | `/predict` | 12-feature hybrid forecast, regime label, 80%/95% prediction intervals (`σ_stable = 24,150.0`, `σ_shock = 46,800.0`), and local SHAP attributions |
| `POST` | `/simulate` | Counterfactual shock simulation (override `shock_flag`, USD/LKR `%` change, Google Trends `%` change) |
| `GET` | `/history` | Canonical monthly time-series dataset (`2015–2025`, `132` records) |
| `GET` | `/history/summary` | Aggregate statistics, peak arrival date, and shock/stable month counts |
| `GET` | `/shap-importance` | Ranked global SHAP feature attributions |
| `GET` | `/models/info` | Active model metadata, feature manifest, and candidate tournament results |
| `GET` | `/metrics` | Cross-regime benchmarking metrics (`SARIMA`, `LSTM`, `Hybrid Ensemble`) |

Interactive OpenAPI documentation is available at `/docs` (Swagger UI) and `/redoc`.

### Interactive Dashboard (`frontend/src/App.jsx`)

Built with **React 19**, **Vite 8**, and **Lucide Icons** (`frontend/package.json`), featuring:
- Interactive 10-year historical & forecast comparison chart with toggleable series (`Actual`, `Hybrid`, `SARIMA`, `LSTM`) and shaded shock windows.
- 12-feature forecast & policy scenario simulator with preset regimes (*Peak Winter Season*, *2022 Crisis Re-play*, *Monsoon Low*, *2026 Normal Baseline*).
- Real-time local & global SHAP feature attribution panel.
- Automatic fallback to pre-bundled research telemetry (`frontend/src/data/staticData.js`) when offline.

---

## Project Structure

```text
sl-tourism-forecast-hybrid/
├── backend/
│   ├── data/                   # historical.csv, shap_importance.csv
│   ├── main.py                 # FastAPI application & routes
│   ├── model_loader.py         # Singleton ModelManager, live LSTM inference & SHAP
│   ├── schemas.py              # Pydantic request/response contracts
│   └── requirements.txt        # Backend dependencies
├── data/
│   ├── raw/                    # Dataset.xlsx, google_trends.csv, cbsl_exchange_rates.csv
│   └── processed/              # tourism_dataset_final.csv (132 x 18)
├── docs/                       # FINAL_RESEARCH_REPORT.md, DOCX, proposals, references
├── frontend/                   # React + Vite interactive decision dashboard
├── models/                     # sarima_model.pkl, lstm_model.keras, hybrid_model.joblib, scalers
├── notebooks/                  # 01_data_prep.ipynb ... 08_shap_analysis.ipynb
├── results/
│   ├── metrics/                # CSV metrics, predictions, DM tests, SHAP tables
│   ├── plots/                  # EDA, modeling, and evaluation figures
│   └── shap/                   # Global & regime-stratified SHAP beeswarm plots
├── scripts/                    # Notebook builders, train_pipeline.py, DOCX converter
├── tests/
│   └── test_production_ml.py   # End-to-end ML & FastAPI endpoint test suite
├── PHASES_MASTER_GUIDE.md      # Phase-by-phase development tracker
├── requirements.txt            # Full research & ML environment dependencies
└── README.md
```

---

## Getting Started & Commands

### 1. Install Python Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Automated Tests

```bash
python3 -m unittest tests/test_production_ml.py -v
```

### 3. Retrain the Production Hybrid Pipeline (Optional)

```bash
python3 scripts/train_pipeline.py --epochs 150 --batch-size 16 --evaluate
```

### 4. Start the FastAPI Backend

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

API docs will be live at `http://localhost:8000/docs`.

### 5. Start the React + Vite Frontend

```bash
cd frontend
npm install
npm run dev
```

Dashboard will be live at `http://localhost:5173`.
