# AGENTS.md — Medallion MLOps & Store Sales Forecasting Pipeline

This document serves as a complete architectural, operational, and domain context export for AI agents working on this repository.

---

## 1. System Overview & End-to-End Architecture

This project implements a local, end-to-end **Medallion Architecture MLOps pipeline** for retail store sales time-series forecasting (`store-sales-time-series-forecasting`).

```text
[Device Excel / CSV Upload]
        │
        ▼
[Azurite Blob Storage: raw-uploads]
        │
        ▼
[Intensive Cleaning & Removed Data Report] ──► [Blob: eda-reports] & [Cosmos: gold_layer]
        │
        ▼
[Intensive EDA & Correlation Screening] ───────► [Cosmos: gold_layer]
        │
        ├─► [Bronze Layer] (Curated clean rows) ──► [Blob: bronze-clean] & [Cosmos: bronze_layer]
        │
        ├─► [Silver Layer] (Daily lags/rolling) ──► [Blob: silver-aggregated] & [Cosmos: silver_layer]
        │
        ▼
[XGBoost Training (70/20/10 Chronological Split)]
        │
        ├─► [Gold Layer] (Metrics, EDA, Forecasts, Business Insights) ──► [Cosmos: gold_layer]
        ├─► [Model Artifacts] (`xgb_model.pkl`, `predicted_submission.csv`) ──► [Blob: model-artifacts]
        │
        ▼
[FastAPI Backend (:8000) + Interactive Dashboard UI + Cosmos Explorer (:1234)]
```

---

## 2. Local Infrastructure & Running Services

| Service | Container / Process | Endpoint / URL | Purpose |
| :--- | :--- | :--- | :--- |
| **FastAPI & Dashboard** | `uvicorn src.api:app` | `http://localhost:8000` (`http://localhost:8000/docs`) | REST API, Swagger UI, and interactive Forecasting & Business Insights Dashboard |
| **Azurite Blob Storage** | `mlops-azurite` (`docker-compose.yml`) | `http://127.0.0.1:10000` | Containers: `raw-uploads`, `bronze-clean`, `silver-aggregated`, `eda-reports`, `model-artifacts` |
| **Azure Cosmos DB Emulator** | `mlops-cosmos-emulator` (`docker-compose.yml`) | SDK: `http://127.0.0.1:8081` <br> UI: `http://127.0.0.1:1234` | Database `mlops_store_sales` with containers `bronze_layer`, `silver_layer`, `gold_layer` |

### Startup & Verification Commands
```bash
# 1. Start local Azure stack (Azurite + Cosmos DB Emulator with Data Explorer UI)
docker compose up -d

# 2. Generate sample Excel workbooks from raw dataset
python scripts/prepare_sample_excel.py

# 3. Run full end-to-end Medallion MLOps pipeline
python scripts/run_pipeline.py

# 4. Start FastAPI server & web UI
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

# 5. Run unit & API smoke tests
pytest -v
```

---

## 3. Repository Structure & Module Responsibilities

*   `docker-compose.yml` — Runs `mcr.microsoft.com/azure-storage/azurite:latest` (`mlops-azurite`) and `mcr.microsoft.com/cosmosdb/linux/azure-cosmos-emulator:vnext-preview` (`mlops-cosmos-emulator` with UI on port `1234`).
*   `src/azure_clients.py` — `BlobStorageManager` (`azure-storage-blob`) and `CosmosMedallionClient` (`azure-cosmos`) managing database/container lifecycle and document persistence.
*   `src/ingestion.py` — Uploads raw `.xlsx` / `.xls` / `.csv` files to Azurite (`raw-uploads`), reads raw bytes back from Blob Storage, normalizes column aliases, and maps sheet roles (`sales`, `stores`, `oil`, `holidays_events`, `transactions`).
*   `src/cleaning.py` — Intensive data hygiene: removes `exact_duplicate`, `key_duplicate` on `(date, store_nbr, family)`, `missing_required_fields`, `invalid_date`, `invalid_value`, `invalid_store_reference`, `inactive_zero_sales_series`, and `extreme_outlier` rows; interpolates `oil.dcoilwtico`; filters transferred/work-day holidays; emits Removed Data Reports (JSON + CSV).
*   `src/eda.py` — Runs pre-Cosmos EDA (distributions, monthly trends, day-of-week seasonality, holiday lift) and Pearson/Spearman correlation screening (`min_correlation_threshold = 0.015`) to drop zero-variance or uninformative features prior to ML training.
*   `src/medallion.py` — Persists curated Bronze records (`cosmos_bronze_max_docs = 2000` cap in Cosmos DB; full dataset in Blob `bronze-clean`), aggregates Silver daily features (`sales_lag_1/7/14/28`, `rolling_mean_7/14`, `rolling_std_7`, `promo_rolling_7`, `series_expanding_mean`), preserves oil/transactions and store-scoped holiday features, and writes Gold layer analytics.
*   `src/trainer.py` — Performs chronological `70% Train / 20% Validation / 10% Test` split by unique date, tunes XGBoost depth/learning-rate/regularization on a bounded sample of the first 90% only, compares standardized PCA (95% explained variance) against raw features by validation RMSLE, refits the winner on the full training window with validation early stopping, persists category maps and preprocessing in `xgb_model.pkl`, computes `R²`, `RMSLE`, `RMSE`, `MAE`, `MAPE`, `WAPE`, and `Accuracy (100 - WAPE)`, and produces 14-day recursive forecasts.
*   `src/submission_scorer.py` — Joins `sample_submission.csv` with `test.csv`, `stores.csv`, `oil.csv`, and `holidays_events.csv`; rolls forward day-by-day (`2017-08-16` to `2017-08-31`) using Silver lag/rolling state plus `(store_type, family)` and `family` fallbacks for unseen stores; detects `0.0` placeholder templates vs. labeled ground truth; outputs `predicted_submission.csv` and executive business insights.
*   `src/pipeline.py` — Top-level orchestrator chaining ingestion → cleaning → EDA → Bronze/Silver/Gold → XGBoost training.
*   `src/api.py` — FastAPI application exposing all pipeline, explorer, forecasting, and submission endpoints.
*   `static/index.html`, `static/styles.css`, `static/app.js` — Single-page MLOps dashboard with Excel upload, Forecast Explorer, Submission Testing & Business Insights, Model Metrics (70/20/10), EDA & Correlation Matrix, Removed Data Report, and Cosmos DB / Blob Explorer.
*   `scripts/prepare_sample_excel.py` & `scripts/run_pipeline.py` — CLI helpers for sample workbook generation and batch execution.
*   `tests/test_pipeline.py` — Unit and API smoke tests (`pytest`).

---

## 4. FastAPI Endpoints Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive MLOps & Forecasting Dashboard UI |
| `GET` | `/api/health` | Health check for API, Azurite Blob, and Cosmos DB connectivity |
| `POST` | `/api/upload` | Upload raw `.xlsx` / `.xls` / `.csv` from device and execute full pipeline |
| `POST` | `/api/pipeline/run-sample` | Run pipeline on bundled sample Excel workbooks (`store_sales_raw.xlsx` or dirty demo) |
| `GET` | `/api/blob/files` | List blobs across all 5 Azurite containers |
| `GET` | `/api/reports/removed-data` | Fetch JSON summary and breakdown of quarantined/removed rows |
| `GET` | `/api/reports/removed-data/csv` | Download full CSV audit log of removed rows |
| `GET` | `/api/eda/summary` | Fetch pre-Cosmos EDA statistics and Pearson/Spearman correlation matrix |
| `GET` | `/api/cosmos/layers` | Get document counts across `bronze_layer`, `silver_layer`, and `gold_layer` |
| `GET` | `/api/cosmos/{layer}` | Query documents from `bronze_layer`, `silver_layer`, or `gold_layer` |
| `GET` | `/api/model/metrics` | Get 70/20/10 Train/Validation/Test metrics and feature importances |
| `GET` | `/api/forecast` | Retrieve historical + 14-day recursive forecast series |
| `GET` | `/api/forecast/filters` | Get available `store_nbr` and `family` filter values |
| `POST` | `/api/forecast/predict` | On-demand single-point prediction for a store, family, date, and promo flag |
| `POST` | `/api/submission/evaluate` | Score `sample_submission.csv` (+ optional `test.csv`), compute accuracy & business insights |
| `GET` | `/api/submission/latest` | Retrieve latest submission evaluation and executive business insights |
| `GET` | `/api/submission/download` | Download `predicted_submission.csv` (`id,sales` Kaggle format) |

---

## 5. Verified Baseline Benchmarks & Artifacts

*   **Sample Workbooks (`data/sample_excel/`):**
    *   `store_sales_raw.xlsx`: 120,450 raw rows → 118,986 clean rows (1,464 removed: 1,460 inactive zero-sales series, 4 extreme outliers).
    *   `store_sales_dirty_demo.xlsx`: 5,115 raw rows → 4,622 clean rows (493 removed across duplicate, missing, invalid date/value/store, and inactive series checks).
*   **Full Dataset XGBoost Benchmarks (`store_sales_raw.xlsx`):**
    *   **Train (70%):** $R^2 = 0.9874$, $\text{RMSE} = 157.28$
    *   **Validation (20%):** $R^2 = 0.9824$, $\text{RMSE} = 183.78$
    *   **Holdout Test (10%, `2017-07-10` to `2017-08-15`):** $\text{Accuracy} = 88.95\%$ ($\text{WAPE} = 11.05\%$), $R^2 = 0.9729$, $\text{RMSLE} = 0.3669$, $\text{RMSE} = 202.12$, $\text{MAE} = 54.69$.
*   **Submission Scoring (`sample_submission.csv`):**
    *   Scores 28,512 rows (`2017-08-16` to `2017-08-31`, 54 stores $\times$ 33 families) and exports `predicted_submission.csv` (28,513 lines including `id,sales` header) plus `business_insights` in Cosmos DB `gold_layer`.

---

## 6. Critical Engineering Conventions & Invariants

1. **Cosmos DB Document ID Sanitization:** Product families contain forward slashes (e.g., `BREAD/BAKERY`, `HOME AND KITCHEN I/II`). Always sanitize `/` (and other illegal Cosmos ID characters) when constructing document `id` fields before upserting to Cosmos DB.
2. **Strict Chronological Splitting (No Data Leakage):** Never randomly shuffle time-series rows before splitting. Always split by sorted unique `date` values (`70% Train / 20% Validation / 10% Test`) and compute lag/rolling features strictly in causal temporal order.
3. **Bronze Layer Curation:** Do not dump raw uncleaned data into `bronze_layer`. Bronze stores only records that pass `src/cleaning.py`, and Cosmos DB Bronze writes are capped (`cosmos_bronze_max_docs = 2000`) while the complete cleaned dataset resides in Azurite `bronze-clean`.
4. **Submission Placeholder vs. Ground Truth Handling:** Standard `sample_submission.csv` contains all-zero (`0.0`) target placeholders for `2017-08-16` to `2017-08-31`. `src/submission_scorer.py` must preserve the distinction between unlabeled placeholder templates (reporting the 10% chronological holdout test accuracy alongside forecast analytics) and user-uploaded CSVs containing non-zero ground-truth labels (computing direct live submission accuracy).
5. **Deterministic Category Encodings:** `src/trainer.py` saves `category_maps` inside `xgb_model.pkl`. Inference and recursive roll-forwards in `src/submission_scorer.py` must map categorical features using these exact saved mappings rather than refitting encoders.

## 7. Training CSV Feature Contract

The supervised target is `train.csv.sales`; do not use `id` as a predictor. Join the auxiliary tables on their natural keys before building Silver features:

| Source CSV | Input fields | Join / model use |
| :--- | :--- | :--- |
| `training/train.csv` | `id, date, store_nbr, family, sales, onpromotion` | Target is `sales`; row key is `(date, store_nbr, family)`; `onpromotion` is a predictor. |
| `training/oil.csv` | `date, dcoilwtico` | Date join; retain daily WTI crude price and interpolate missing observations. |
| `training/holidays_events.csv` | `date, type, locale, locale_name` (plus optional `transferred`) | Keep distinct events; derive national, regional, and local holiday flags matched to store state/city. Filter transferred events and `Work Day`. |
| `training/stores.csv` | `store_nbr, city, state` (optional `type`, `cluster`) | Store join; use location/state as predictors and default optional metadata when absent. |
| `training/transactions.csv` | `date, store_nbr, transactions` | Date/store join; retain transaction volume as a sales signal. Forecast-time scoring must estimate unavailable future transactions from historical store/global medians. |

The date/store/family row in `train.csv` is the target grain. Deduplicate auxiliary records at their natural keys before joining so joins do not multiply target rows. Never collapse holiday rows by date alone: multiple local/regional events can occur on the same day. Preserve all domain-relevant fields (transactions, oil, holiday scope, and store location) even when their univariate correlation falls below the generic screening threshold.

Tune model choices using validation RMSLE computed on `log1p(sales)`, and leave the chronological 10% holdout untouched until final evaluation. PCA is an evaluated candidate, not an unconditional transformation: tree splits can lose useful feature meaning after rotation, so persist/use PCA only when it beats the raw-feature candidate on validation RMSLE. Keep the selected preprocessing object bundled with the XGBoost estimator so `/api/forecast/predict` and submission inference apply the same transform.

**Latest tuning run:** On the current full Silver dataset, the selected raw-feature model (PCA disabled) scored holdout RMSLE `0.4176` and RMSE `301.37`, compared with the immediately preceding artifact's `0.4187` RMSLE and `323.37` RMSE on the same split. The validation RMSLE was `0.4917` versus the preceding artifact's `0.4769`, so treat the holdout gain as modest and recheck after full retraining from source CSVs. PCA reached only about `0.81–0.87` validation RMSLE in this search and was rejected. The run used the existing full Silver artifact plus rebuilt locale-scoped holiday and state features; it did not rerun cleaning/EDA/Cosmos publication.

**Transaction availability caveat:** The chronological validation/holdout rows include observed same-day `transactions.csv` values, while actual future dates do not. Submission scoring estimates future transactions from historical store medians (global median fallback); therefore reported historical metrics are conditional on known transaction totals and can overstate accuracy for forecasts where transaction counts are unknown. Keep this distinction visible when interpreting metrics.
