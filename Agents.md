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
[Raw file bytes copied unchanged] ─────────────► [Bronze: Blob bronze-raw + Cosmos manifest]
        │
        ▼
[Silver: cleaning, removed-data report, EDA, correlation screening]
        ├─► [Cleaned row data] ─────────────────► [Blob silver-aggregated + Cosmos silver_layer]
        ├─► [Daily lags/rolling features] ──────► [Blob silver-aggregated + Cosmos silver_layer]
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
| **Azurite Blob Storage** | `mlops-azurite` (`docker-compose.yml`) | `http://127.0.0.1:10000` | Containers: `raw-uploads`, `bronze-raw`, `silver-aggregated`, `eda-reports`, `model-artifacts` |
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
*   `src/medallion.py` — Copies original uploads unchanged into content-addressed Blob `bronze-raw` and stores their hashes/row counts in Cosmos Bronze; persists cleaned row-grain data and engineered Silver features in `silver-aggregated`/Cosmos Silver; publishes Gold analytics and model results.
*   `src/trainer.py` — Performs chronological `70% Train / 20% Validation / 10% Test` split by unique date, tunes XGBoost depth/learning-rate/regularization on a bounded sample of the first 90% only, compares standardized PCA (95% explained variance) against raw features by validation RMSLE, refits the winner on the full training window with validation early stopping, persists category maps and preprocessing in `xgb_model.pkl`, computes `R²`, `RMSLE`, `RMSE`, `MAE`, `MAPE`, `WAPE`, and `Accuracy (100 - WAPE)`, and produces 14-day recursive forecasts.
*   `src/submission_scorer.py` — Joins `sample_submission.csv` with `test.csv`, `stores.csv`, `oil.csv`, and `holidays_events.csv`; rolls forward day-by-day (`2017-08-16` to `2017-08-31`) using Silver lag/rolling state plus `(store_type, family)` and `family` fallbacks for unseen stores; detects `0.0` placeholder templates vs. labeled ground truth; outputs `predicted_submission.csv` and executive business insights.
*   `src/pipeline.py` — Top-level orchestrator chaining ingestion → raw Bronze copy → Silver cleaning/EDA/features → XGBoost training → Gold publishing.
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
3. **Bronze/Silver boundary:** Bronze is the raw landing layer. Copy uploaded source bytes unchanged into `bronze-raw` before parsing or cleaning; keep hashes and source metadata in its manifest/Cosmos Bronze. Cleaning, validation, EDA, correlation screening, and feature engineering belong in Silver. Persist cleaned rows and features in `silver-aggregated` and Cosmos Silver.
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

## 8. Containerized Deployment Plan

# Containerized pipeline

## Target flow

1. **Raw-to-Bronze worker** watches raw `_READY.json` markers and copies original source bytes unchanged into content-addressed `bronze-raw` objects. It publishes a manifest with hashes, sizes, row counts, and Cosmos Bronze file metadata. It does no parsing or cleaning.
2. **Bronze-to-Silver and training worker** loads the original Bronze objects, cleans and validates them, builds EDA and causal lag/rolling features, persists cleaned rows and features to Silver, trains chronologically, and publishes versioned artifacts and Gold analytics. Benchmark repetitions must not replace the active model.
3. **Prediction API** loads the active model and matching Silver state at startup (or on a model-ready version change), validates prediction requests, predicts, and writes each request/result as an append-only Gold record. It does not train models in the request path.

Azurite and Cosmos are infrastructure dependencies, not part of those three application containers. Use named volumes locally, health checks and `depends_on: condition: service_healthy`, environment-based endpoints, and a shared read-only artifact volume only for local development. In Azure, replace Azurite with Blob Storage and use managed identity; keep secrets out of images and compose files.

## Implemented local flow

`docker compose up --build` starts `api`, `bronze-worker`, `silver-worker`, Azurite, and the Cosmos emulator. Uploads through the dashboard/API and the sample-data endpoint are queued in `raw-uploads/<run_id>/`; the API returns a run ID without waiting for training. The uploader writes `_READY.json` after all files have landed, so the Bronze worker does not read a partially uploaded batch.

The Bronze worker copies raw objects into `bronze-raw/objects/<sha256>/<filename>`, writes a run manifest, and records file metadata in Cosmos Bronze. The Silver worker waits for Bronze completion, then loads those objects, cleans and enriches them, stores cleaned data and features in `silver-aggregated/<run_id>/`, trains, and publishes metrics/forecasts to Gold. Normal runs update `model-artifacts/active_model.json` after matching Silver/model artifacts are ready. Both workers poll and retry incomplete runs; statuses are under `eda-reports/<run_id>/`.

The upload endpoint records latency, computation time, process CPU time/utilization, received bytes, and source row counts. Worker telemetry covers Bronze copy, Silver cleaning/features, training, and Gold publishing. The dashboard’s **Find Average (5 Runs)** action runs five repetitions using the latest uploaded batch, displays per-run row counts and p50/p95/p99 statistics, and stores completed results in the report Blob and Gold layer.

`worker_artifacts` is shared by the Silver worker and API for the current local serving files. The versioned model and Silver data are also in Blob Storage; use an object-store version lookup or immutable per-run mounts instead of the shared volume when moving to multiple API replicas or cloud deployment. Configure credentials through deployment secrets outside this local emulator Compose file.

## Operations

- Start: `docker compose up --build -d`
- View services: `docker compose ps`
- Follow worker progress: `docker compose logs -f bronze-worker silver-worker`
- Stop: `docker compose down` (keeps named data volumes); add `-v` only when intentionally clearing local state.
- Training data is not copied into the image or checked into Git. Upload the sales input and auxiliary tables (stores, oil, holidays, and transactions) together, or mount a local reference-data directory for development. This avoids committing the 122 MB `train.csv` file.


## 9. Prometheus, Grafana, and Layer Usage Monitoring

The local Compose stack includes seven services: `api`, `bronze-worker`, `silver-worker`, `azurite`, `cosmos-emulator`, `prometheus`, and `grafana`. The application workers move data through Bronze, Silver, and Gold. Those three names identify Cosmos DB data layers, not Docker containers.

Prometheus is provisioned from `monitoring/prometheus/prometheus.yml` and scrapes every 15 seconds. It collects API metrics at `api:8000/metrics`, Bronze worker metrics at `bronze-worker:9100`, Silver worker metrics at `silver-worker:9101`, and its own process. API and worker exporters read their own cgroup CPU and memory files; this avoids privileged mode and Docker socket or host filesystem mounts. This measures the API and worker containers only. Azurite and Cosmos container CPU/memory are not covered.

`src/monitoring.py` exports Cosmos operation counts and latency, documents written, approximate submitted JSON bytes, and application cgroup CPU/memory. `GET /api/monitoring/layers` refreshes document counts for each medallion container and estimates serialized size from a sample of up to 100 documents. This estimated payload size is not billed Cosmos storage. Grafana panels are provisioned from `monitoring/grafana/dashboards/medallion-operations.json` and show API/worker CPU and memory, layer counts, estimated bytes, write throughput, operation rates, and layer availability.

The static dashboard has a Prometheus & Grafana Monitoring tab: it refreshes layer usage every 30 seconds and links to the Grafana dashboard. Grafana requires an admin password through `GRAFANA_ADMIN_PASSWORD`; do not commit that secret. Start the whole stack with `$env:GRAFANA_ADMIN_PASSWORD = "your-local-password"` then `docker compose up --build -d`. Grafana is at `http://localhost:3000`, Prometheus at `http://localhost:9090`, and API metrics at `http://localhost:8000/metrics`. Prometheus data and Grafana dashboards persist in named volumes.
