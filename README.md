# Store Sales Medallion MLOps Pipeline

A local forecasting pipeline for the Store Sales dataset. It uses Azurite for Blob Storage, the Azure Cosmos DB Emulator for medallion data, XGBoost for sales forecasts, and FastAPI for the dashboard and API.

## Data Flow

```mermaid
flowchart TD
    A[Upload train, stores, oil, holidays, and transactions CSVs] --> B[FastAPI creates run ID and uploads files]
    B --> C[Azurite raw-uploads / run ID]
    C --> D[_READY.json confirms complete upload]
    D --> E[Bronze worker reads and normalizes source tables]
    E --> F[Cleaning, validation, EDA, and correlation screening]
    F --> G[Full cleaned rows in bronze-clean Blob]
    F --> H[Curated documents in Cosmos bronze_layer]
    F --> I[eda-reports context and Bronze completion status]
    I --> J[Silver worker reads Bronze data and context]
    G --> J
    J --> K[Daily store-family features and causal lags]
    K --> L[Silver Blob and Cosmos silver_layer]
    K --> M[Chronological split, tuning, PCA comparison, and XGBoost training]
    M --> N[Gold metrics, forecasts, and insights in Cosmos gold_layer]
    M --> O[Versioned model and forecast artifacts in model-artifacts Blob]
    O --> P[active_model.json updated]
    P --> Q[FastAPI forecasting API and static dashboard]
    R[API and worker cgroup metrics] --> S[Prometheus scrapes every 15 seconds]
    S --> T[Grafana container CPU and memory panels]
    U[API queries Bronze, Silver, Gold counts and sampled size estimates] --> S
    S --> V[Grafana layer usage panels]
    U --> W[Static dashboard monitoring tab]
    W --> T
    X[Prometheus and Grafana links] --> W
```

`train.csv.sales` is the target at `(date, store_nbr, family)` grain; `id` is not a model feature. The pipeline joins promotions, store metadata, daily WTI oil prices, store/date transactions, and holidays. Holiday flags preserve national, regional, and local scope. Silver adds causal sales lags and rolling statistics. The model uses chronological training, validation, and holdout windows; hyperparameter and PCA selection is based on validation RMSLE.

Bronze, Silver, and Gold are Cosmos data layers, not Docker containers. The complete cleaned Bronze dataset is stored in Blob; Cosmos keeps a capped browsing/index subset. Grafana reports CPU and memory for the API and the two workers. It reports separate Cosmos document counts, sampled size estimates, write rates, operation rates, and availability for each medallion layer. Estimated sizes are not Cosmos billed storage.


## Source Data

CSV files are intentionally excluded from Git by the global `*.csv` ignore rule. Download or provide the source files locally under `store-sales-time-series-forecasting/`:

- Required for training: `train.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`, `transactions.csv`
- Required for submission scoring: `test.csv`, `sample_submission.csv`

The pipeline also accepts `.xlsx`, `.xls`, and `.csv` uploads through the dashboard. Generated workbooks, uploads, model files, reports, and pipeline artifacts are local runtime data and are ignored by Git.

## Upload Idempotency

The upload API calculates a SHA-256 checksum and byte size for each file, stores them with the raw Blob metadata, and fingerprints the full batch to derive a stable run ID. Re-uploading the same batch returns the existing run ID without creating a second pipeline run. When a changed batch includes unchanged files, their existing raw blobs are referenced from the new `_READY.json` manifest instead of uploading their contents again. The workers read source blob paths from that manifest. For legacy raw uploads without checksums, the API calculates a checksum once and backfills the Blob metadata before deciding whether the batch is a duplicate.

## Quick Start (Windows PowerShell)

Prerequisites: Docker Desktop running Linux containers. Open PowerShell in the repository root.

1. Set a Grafana administrator password and start all seven services (FastAPI, Bronze worker, Silver worker, Azurite, Cosmos Emulator, Prometheus, and Grafana):

   ```powershell
   $env:GRAFANA_ADMIN_PASSWORD = "choose-a-local-password"
   docker compose up --build -d
   docker compose ps
   ```

   Keep using the same PowerShell session so Compose can read `GRAFANA_ADMIN_PASSWORD`. In a new terminal, set it again before running Compose commands. The username is `admin`. Grafana’s user database persists in the `grafana_data` volume; changing the environment variable later does not reset an existing Grafana account. To reset the existing account, run `docker compose exec grafana grafana cli admin reset-admin-password "$env:GRAFANA_ADMIN_PASSWORD"`.

2. Provide the five source CSVs under `store-sales-time-series-forecasting/training/`: `train.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`, and `transactions.csv`. CSVs are ignored by Git.

3. Open <http://localhost:8000>, select all five CSV files together, and choose **Upload to Blob & Run Pipeline**. The API uploads the batch under a run ID to Azurite and writes `_READY.json` after all files arrive. The workers then process it asynchronously: Bronze cleans and publishes the data; Silver builds features, trains the model, and publishes Gold metrics and artifacts. The upload response includes the run ID.

4. Watch the workers and check API health:

   ```powershell
   docker compose logs -f bronze-worker silver-worker
   Invoke-RestMethod http://localhost:8000/api/health
   ```

   Stop following logs with `Ctrl+C`; this leaves containers running. Run `docker compose ps` to check service state.

5. Open the dashboards and explorers:

   - MLOps upload and forecasting dashboard: <http://localhost:8000>
   - Grafana Medallion Operations: <http://localhost:3000/d/medallion-ops/medallion-pipeline-operations> (user `admin`, password set in step 1)
   - Prometheus and scrape targets: <http://localhost:9090> and <http://localhost:9090/targets>
   - API health and metrics: <http://localhost:8000/api/health> and <http://localhost:8000/metrics>
   - Per-layer usage inventory: <http://localhost:8000/api/monitoring/layers>
   - Cosmos Data Explorer: <http://localhost:1234>; Azurite Blob endpoint: <http://127.0.0.1:10000>

Prometheus scrapes the API and both workers every 15 seconds. The static dashboard refreshes Bronze/Silver/Gold layer counts and estimated sampled sizes every 30 seconds. Grafana dashboard definitions are provisioned from `monitoring/grafana/dashboards/medallion-operations.json`.

Stop the stack while keeping its named data volumes:

```powershell
docker compose down
```

Add `-v` only when you intentionally want to remove persisted emulator, Prometheus, Grafana, and worker state.

## Key API Endpoints

- `GET /api/health` — API, Azurite, and Cosmos connectivity
- `POST /api/upload` — Upload Excel/CSV files and run the pipeline
- `POST /api/pipeline/run-sample?dataset=raw|dirty` — Run a bundled sample workbook
- `GET /api/blob/files` — List files in Azurite containers
- `GET /api/reports/removed-data` and `GET /api/reports/removed-data/csv` — Cleaning report
- `GET /api/eda/summary` — EDA and correlation analysis
- `GET /api/cosmos/layers` and `GET /api/cosmos/{layer}` — Inspect medallion data
- `GET /api/monitoring/layers` — Refresh Bronze/Silver/Gold document counts and sampled size estimates
- `GET /metrics` — Prometheus metrics for API and medallion operations
- `GET /api/model/metrics` — Split metrics and feature importance
- `GET /api/forecast` and `POST /api/forecast/predict` — Forecasts and single-point predictions
- `POST /api/submission/evaluate` — Score a submission file
- `GET /api/submission/download` — Download predicted `id,sales` CSV

## Local Files and Git

`.gitignore` excludes CSVs at every path, generated files under `data/artifacts/` and `data/uploads/`, Python/test caches, editor and OS metadata, local environments, and logs. Keep the source CSVs in the documented local directory to run training and submission scoring. `.gitattributes` normalizes source/documentation line endings and marks binary model/workbook formats appropriately.
