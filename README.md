# Store Sales Medallion MLOps Pipeline

A local forecasting pipeline for the Store Sales dataset. It uses Azurite for Blob Storage, the Azure Cosmos DB Emulator for medallion data, XGBoost for sales forecasts, and FastAPI for the dashboard and API.

## Data Flow

```mermaid
flowchart TD
    A[CSV or Excel upload] --> B[Azurite raw-uploads]
    B --> C[Read and normalize sales and auxiliary tables]
    C --> D[Clean and validate rows]
    D --> E[Removed-data report]
    E --> R[Azurite eda-reports and Cosmos gold_layer]
    D --> F[EDA and correlation screening]
    F --> G[Bronze cleaned sales rows]
    F --> H[Silver daily store-family features]
    G --> I[Azurite bronze-clean and Cosmos bronze_layer]
    H --> J[Azurite silver-aggregated and Cosmos silver_layer]
    H --> K[Chronological 70/20/10 split]
    K --> L[Validation tuning and PCA comparison]
    L --> M[Holdout evaluation and recursive forecast]
    M --> N[Model and forecast artifacts]
    M --> O[Gold metrics, EDA, and business insights]
    N --> P[FastAPI and Forecast Dashboard]
    O --> P
    Q[Submission CSV and test.csv] --> P
    P --> S[Predicted submission and business insights]
```

`train.csv.sales` is the target at `(date, store_nbr, family)` grain. The pipeline joins promotions, store metadata, daily WTI oil prices, store/date transactions, and holidays. Holiday flags preserve national, regional, and local scope. Silver adds causal sales lags and rolling statistics. The model uses chronological training, validation, and holdout windows; hyperparameter and PCA selection is based on validation RMSLE.

## Source Data

CSV files are intentionally excluded from Git by the global `*.csv` ignore rule. Download or provide the source files locally under `store-sales-time-series-forecasting/`:

- Required for training: `train.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`, `transactions.csv`
- Required for submission scoring: `test.csv`, `sample_submission.csv`

The pipeline also accepts `.xlsx`, `.xls`, and `.csv` uploads through the dashboard. Generated workbooks, uploads, model files, reports, and pipeline artifacts are local runtime data and are ignored by Git.

## Quick Start (Windows PowerShell)

Prerequisites: Docker Desktop and Python 3.10 or later. Open a PowerShell terminal in the repository root.

1. Start Azurite and the Cosmos DB Emulator:

   ```powershell
   docker compose up -d
   ```

2. Create a virtual environment and install dependencies:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

3. (Optional) Generate sample Excel workbooks from the local source CSVs:

   ```powershell
   python scripts/prepare_sample_excel.py
   ```

4. (Optional) Run the end-to-end pipeline from a sample workbook:

   ```powershell
   python scripts/run_pipeline.py --file data/sample_excel/store_sales_raw.xlsx
   ```

   The pipeline can also be started from the dashboard after the API is running.

5. Start FastAPI and the dashboard:

   ```powershell
   python -m uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
   ```

   - Dashboard: <http://localhost:8000>
   - Swagger API docs: <http://localhost:8000/docs>
   - API and storage health: <http://localhost:8000/api/health>
   - Cosmos Data Explorer: <http://localhost:1234>
   - Azurite Blob endpoint: <http://127.0.0.1:10000>

Stop the Azure containers with `docker compose down`.

## Key API Endpoints

- `GET /api/health` — API, Azurite, and Cosmos connectivity
- `POST /api/upload` — Upload Excel/CSV files and run the pipeline
- `POST /api/pipeline/run-sample?dataset=raw|dirty` — Run a bundled sample workbook
- `GET /api/blob/files` — List files in Azurite containers
- `GET /api/reports/removed-data` and `GET /api/reports/removed-data/csv` — Cleaning report
- `GET /api/eda/summary` — EDA and correlation analysis
- `GET /api/cosmos/layers` and `GET /api/cosmos/{layer}` — Inspect medallion data
- `GET /api/model/metrics` — Split metrics and feature importance
- `GET /api/forecast` and `POST /api/forecast/predict` — Forecasts and single-point predictions
- `POST /api/submission/evaluate` — Score a submission file
- `GET /api/submission/download` — Download predicted `id,sales` CSV

## Local Files and Git

`.gitignore` excludes CSVs at every path, generated files under `data/artifacts/` and `data/uploads/`, Python/test caches, editor and OS metadata, local environments, and logs. Keep the source CSVs in the documented local directory to run training and submission scoring. `.gitattributes` normalizes source/documentation line endings and marks binary model/workbook formats appropriately.
