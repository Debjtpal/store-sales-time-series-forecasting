"""Central configuration for the local Medallion MLOps Pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
SAMPLE_EXCEL_DIR = DATA_DIR / "sample_excel"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
RAW_CSV_DIR = BASE_DIR / "store-sales-time-series-forecasting"
STATIC_DIR = BASE_DIR / "static"

for _d in (UPLOADS_DIR, SAMPLE_EXCEL_DIR, ARTIFACTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# Standard Azurite local development connection string
DEFAULT_AZURITE_CONN_STR = (
    "DefaultEndpointsProtocol=http;"
    "AccountName=devstoreaccount1;"
    "AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;"
    "BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;"
)

# Standard Azure Cosmos DB Emulator endpoint and well-known key
DEFAULT_COSMOS_ENDPOINT = "http://127.0.0.1:8081"
DEFAULT_COSMOS_KEY = (
    "C2y6yDjf5/R+ob0N8A7Cgv30VRDJIWEHLM+4QDU5DE2nQ9nDuVTqobD4b8mGGyPMbIZnqyMsEcaGQy67XIw/Jw=="
)
DEFAULT_COSMOS_UI_URL = "http://localhost:1234"


@dataclass
class PipelineConfig:
    blob_connection_string: str = field(
        default_factory=lambda: os.getenv("AZURE_BLOB_CONNECTION_STRING", DEFAULT_AZURITE_CONN_STR)
    )
    raw_blob_container: str = "raw-uploads"
    bronze_blob_container: str = "bronze-clean"
    silver_blob_container: str = "silver-aggregated"
    reports_blob_container: str = "eda-reports"
    models_blob_container: str = "model-artifacts"

    cosmos_endpoint: str = field(
        default_factory=lambda: os.getenv("COSMOS_ENDPOINT", DEFAULT_COSMOS_ENDPOINT)
    )
    cosmos_key: str = field(
        default_factory=lambda: os.getenv("COSMOS_KEY", DEFAULT_COSMOS_KEY)
    )
    cosmos_ui_url: str = field(
        default_factory=lambda: os.getenv("COSMOS_UI_URL", DEFAULT_COSMOS_UI_URL)
    )
    cosmos_database: str = os.getenv("COSMOS_DATABASE", "mlops_store_sales")
    bronze_container: str = "bronze_layer"
    silver_container: str = "silver_layer"
    gold_container: str = "gold_layer"

    # Train / Validation / Test chronological split (70 / 20 / 10)
    train_ratio: float = 0.70
    val_ratio: float = 0.20
    test_ratio: float = 0.10

    # Intensive cleaning & correlation thresholds
    min_correlation_threshold: float = 0.015
    drop_inactive_zero_series: bool = True
    iqr_outlier_multiplier: float = 12.0

    # Local Cosmos DB emulator document caps per run to keep Explorer & ingestion snappy
    cosmos_bronze_max_docs: int = 2000
    cosmos_silver_max_docs: int = 2000
    cosmos_write_workers: int = 8

    # Forecast horizon in days
    forecast_horizon_days: int = 14


def get_config() -> PipelineConfig:
    return PipelineConfig()
