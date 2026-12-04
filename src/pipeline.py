"""Orchestrate raw ingestion -> immutable Bronze -> cleaned/featured Silver -> XGBoost -> Gold."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Iterable

from src.azure_clients import BlobStorageManager, CosmosMedallionClient
from src.cleaning import clean_dataset
from src.config import ARTIFACTS_DIR, PipelineConfig, get_config
from src.eda import run_intensive_eda
from src.ingestion import (
    find_duplicate_batch_run,
    load_bundle_from_blob,
    upload_batch_fingerprint,
    upload_files_to_blob,
)
from src.medallion import (
    build_silver_features,
    publish_gold_layer,
    publish_raw_bronze_layer,
    publish_silver_cleaned_layer,
    publish_silver_layer,
)
from src.trainer import train_xgboost_pipeline

logger = logging.getLogger(__name__)


def run_mlops_pipeline_from_files(
    file_items: Iterable[tuple[str, bytes]],
    config: PipelineConfig | None = None,
    use_reference_fallback: bool = True,
) -> dict[str, Any]:
    """Run full pipeline starting from raw Excel/CSV bytes uploaded from device."""
    cfg = config or get_config()
    file_items = list(file_items)
    t0 = time.perf_counter()
    blob = BlobStorageManager(cfg)
    duplicate_run = find_duplicate_batch_run(file_items, blob, cfg)
    if duplicate_run:
        return {
            "status": "already_queued",
            "duplicate": True,
            "run_id": duplicate_run,
            "duration_seconds": 0.0,
        }

    batch_sha256 = upload_batch_fingerprint(file_items)
    run_id = f"run_{batch_sha256[:20]}"
    cosmos = CosmosMedallionClient(cfg)
    blob.ensure_containers()
    cosmos.ensure_schema()

    # 1. Raw Excel -> Azure Blob Storage
    blob_names = upload_files_to_blob(file_items, blob, run_id, cfg)

    # 2. Copy unmodified uploaded files into Bronze before parsing or cleaning.
    bronze_stats = publish_raw_bronze_layer(run_id, blob_names, cosmos, blob, cfg)

    # 3. Download the raw Bronze objects for Silver-side preparation.
    bundle = load_bundle_from_blob(
        bronze_stats["files"],
        blob,
        run_id,
        cfg,
        use_reference_fallback=use_reference_fallback,
        source_container=cfg.bronze_blob_container,
    )

    # 4. Intensive Cleaning + Removed Data Report (Silver)
    cleaned = clean_dataset(bundle, cfg)

    # 5. Intensive EDA + Correlation Screening (Silver)
    eda = run_intensive_eda(cleaned, cfg)
    eda.summary["run_id"] = run_id

    # 6. Persist cleaned row-grain data in Silver before feature aggregation.
    silver_cleaned_stats = publish_silver_cleaned_layer(
        eda.enriched_df, run_id, cleaned.report, cosmos, blob, cfg, reset_container=True
    )

    # 7. Silver Layer -> Aggregated ML features -> Cosmos DB
    silver_df, model_features, silver_correlations = build_silver_features(eda)
    silver_stats = publish_silver_layer(
        silver_df, run_id, silver_correlations, cosmos, blob, cfg, reset_container=False
    )

    # 8. XGBoost Training (70/20/10 chronological split) + Forecasting
    training_output = train_xgboost_pipeline(silver_df, model_features, run_id, blob, cfg)

    # 9. Gold Layer -> Metrics, Reports, Forecasts -> Cosmos DB
    gold_stats = publish_gold_layer(
        run_id=run_id,
        cleaning_report=cleaned.report,
        eda_summary=eda.summary,
        silver_correlations=silver_correlations,
        training_output=training_output,
        bronze_stats=bronze_stats,
        silver_stats=silver_stats,
        blob_paths=bundle.blob_paths,
        cosmos=cosmos,
        blob=blob,
        config=cfg,
        reset_container=True,
    )

    duration_sec = round(time.perf_counter() - t0, 2)
    result = {
        "status": "completed",
        "run_id": run_id,
        "duration_seconds": duration_sec,
        "source_blob_paths": bundle.blob_paths,
        "cleaning_report": cleaned.report,
        "eda_summary": eda.summary,
        "bronze_stats": bronze_stats,
        "silver_cleaned_stats": silver_cleaned_stats,
        "silver_stats": {
            "total_silver_rows": silver_stats["total_silver_rows"],
            "cosmos_docs_written": silver_stats["cosmos_docs_written"],
            "silver_correlations": silver_correlations,
        },
        "gold_stats": gold_stats,
        "training_output": training_output,
        "cosmos_ui_url": cfg.cosmos_ui_url,
    }

    with open(ARTIFACTS_DIR / "latest_pipeline_run.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)

    return result


def run_mlops_pipeline_from_paths(
    paths: list[Path],
    config: PipelineConfig | None = None,
    use_reference_fallback: bool = True,
) -> dict[str, Any]:
    file_items = [(p.name, p.read_bytes()) for p in paths]
    return run_mlops_pipeline_from_files(
        file_items, config=config, use_reference_fallback=use_reference_fallback
    )
