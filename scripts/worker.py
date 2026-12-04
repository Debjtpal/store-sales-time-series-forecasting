"""Polling workers for the raw->Bronze and Bronze->Silver/model stages."""

from __future__ import annotations

import json
import io
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Support both `python scripts/worker.py` and module/Compose launches.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from azure.core.exceptions import ResourceNotFoundError
from prometheus_client import start_http_server
from src.monitoring import configure_container_metrics, record_stage_metrics

from src.azure_clients import BlobStorageManager, CosmosMedallionClient
from src.cleaning import clean_dataset
from src.config import ARTIFACTS_DIR, get_config
from src.eda import run_intensive_eda
from src.ingestion import load_bundle_from_blob
from src.medallion import (
    build_silver_features,
    publish_gold_layer,
    publish_raw_bronze_layer,
    publish_silver_cleaned_layer,
    publish_silver_layer,
)
from src.trainer import train_xgboost_pipeline

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("pipeline-worker")
cfg = get_config()
blob = BlobStorageManager(cfg)
cosmos = CosmosMedallionClient(cfg)
STAGE = os.getenv("WORKER_STAGE", "bronze")
POLL_SECONDS = int(os.getenv("POLL_SECONDS", "15"))
METRICS_PORT = int(os.getenv("PROMETHEUS_PORT", "9100"))
configure_container_metrics(f"{STAGE}-worker")
start_http_server(METRICS_PORT, addr="0.0.0.0")
log.info("Prometheus worker metrics listening on :%s", METRICS_PORT)


def _status(run_id: str, stage: str, state: str, **details: object) -> None:
    blob.upload_json(cfg.reports_blob_container, f"{run_id}/{stage}_status.json", {
        "run_id": run_id, "stage": stage, "state": state,
        "updated_at": datetime.now(timezone.utc).isoformat(), **details,
    })


def _read_json(container: str, name: str) -> dict:
    return json.loads(blob.download_bytes(container, name).decode("utf-8"))


def _performance(wall_started: float, cpu_started: float, rows_processed: int = 0) -> dict:
    duration_ms = max(0.0, (time.perf_counter() - wall_started) * 1000)
    cpu_time_ms = max(0.0, (time.process_time() - cpu_started) * 1000)
    return {
        "duration_ms": round(duration_ms, 2),
        "computation_time_ms": round(duration_ms, 2),
        "cpu_time_ms": round(cpu_time_ms, 2),
        "cpu_utilization_pct": round(cpu_time_ms / duration_ms * 100, 2) if duration_ms else 0.0,
        "rows_processed": int(rows_processed),
    }


def _restore_active_serving_state() -> None:
    """Refresh local serving model/Silver files from the active immutable Blob version."""
    try:
        active = _read_json(cfg.models_blob_container, "active_model.json")
        active_run = active.get("run_id")
        if not active_run:
            return
        model_bytes = blob.download_bytes(cfg.models_blob_container, f"{active_run}/xgb_model.pkl")
        silver_bytes = blob.download_bytes(cfg.silver_blob_container, f"{active_run}/silver_aggregated.csv")
        (ARTIFACTS_DIR / "xgb_model.pkl").write_bytes(model_bytes)
        (ARTIFACTS_DIR / "silver_aggregated.csv").write_bytes(silver_bytes)
    except Exception:
        log.exception("Could not restore active serving model/Silver state")


def _runs_from_raw() -> list[str]:
    names = [item["name"] for item in blob.list_blobs(cfg.raw_blob_container)]
    ready = {name.split("/", 1)[0] for name in names if name.endswith("/_READY.json")}
    return sorted(ready)


def process_bronze(run_id: str) -> None:
    ready_manifest = _read_json(cfg.raw_blob_container, f"{run_id}/_READY.json")
    source_names = ready_manifest.get("files", [])
    if not source_names:
        return
    try:
        wall_started, cpu_started = time.perf_counter(), time.process_time()
        _status(run_id, "bronze", "running")
        cosmos.ensure_schema()
        bronze_stats = publish_raw_bronze_layer(run_id, source_names, cosmos, blob, cfg)
        performance = _performance(wall_started, cpu_started, bronze_stats.get("raw_rows", 0))
        performance["rows_processed"] = int(bronze_stats.get("sales_rows", 0))
        record_stage_metrics("bronze_copy", performance)
        _status(run_id, "bronze", "completed", rows_processed=performance["rows_processed"],
                raw_rows=bronze_stats.get("raw_rows", 0), bronze_files=bronze_stats["files"],
                bronze_stats=bronze_stats, performance=performance,
                benchmark_id=ready_manifest.get("benchmark_id"),
                benchmark_iteration=ready_manifest.get("benchmark_iteration"),
                source_run_id=ready_manifest.get("source_run_id"))
        log.info("Bronze completed for %s", run_id)
    except Exception as exc:
        log.exception("Bronze failed for %s", run_id)
        _status(run_id, "bronze", "failed", error=str(exc))


def process_silver(run_id: str) -> None:
    wall_started, cpu_started = time.perf_counter(), time.process_time()
    try:
        try:
            bronze_status = _read_json(cfg.reports_blob_container, f"{run_id}/bronze_status.json")
        except ResourceNotFoundError:
            # Bronze has not published its completion marker yet; this is a normal poll wait.
            return
        if bronze_status.get("state") != "completed":
            return
        ready_manifest = _read_json(cfg.raw_blob_container, f"{run_id}/_READY.json")
        is_benchmark = bool(ready_manifest.get("benchmark"))
        if is_benchmark:
            _restore_active_serving_state()
        try:
            state = _read_json(cfg.reports_blob_container, f"{run_id}/silver_status.json")
            if state.get("state") == "completed":
                return
        except Exception:
            pass

        _status(run_id, "silver", "running")
        cosmos.ensure_schema()
        bronze_files = bronze_status.get("bronze_files", [])
        bundle = load_bundle_from_blob(bronze_files, blob, run_id, cfg,
                                       use_reference_fallback=True,
                                       source_container=cfg.bronze_blob_container)
        clean_wall, clean_cpu = time.perf_counter(), time.process_time()
        cleaned = clean_dataset(bundle, cfg)
        eda = run_intensive_eda(cleaned, cfg)
        cleaning_performance = _performance(clean_wall, clean_cpu, cleaned.report.get("raw_rows", 0))
        cleaning_performance["cleaned_rows"] = int(len(cleaned.clean_sales))
        record_stage_metrics("silver_cleaning", cleaning_performance)
        silver_cleaned_stats = publish_silver_cleaned_layer(
            eda.enriched_df, run_id, cleaned.report, cosmos, blob, cfg, reset_container=True
        )
        eda.summary["run_id"] = run_id
        from src.eda import EDAResult
        eda_result = EDAResult(
            enriched_df=eda.enriched_df,
            selected_features=eda.selected_features,
            dropped_features=eda.dropped_features,
            summary=eda.summary,
        )
        feature_wall, feature_cpu = time.perf_counter(), time.process_time()
        silver_df, model_features, correlations = build_silver_features(eda_result)
        feature_performance = _performance(feature_wall, feature_cpu, len(silver_df))
        record_stage_metrics("silver_features", feature_performance)
        silver_stats = publish_silver_layer(
            silver_df, run_id, correlations, cosmos, blob, cfg, reset_container=False,
            write_local_artifact=not is_benchmark,
        )
        blob.upload_bytes(cfg.models_blob_container, f"{run_id}/silver_aggregated.csv", silver_df.to_csv(index=False).encode())
        if not is_benchmark:
            silver_df.to_csv(ARTIFACTS_DIR / "silver_aggregated.csv", index=False)
        train_wall, train_cpu = time.perf_counter(), time.process_time()
        if is_benchmark:
            import src.trainer as trainer_module
            shared_artifact_dir = trainer_module.ARTIFACTS_DIR
            benchmark_artifact_dir = shared_artifact_dir / "benchmarks" / run_id
            benchmark_artifact_dir.mkdir(parents=True, exist_ok=True)
            trainer_module.ARTIFACTS_DIR = benchmark_artifact_dir
            try:
                training = train_xgboost_pipeline(silver_df, model_features, run_id, blob, cfg)
            finally:
                trainer_module.ARTIFACTS_DIR = shared_artifact_dir
        else:
            training = train_xgboost_pipeline(silver_df, model_features, run_id, blob, cfg)
        training_performance = _performance(train_wall, train_cpu, len(silver_df))
        record_stage_metrics("training", training_performance)
        gold_wall, gold_cpu = time.perf_counter(), time.process_time()
        gold_stats = publish_gold_layer(
            run_id=run_id,
            cleaning_report=cleaned.report,
            eda_summary=eda.summary,
            silver_correlations=correlations,
            training_output=training,
            bronze_stats=bronze_status["bronze_stats"],
            silver_stats=silver_stats,
            blob_paths=bundle.blob_paths,
            cosmos=cosmos,
            blob=blob,
            config=cfg,
            reset_container=False,
        )
        gold_performance = _performance(gold_wall, gold_cpu, len(silver_df))
        record_stage_metrics("gold_publish", gold_performance)
        # Publish local serving state and an explicit active-model pointer only after
        # both the model and its matching Silver state have been written.
        if not ready_manifest.get("benchmark"):
            blob.upload_json(cfg.models_blob_container, "active_model.json", {"run_id": run_id})
        stage_metrics = {
            "bronze_copy": bronze_status.get("performance", {}),
            "silver_cleaning": cleaning_performance,
            "silver_features": feature_performance,
            "training": training_performance,
            "gold_publish": gold_performance,
        }
        performance = _performance(wall_started, cpu_started, cleaned.report.get("raw_rows", 0))
        performance["cleaned_rows"] = int(len(cleaned.clean_sales))
        performance["silver_rows"] = int(len(silver_df))
        blob.upload_json(cfg.reports_blob_container, f"{run_id}/silver_result.json", {
            "silver_stats": silver_stats, "gold_stats": gold_stats,
            "metrics": training.get("metrics"),
            "cleaning_report": cleaned.report, "stage_metrics": stage_metrics,
            "silver_cleaned_stats": silver_cleaned_stats,
        })
        _status(run_id, "silver", "completed", model=f"{run_id}/xgb_model.pkl",
                rows_processed=performance["rows_processed"], cleaned_rows=performance["cleaned_rows"],
                silver_rows=performance["silver_rows"], stage_metrics=stage_metrics,
                performance=performance, benchmark_id=ready_manifest.get("benchmark_id"),
                benchmark_iteration=ready_manifest.get("benchmark_iteration"))
        log.info("Silver/model completed for %s", run_id)
    except Exception as exc:
        log.exception("Silver/model failed for %s", run_id)
        _status(run_id, "silver", "failed", error=str(exc))


def main() -> None:
    blob.ensure_containers()
    if STAGE not in {"bronze", "silver"}:
        raise ValueError("WORKER_STAGE must be 'bronze' or 'silver'")
    log.info("Starting %s worker; polling every %ss", STAGE, POLL_SECONDS)
    while True:
        for run_id in _runs_from_raw():
            try:
                if STAGE == "bronze":
                    try:
                        status = _read_json(cfg.reports_blob_container, f"{run_id}/bronze_status.json")
                    except ResourceNotFoundError:
                        # A ready raw run has no Bronze status until its first attempt.
                        status = {}
                    if status.get("state") == "completed":
                        continue
                if STAGE == "bronze":
                    process_bronze(run_id)
                else:
                    process_silver(run_id)
            except Exception:
                # A missing status blob is normal on first discovery; each run is
                # retried on the next poll if dependencies are still starting.
                log.exception("Could not process discovered run %s", run_id)
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
