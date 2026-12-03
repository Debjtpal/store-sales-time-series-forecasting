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
from src.monitoring import configure_container_metrics

from src.azure_clients import BlobStorageManager, CosmosMedallionClient
from src.cleaning import clean_dataset
from src.config import ARTIFACTS_DIR, get_config
from src.eda import EDAResult, run_intensive_eda
from src.ingestion import load_bundle_from_blob
from src.medallion import (
    build_silver_features,
    publish_bronze_layer,
    publish_gold_layer,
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


def _runs_from_raw() -> list[str]:
    names = [item["name"] for item in blob.list_blobs(cfg.raw_blob_container)]
    ready = {name.split("/", 1)[0] for name in names if name.endswith("/_READY.json")}
    return sorted(ready)


def process_bronze(run_id: str) -> None:
    source_names = [
        item["name"] for item in blob.list_blobs(cfg.raw_blob_container)
        if item["name"].startswith(f"{run_id}/") and not item["name"].endswith("/_READY.json")
    ]
    if not source_names:
        return
    try:
        _status(run_id, "bronze", "running")
        cosmos.ensure_schema()
        bundle = load_bundle_from_blob(source_names, blob, run_id, cfg, use_reference_fallback=True)
        cleaned = clean_dataset(bundle, cfg)
        eda = run_intensive_eda(cleaned, cfg)
        bronze_stats = publish_bronze_layer(eda, cosmos, blob, cfg, reset_container=False)
        # Store stage outputs required by the downstream stage as durable run metadata.
        blob.upload_json(cfg.reports_blob_container, f"{run_id}/bronze_context.json", {
            "cleaning_report": cleaned.report,
            "eda_summary": eda.summary,
            "selected_features": eda.selected_features,
            "dropped_features": eda.dropped_features,
            "source_blob_paths": bundle.blob_paths,
            "bronze_stats": bronze_stats,
        })
        _status(run_id, "bronze", "completed", rows=bronze_stats["total_clean_rows"])
        log.info("Bronze completed for %s", run_id)
    except Exception as exc:
        log.exception("Bronze failed for %s", run_id)
        _status(run_id, "bronze", "failed", error=str(exc))


def process_silver(run_id: str) -> None:
    try:
        try:
            bronze_status = _read_json(cfg.reports_blob_container, f"{run_id}/bronze_status.json")
        except ResourceNotFoundError:
            # Bronze has not published its completion marker yet; this is a normal poll wait.
            return
        if bronze_status.get("state") != "completed":
            return
        try:
            state = _read_json(cfg.reports_blob_container, f"{run_id}/silver_status.json")
            if state.get("state") == "completed":
                return
        except Exception:
            pass

        _status(run_id, "silver", "running")
        cosmos.ensure_schema()
        context = _read_json(cfg.reports_blob_container, f"{run_id}/bronze_context.json")
        bronze_bytes = blob.download_bytes(cfg.bronze_blob_container, f"{run_id}/bronze_clean.csv")
        enriched = pd.read_csv(io.BytesIO(bronze_bytes), parse_dates=["date"])
        eda = EDAResult(
            enriched_df=enriched,
            selected_features=context.get("selected_features", []),
            dropped_features=context.get("dropped_features", []),
            summary=context["eda_summary"],
        )
        silver_df, model_features, correlations = build_silver_features(eda)
        silver_stats = publish_silver_layer(
            silver_df, run_id, correlations, cosmos, blob, cfg, reset_container=False
        )
        blob.upload_bytes(cfg.models_blob_container, f"{run_id}/silver_aggregated.csv", silver_df.to_csv(index=False).encode())
        silver_df.to_csv(ARTIFACTS_DIR / "silver_aggregated.csv", index=False)
        training = train_xgboost_pipeline(silver_df, model_features, run_id, blob, cfg)
        gold_stats = publish_gold_layer(
            run_id=run_id,
            cleaning_report=context["cleaning_report"],
            eda_summary=context["eda_summary"],
            silver_correlations=correlations,
            training_output=training,
            bronze_stats=context["bronze_stats"],
            silver_stats=silver_stats,
            blob_paths=context["source_blob_paths"],
            cosmos=cosmos,
            blob=blob,
            config=cfg,
            reset_container=False,
        )
        # Publish local serving state and an explicit active-model pointer only after
        # both the model and its matching Silver state have been written.
        blob.upload_json(cfg.models_blob_container, "active_model.json", {"run_id": run_id})
        blob.upload_json(cfg.reports_blob_container, f"{run_id}/silver_result.json", {
            "silver_stats": silver_stats, "gold_stats": gold_stats,
            "metrics": training.get("metrics"),
        })
        _status(run_id, "silver", "completed", model=f"{run_id}/xgb_model.pkl")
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
