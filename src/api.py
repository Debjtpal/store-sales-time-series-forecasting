"""FastAPI service for Store Sales Medallion MLOps Pipeline and Forecasting Dashboard."""

from __future__ import annotations

import json
import pickle
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import make_asgi_app

from src.monitoring import (
    LAYER_AVAILABLE, LAYER_ESTIMATED_BYTES, configure_container_metrics,
    record_upload_metrics,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.azure_clients import BlobStorageManager, CosmosMedallionClient
from src.config import (
    ARTIFACTS_DIR,
    SAMPLE_EXCEL_DIR,
    STATIC_DIR,
    get_config,
)
from src.submission_scorer import score_sample_submission

cfg = get_config()
_cosmos_singleton: CosmosMedallionClient | None = None
_blob_singleton: BlobStorageManager | None = None
_UPLOAD_LATENCY_SAMPLES: list[float] = []


def _attach_upload_percentiles(metrics: dict[str, Any]) -> None:
    _UPLOAD_LATENCY_SAMPLES.append(float(metrics.get("latency_ms", 0)))
    del _UPLOAD_LATENCY_SAMPLES[:-500]
    metrics["latency_percentiles_ms"] = {
        f"p{pct}": round(float(np.percentile(_UPLOAD_LATENCY_SAMPLES, pct)), 2)
        for pct in (50, 95, 99)
    }


def _get_cosmos() -> CosmosMedallionClient:
    global _cosmos_singleton
    if _cosmos_singleton is None:
        _cosmos_singleton = CosmosMedallionClient(cfg)
    return _cosmos_singleton


def _get_blob() -> BlobStorageManager:
    global _blob_singleton
    if _blob_singleton is None:
        _blob_singleton = BlobStorageManager(cfg)
    return _blob_singleton

app = FastAPI(
    title="Store Sales Medallion MLOps API",
    description=(
        "End-to-end local MLOps Pipeline: Raw files -> Bronze Blob -> Silver cleaning/EDA/features "
        "-> XGBoost -> Gold metrics and forecasts, with upload and stage performance telemetry"
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
configure_container_metrics("api")
app.mount("/metrics", make_asgi_app(), name="prometheus-metrics")


class PredictRequest(BaseModel):
    date: str = Field(..., example="2017-08-20")
    store_nbr: int = Field(..., ge=1, example=1)
    family: str = Field(..., example="GROCERY I")
    onpromotion: int = Field(0, ge=0)
    dcoilwtico: float = Field(48.5, ge=0.0)
    transactions: float = Field(1800.0, ge=0.0)
    is_holiday: int = Field(0, ge=0, le=1)


def _get_gold_doc(doc_type: str) -> dict[str, Any]:
    try:
        cosmos = _get_cosmos()
        items = cosmos.query_layer(
            cfg.gold_container,
            f"SELECT * FROM c WHERE c.docType = '{doc_type}'",
            limit=1,
        )
        if items:
            return items[0]
    except Exception:
        pass

    # Fallback to local artifact cache if Cosmos hasn't been populated yet
    summary_path = ARTIFACTS_DIR / "latest_pipeline_run.json"
    if summary_path.exists():
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        mapping = {
            "removed_data_report": data.get("cleaning_report"),
            "eda_summary": data.get("eda_summary"),
            "model_metrics": data.get("training_output"),
            "feature_importance": data.get("training_output"),
            "forecast_summary": data.get("training_output"),
        }
        if doc_type in mapping and mapping[doc_type]:
            return mapping[doc_type]

    raise HTTPException(
        status_code=404,
        detail=f"No '{doc_type}' found yet. Upload an Excel sheet or run the pipeline first.",
    )


@app.get("/", include_in_schema=False)
def dashboard_home():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"message": "Dashboard UI not found. API docs at /docs"})
    return FileResponse(index_path)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    blob_ok = False
    cosmos_ok = False
    blob_containers: list[str] = []
    cosmos_layers: dict[str, int] = {}

    try:
        blob = _get_blob()
        blob.ensure_containers()
        blob_ok = True
        blob_containers = [
            cfg.raw_blob_container,
            cfg.bronze_blob_container,
            cfg.silver_blob_container,
            cfg.reports_blob_container,
            cfg.models_blob_container,
        ]
    except Exception as exc:
        blob_containers = [str(exc)]

    try:
        cosmos = _get_cosmos()
        cosmos.ensure_schema()
        cosmos_ok = True
        cosmos_layers = {
            cfg.bronze_container: cosmos.count_layer(cfg.bronze_container),
            cfg.silver_container: cosmos.count_layer(cfg.silver_container),
            cfg.gold_container: cosmos.count_layer(cfg.gold_container),
        }
    except Exception as exc:
        cosmos_layers = {"error": 0}
        _ = exc

    return {
        "status": "healthy" if (blob_ok and cosmos_ok) else "degraded",
        "azurite_blob": {"connected": blob_ok, "containers": blob_containers},
        "cosmos_db": {
            "connected": cosmos_ok,
            "endpoint": cfg.cosmos_endpoint,
            "database": cfg.cosmos_database,
            "ui_url": cfg.cosmos_ui_url,
            "layer_counts": cosmos_layers,
        },
        "pipeline_ready": (ARTIFACTS_DIR / "xgb_model.pkl").exists(),
    }


@app.post("/api/upload")
async def upload_excel_and_run(
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    """Queue raw Excel/CSV files for the independent pipeline workers."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    request_started = time.perf_counter()
    cpu_started = time.process_time()
    body_read_started = time.perf_counter()
    file_items: list[tuple[str, bytes]] = []
    for f in files:
        filename = Path(f.filename or "upload.xlsx").name
        ext = Path(filename).suffix.lower()
        if ext not in (".xlsx", ".xlsm", ".xls", ".csv"):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file '{filename}'. Please upload .xlsx, .xls, or .csv.",
            )
        content = await f.read()
        if not content:
            raise HTTPException(status_code=400, detail=f"Uploaded file '{filename}' is empty.")
        file_items.append((filename, content))
    body_read_ms = (time.perf_counter() - body_read_started) * 1000

    from src.ingestion import (
        count_source_rows,
        find_duplicate_batch_run,
        upload_batch_fingerprint,
        upload_files_to_blob,
    )

    blob = _get_blob()
    try:
        duplicate_run = find_duplicate_batch_run(file_items, blob, cfg)
        batch_sha256 = upload_batch_fingerprint(file_items)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    upload_metrics = {
        "latency_ms": round((time.perf_counter() - request_started) * 1000, 2),
        "computation_time_ms": 0.0,
        "cpu_time_ms": 0.0,
        "cpu_utilization_pct": 0.0,
        "bytes_received": sum(len(content) for _, content in file_items),
        "input_rows_by_file": {name: count_source_rows(name, content) or 0 for name, content in file_items},
    }
    upload_metrics["input_rows_total"] = sum(upload_metrics["input_rows_by_file"].values())
    if duplicate_run:
        upload_metrics["computation_time_ms"] = round(max(0.0, upload_metrics["latency_ms"] - body_read_ms), 2)
        upload_metrics["cpu_time_ms"] = round((time.process_time() - cpu_started) * 1000, 2)
        upload_metrics["cpu_utilization_pct"] = round(upload_metrics["cpu_time_ms"] / max(upload_metrics["latency_ms"], 0.001) * 100, 2)
        _attach_upload_percentiles(upload_metrics)
        record_upload_metrics(upload_metrics)
        return {
            "status": "already_queued",
            "duplicate": True,
            "run_id": duplicate_run,
            "blobs": [],
            "message": "This exact file batch was already uploaded; the existing pipeline run was reused.",
            "upload_metrics": upload_metrics,
        }

    run_id = f"upload_{batch_sha256[:20]}"
    uploaded = upload_files_to_blob(file_items, blob, run_id, cfg)
    upload_metrics["latency_ms"] = round((time.perf_counter() - request_started) * 1000, 2)
    upload_metrics["computation_time_ms"] = round(max(0.0, upload_metrics["latency_ms"] - body_read_ms), 2)
    upload_metrics["cpu_time_ms"] = round((time.process_time() - cpu_started) * 1000, 2)
    upload_metrics["cpu_utilization_pct"] = round(upload_metrics["cpu_time_ms"] / max(upload_metrics["latency_ms"], 0.001) * 100, 2)
    _attach_upload_percentiles(upload_metrics)
    record_upload_metrics(upload_metrics)
    blob.upload_json(cfg.reports_blob_container, f"{run_id}/upload_metrics.json", upload_metrics)
    return {"status": "queued", "duplicate": False, "run_id": run_id, "blobs": uploaded, "upload_metrics": upload_metrics}


def _percentiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None, "p99": None}
    return {f"p{pct}": round(float(np.percentile(values, pct)), 2) for pct in (50, 95, 99)}


@app.post("/api/pipeline/benchmark")
def start_five_run_benchmark() -> dict[str, Any]:
    """Queue five full pipeline executions using the latest uploaded raw batch."""
    blob = _get_blob()
    raw_runs = sorted(
        (item for item in blob.list_blobs(cfg.raw_blob_container) if item["name"].endswith("/_READY.json")),
        key=lambda item: item.get("last_modified") or "",
        reverse=True,
    )
    source_manifest = None
    source_run_id = None
    for entry in raw_runs:
        candidate_id = entry["name"].split("/", 1)[0]
        if candidate_id.startswith("bench_"):
            continue
        try:
            candidate = json.loads(blob.download_bytes(cfg.raw_blob_container, entry["name"]).decode("utf-8"))
            if candidate.get("files"):
                source_manifest, source_run_id = candidate, candidate_id
                break
        except Exception:
            continue
    if not source_manifest:
        raise HTTPException(status_code=409, detail="Upload a dataset before running the five-run benchmark.")

    benchmark_id = f"bench_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
    run_ids = []
    for iteration in range(1, 6):
        run_id = f"{benchmark_id}_run_{iteration}"
        marker = {
            "run_id": run_id, "files": source_manifest["files"],
            "source_run_id": source_run_id, "benchmark_id": benchmark_id,
            "benchmark_iteration": iteration, "benchmark": True,
        }
        blob.upload_json(cfg.raw_blob_container, f"{run_id}/_READY.json", marker,
                         metadata={"benchmark_id": benchmark_id, "benchmark_iteration": str(iteration)})
        run_ids.append(run_id)
    blob.upload_json(cfg.reports_blob_container, f"{benchmark_id}/benchmark.json", {
        "benchmark_id": benchmark_id, "source_run_id": source_run_id,
        "run_ids": run_ids, "iterations": 5, "state": "queued",
        "created_at": datetime.now(timezone.utc).isoformat(),
    })
    return {"benchmark_id": benchmark_id, "source_run_id": source_run_id, "run_ids": run_ids, "iterations": 5, "state": "queued"}


@app.get("/api/pipeline/benchmark/{benchmark_id}")
def get_five_run_benchmark(benchmark_id: str) -> dict[str, Any]:
    if not re.fullmatch(r"bench_[A-Za-z0-9_]+", benchmark_id):
        raise HTTPException(status_code=400, detail="Invalid benchmark ID.")
    blob = _get_blob()
    try:
        benchmark = json.loads(blob.download_bytes(cfg.reports_blob_container, f"{benchmark_id}/benchmark.json").decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=404, detail="Benchmark not found.") from exc
    runs = []
    for run_id in benchmark["run_ids"]:
        item: dict[str, Any] = {"run_id": run_id, "state": "queued"}
        try:
            item["bronze"] = json.loads(blob.download_bytes(cfg.reports_blob_container, f"{run_id}/bronze_status.json").decode("utf-8"))
            item["state"] = "bronze" if item["bronze"].get("state") == "completed" else item["bronze"].get("state", "queued")
        except Exception:
            pass
        try:
            item["silver"] = json.loads(blob.download_bytes(cfg.reports_blob_container, f"{run_id}/silver_status.json").decode("utf-8"))
            item["state"] = item["silver"].get("state", item["state"])
        except Exception:
            pass
        item["performance"] = {}
        if item.get("bronze", {}).get("performance") and item.get("silver", {}).get("performance"):
            bronze_perf, silver_perf = item["bronze"]["performance"], item["silver"]["performance"]
            duration = float(bronze_perf.get("duration_ms", 0)) + float(silver_perf.get("duration_ms", 0))
            cpu = float(bronze_perf.get("cpu_time_ms", 0)) + float(silver_perf.get("cpu_time_ms", 0))
            item["performance"] = {
                "duration_ms": round(duration, 2), "cpu_time_ms": round(cpu, 2),
                "cpu_utilization_pct": round(cpu / duration * 100, 2) if duration else 0,
                "rows_processed": int(item["silver"].get("rows_processed", 0)),
                "cleaned_rows": int(item["silver"].get("cleaned_rows", 0)),
                "silver_rows": int(item["silver"].get("silver_rows", 0)),
                "stage_metrics": item["silver"].get("stage_metrics", {}),
            }
        runs.append(item)
    states = [r["state"] for r in runs]
    terminal = len(runs) == 5 and all(s in {"completed", "failed"} for s in states)
    state = ("failed" if any(s == "failed" for s in states) else "completed") if terminal else "running"
    summary: dict[str, Any] = {"benchmark_id": benchmark_id, "source_run_id": benchmark["source_run_id"], "state": state, "iterations": 5, "runs": runs}
    finished = [r["performance"] for r in runs if r.get("performance")]
    if finished:
        summary["statistics"] = {
            "duration_ms": _percentiles([x["duration_ms"] for x in finished]),
            "cpu_time_ms": _percentiles([x["cpu_time_ms"] for x in finished]),
            "cpu_utilization_pct": _percentiles([x["cpu_utilization_pct"] for x in finished]),
            "rows_processed": _percentiles([x["rows_processed"] for x in finished]),
            "averages": {
                "duration_ms": round(float(np.mean([x["duration_ms"] for x in finished])), 2),
                "cpu_time_ms": round(float(np.mean([x["cpu_time_ms"] for x in finished])), 2),
                "cpu_utilization_pct": round(float(np.mean([x["cpu_utilization_pct"] for x in finished])), 2),
                "rows_processed": round(float(np.mean([x["rows_processed"] for x in finished])), 2),
            },
            "completed_runs": len(finished),
        }
    blob.upload_json(cfg.reports_blob_container, f"{benchmark_id}/benchmark_results.json", summary)
    if state == "completed":
        try:
            cosmos = _get_cosmos()
            cosmos.ensure_schema()
            cosmos.upsert_documents(cfg.gold_container, [{
                "id": benchmark_id, "docType": "pipeline_benchmark", "layer": "gold",
                "partitionKey": "pipeline_benchmark", **summary,
            }])
            summary["gold_persisted"] = True
        except Exception as exc:
            summary["gold_persisted"] = False
            summary["gold_persist_error"] = str(exc)
    return summary


@app.post("/api/pipeline/run-sample")
def run_sample_pipeline(dataset: str = Query("raw", pattern="^(raw|dirty)$")) -> dict[str, Any]:
    """Queue the packaged sample workbook through the independent pipeline workers."""
    filename = "store_sales_raw.xlsx" if dataset == "raw" else "store_sales_dirty_demo.xlsx"
    target = SAMPLE_EXCEL_DIR / filename
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Sample Excel file not found: {target}")
    from datetime import datetime, timezone
    from src.ingestion import (
        find_duplicate_batch_run,
        upload_batch_fingerprint,
        upload_files_to_blob,
    )

    file_items = [(filename, target.read_bytes())]
    blob = _get_blob()
    duplicate_run = find_duplicate_batch_run(file_items, blob, cfg)
    if duplicate_run:
        return {"status": "already_queued", "duplicate": True, "run_id": duplicate_run, "dataset": filename, "blobs": []}
    batch_sha256 = upload_batch_fingerprint(file_items)
    run_id = f"sample_{batch_sha256[:20]}"
    uploaded = upload_files_to_blob(file_items, blob, run_id, cfg)
    return {"status": "queued", "duplicate": False, "run_id": run_id, "dataset": filename, "blobs": uploaded}


@app.get("/api/blob/files")
def list_blob_files(container: str | None = None) -> dict[str, Any]:
    blob = _get_blob()
    files = blob.list_blobs(container_name=container)
    return {"count": len(files), "files": files}


@app.get("/api/reports/removed-data")
def get_removed_data_report() -> dict[str, Any]:
    return _get_gold_doc("removed_data_report")


@app.get("/api/reports/removed-data/csv")
def download_removed_data_csv():
    csv_path = ARTIFACTS_DIR / "removed_data_report.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="Removed data CSV report not generated yet.")
    return FileResponse(csv_path, media_type="text/csv", filename="removed_data_report.csv")


@app.get("/api/eda/summary")
def get_eda_summary() -> dict[str, Any]:
    return _get_gold_doc("eda_summary")


@app.get("/api/monitoring/layers")
def monitoring_layer_usage() -> dict[str, Any]:
    """Refresh layer counts and sampled serialized-size estimates for monitoring."""
    cosmos = _get_cosmos()
    containers = {
        "bronze": cfg.bronze_container,
        "silver": cfg.silver_container,
        "gold": cfg.gold_container,
    }
    layers: dict[str, Any] = {}
    for label, container in containers.items():
        try:
            count = cosmos.count_layer(container)
            sample = cosmos.query_layer(container, "SELECT * FROM c", limit=min(100, max(count, 1)))
            sample_bytes = sum(len(json.dumps(doc, ensure_ascii=False, default=str).encode("utf-8")) for doc in sample)
            average = sample_bytes / len(sample) if sample else 0.0
            estimate = round(average * count)
            LAYER_ESTIMATED_BYTES.labels(label).set(estimate)
            LAYER_AVAILABLE.labels(label).set(1)
            layers[label] = {
                "container": container, "document_count": count,
                "sample_documents": len(sample), "estimated_document_bytes": estimate,
                "estimated_document_mib": round(estimate / (1024 * 1024), 3),
                "available": True,
            }
        except Exception as exc:
            LAYER_AVAILABLE.labels(label).set(0)
            layers[label] = {"container": container, "available": False, "error": str(exc)}
    return {"database": cfg.cosmos_database, "generated_at": datetime.now(timezone.utc).isoformat(), "layers": layers}


@app.get("/api/cosmos/layers")
def get_cosmos_layers_overview() -> dict[str, Any]:
    cosmos = _get_cosmos()
    return cosmos.get_layer_overview()


@app.get("/api/cosmos/{layer}")
def query_cosmos_layer(
    layer: str,
    limit: int = Query(50, ge=1, le=500),
    family: str | None = None,
    doc_type: str | None = None,
) -> dict[str, Any]:
    valid = {cfg.bronze_container, cfg.silver_container, cfg.gold_container}
    if layer not in valid:
        raise HTTPException(status_code=400, detail=f"Invalid layer '{layer}'. Must be one of {sorted(valid)}.")

    cosmos = _get_cosmos()
    clauses = []
    if family:
        safe_fam = family.replace("'", "''")
        clauses.append(f"c.family = '{safe_fam}'")
    if doc_type:
        safe_dt = doc_type.replace("'", "''")
        clauses.append(f"c.docType = '{safe_dt}'")

    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM c{where}"
    items = cosmos.query_layer(layer, sql, limit=limit)
    total = cosmos.count_layer(layer)
    return {
        "database": cfg.cosmos_database,
        "container": layer,
        "total_documents": total,
        "returned": len(items),
        "cosmos_ui_url": cfg.cosmos_ui_url,
        "documents": items,
    }


@app.get("/api/model/metrics")
def get_model_metrics() -> dict[str, Any]:
    metrics_doc = _get_gold_doc("model_metrics")
    fi_doc = _get_gold_doc("feature_importance")
    return {
        "model_name": metrics_doc.get("model_name", "XGBRegressor"),
        "split_strategy": metrics_doc.get("split_strategy", "Chronological 70/20/10"),
        "splits": metrics_doc.get("splits", {}),
        "metrics": metrics_doc.get("metrics", {}),
        "hyperparameters": metrics_doc.get("hyperparameters", {}),
        "feature_importance": fi_doc.get("feature_importance", []),
        "silver_correlations": fi_doc.get("silver_correlations", []),
    }


@app.get("/api/forecast/filters")
def get_forecast_filters() -> dict[str, Any]:
    eval_path = ARTIFACTS_DIR / "eval_predictions.csv"
    if not eval_path.exists():
        return {"stores": [], "families": []}
    df = pd.read_csv(eval_path, usecols=["store_nbr", "family"])
    stores = sorted([int(s) for s in df["store_nbr"].unique()])
    families = sorted([str(f) for f in df["family"].unique()])
    return {"stores": stores, "families": families}


@app.get("/api/forecast")
def get_forecast(
    store_nbr: int | None = None,
    family: str | None = None,
    days_history: int = Query(120, ge=14, le=500),
) -> dict[str, Any]:
    eval_path = ARTIFACTS_DIR / "eval_predictions.csv"
    future_path = ARTIFACTS_DIR / "future_forecast.csv"
    if not eval_path.exists() or not future_path.exists():
        # Fall back to Gold summary in Cosmos DB
        gold_fc = _get_gold_doc("forecast_summary")
        return {
            "store_nbr": store_nbr,
            "family": family,
            "historical": gold_fc.get("daily_actual_vs_predicted", []),
            "future": gold_fc.get("daily_future_forecast", []),
            "family_summary": gold_fc.get("family_forecast_summary", []),
        }

    ev = pd.read_csv(eval_path)
    fut = pd.read_csv(future_path)

    if store_nbr is not None:
        ev = ev[ev["store_nbr"] == store_nbr]
        fut = fut[fut["store_nbr"] == store_nbr]
    if family:
        fam_u = family.strip().upper()
        ev = ev[ev["family"] == fam_u]
        fut = fut[fut["family"] == fam_u]

    daily_hist = (
        ev.groupby(["date", "split"], as_index=False)
        .agg(actual_sales=("sales", "sum"), predicted_sales=("predicted_sales", "sum"))
        .sort_values("date")
        .tail(days_history)
        .round(2)
    )
    daily_fut = (
        fut.groupby("date", as_index=False)
        .agg(predicted_sales=("predicted_sales", "sum"))
        .sort_values("date")
        .round(2)
    )

    fam_test = (
        ev[ev["split"] == "test"]
        .groupby("family", as_index=False)
        .agg(test_actual_sales=("sales", "sum"), test_predicted_sales=("predicted_sales", "sum"))
    )
    fam_fut = (
        fut.groupby("family", as_index=False)
        .agg(future_forecast_sales=("predicted_sales", "sum"))
    )
    fam_sum = fam_test.merge(fam_fut, on="family", how="outer").fillna(0.0).round(2)
    fam_sum = fam_sum.sort_values("future_forecast_sales", ascending=False)

    return {
        "store_nbr": store_nbr,
        "family": family,
        "historical": daily_hist.to_dict(orient="records"),
        "future": daily_fut.to_dict(orient="records"),
        "family_summary": fam_sum.head(20).to_dict(orient="records"),
    }


@app.post("/api/forecast/predict")
def predict_single(req: PredictRequest) -> dict[str, Any]:
    """On-demand XGBoost sales prediction using latest Silver series state + request inputs."""
    model_path = ARTIFACTS_DIR / "xgb_model.pkl"
    silver_path = ARTIFACTS_DIR / "silver_aggregated.csv"
    if not model_path.exists() or not silver_path.exists():
        raise HTTPException(status_code=404, detail="Trained XGBoost model not found. Run pipeline first.")

    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    model = bundle["model"]
    feature_names: list[str] = bundle["feature_names"]
    state_enc_map = bundle.get("category_maps", {}).get("state_enc", {})

    silver_df = pd.read_csv(silver_path)
    fam_u = req.family.strip().upper()
    sub = silver_df[(silver_df["store_nbr"] == req.store_nbr) & (silver_df["family"] == fam_u)].sort_values("date")
    if sub.empty:
        # Fallback to family average if specific (store, family) wasn't active
        sub = silver_df[silver_df["family"] == fam_u].sort_values("date")
    if sub.empty:
        sub = silver_df.sort_values("date")

    last_row = sub.iloc[-1].to_dict()
    dt = pd.to_datetime(req.date)

    row_features: dict[str, float] = {
        "onpromotion": float(req.onpromotion),
        "transactions": float(req.transactions),
        "dcoilwtico": float(req.dcoilwtico),
        "store_nbr": float(req.store_nbr),
        "cluster": float(last_row.get("cluster", 1)),
        "day_of_week": float(dt.dayofweek),
        "day_of_month": float(dt.day),
        "month": float(dt.month),
        "quarter": float(dt.quarter),
        "year": float(dt.year),
        "is_weekend": float(1 if dt.dayofweek >= 5 else 0),
        "is_holiday": float(req.is_holiday),
        "is_payday": float(1 if (dt.day == 15 or dt.is_month_end) else 0),
        "store_type_enc": float(last_row.get("store_type_enc", 0)),
        "family_enc": float(last_row.get("family_enc", 0)),
        "city_enc": float(last_row.get("city_enc", 0)),
        "state_enc": float(last_row.get("state_enc", state_enc_map.get(str(last_row.get("state", "")), 0))),
        "is_national_holiday": float(req.is_holiday),
        "is_regional_holiday": 0.0,
        "is_local_holiday": 0.0,
        "sales_lag_1": float(last_row.get("sales", 0.0)),
        "sales_lag_7": float(sub["sales"].tail(7).iloc[0] if len(sub) >= 7 else last_row.get("sales_lag_7", 0.0)),
        "sales_lag_14": float(sub["sales"].tail(14).iloc[0] if len(sub) >= 14 else last_row.get("sales_lag_14", 0.0)),
        "sales_lag_28": float(sub["sales"].tail(28).iloc[0] if len(sub) >= 28 else last_row.get("sales_lag_28", 0.0)),
        "rolling_mean_7": float(sub["sales"].tail(7).mean()),
        "rolling_mean_14": float(sub["sales"].tail(14).mean()),
        "rolling_std_7": float(sub["sales"].tail(7).std(ddof=1)) if len(sub.tail(7)) > 1 else 0.0,
        "promo_rolling_7": float(sub["onpromotion"].tail(7).mean()),
        "series_expanding_mean": float(sub["sales"].mean()),
    }

    X_pred = pd.DataFrame([[row_features.get(fn, 0.0) for fn in feature_names]], columns=feature_names)
    pred_sales = float(np.clip(np.expm1(model.predict(X_pred))[0], 0.0, None))

    result = {
        "date": dt.strftime("%Y-%m-%d"),
        "store_nbr": req.store_nbr,
        "family": fam_u,
        "predicted_sales": round(pred_sales, 2),
        "model_run_id": bundle.get("run_id"),
    }
    # Append prediction events to Gold without resetting the analytics layer.
    try:
        event_time = datetime.now(timezone.utc).isoformat()
        _get_cosmos().upsert_documents(
            cfg.gold_container,
            [{
                "id": f"prediction_{event_time}_{req.store_nbr}_{abs(hash(fam_u))}",
                "docType": "prediction",
                "layer": "gold",
                "partitionKey": "prediction",
                "created_at": event_time,
                **result,
            }],
            max_workers=1,
        )
        result["gold_written"] = True
    except Exception as exc:
        # Keep inference available if the analytics sink is temporarily unavailable.
        result["gold_written"] = False
        result["gold_write_error"] = str(exc)
    return result


@app.post("/api/submission/evaluate")
async def evaluate_sample_submission(
    submission_file: UploadFile | None = File(None),
    test_file: UploadFile | None = File(None),
) -> dict[str, Any]:
    """
    Score sample_submission.csv (+ test.csv) with trained XGBoost model,
    compute testing accuracy, and generate executive & operational business insights.
    """
    try:
        sub_bytes = await submission_file.read() if submission_file is not None else None
        tst_bytes = await test_file.read() if test_file is not None else None
        return score_sample_submission(submission_bytes=sub_bytes, test_bytes=tst_bytes, config=cfg)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Submission scoring failed: {exc}") from exc


@app.get("/api/submission/latest")
def get_latest_submission_evaluation() -> dict[str, Any]:
    path = ARTIFACTS_DIR / "latest_submission_evaluation.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        return score_sample_submission(config=cfg)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/submission/download")
def download_predicted_submission():
    pred_path = ARTIFACTS_DIR / "predicted_submission.csv"
    if not pred_path.exists():
        raise HTTPException(status_code=404, detail="predicted_submission.csv not generated yet.")
    return FileResponse(pred_path, media_type="text/csv", filename="predicted_submission.csv")
