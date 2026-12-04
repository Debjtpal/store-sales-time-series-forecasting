"""Medallion Architecture (Bronze, Silver, Gold) transformations and Cosmos DB persistence."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.azure_clients import BlobStorageManager, CosmosMedallionClient
from src.config import ARTIFACTS_DIR, PipelineConfig, get_config
from src.eda import EDAResult

logger = logging.getLogger(__name__)


def _safe_cosmos_id(value: str) -> str:
    """Cosmos DB ids cannot contain '/', '\\', '?', or '#'."""
    import re
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def _sanitize_value(v: Any) -> Any:
    """Recursively convert numpy/pandas scalars and NaNs into JSON-safe Python primitives."""
    if isinstance(v, dict):
        return {str(k): _sanitize_value(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_sanitize_value(item) for item in v]
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) or np.isinf(v) else round(float(v), 4)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.ndarray):
        return [_sanitize_value(item) for item in v.tolist()]
    if v is None or v is pd.NA or v is pd.NaT:
        return None
    return v


def _sanitize_for_cosmos(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert records into JSON-safe dictionaries for Azure Cosmos DB."""
    return [_sanitize_value(rec) for rec in records]


def _curate_representative_subset(df: pd.DataFrame, max_docs: int) -> pd.DataFrame:
    """
    Do not dump all raw rows blindly into Cosmos DB; select a clean, recent,
    stratified subset across families/stores up to max_docs.
    """
    if len(df) <= max_docs:
        return df.copy()
    ordered = df.sort_values(["date", "store_nbr", "family"], ascending=[False, True, True])
    # Take most recent window balanced across product families
    recent_pool = ordered.head(max_docs * 3)
    per_family = max(1, max_docs // max(1, recent_pool["family"].nunique()))
    sampled = (
        recent_pool.groupby("family", group_keys=False)
        .head(per_family)
        .head(max_docs)
    )
    return sampled.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)



def publish_raw_bronze_layer(
    run_id: str,
    raw_blob_names: list[str],
    cosmos: CosmosMedallionClient,
    blob: BlobStorageManager,
    config: PipelineConfig | None = None,
) -> dict[str, Any]:
    """Copy unmodified uploaded objects into Bronze and publish a raw-source manifest."""
    cfg = config or get_config()
    raw_entries = {
        item["name"]: item for item in blob.list_blobs(cfg.raw_blob_container)
    }
    bronze_files: list[str] = []
    file_records: list[dict[str, Any]] = []
    for raw_name in raw_blob_names:
        raw_entry = raw_entries.get(raw_name, {})
        metadata = {str(k): str(v) for k, v in (raw_entry.get("metadata") or {}).items()}
        filename = metadata.get("original_filename", Path(raw_name).name)
        content = None
        digest = metadata.get("sha256")
        if not digest:
            content = blob.download_bytes(cfg.raw_blob_container, raw_name)
            digest = hashlib.sha256(content).hexdigest()
        bronze_name = f"objects/{digest}/{filename}"
        if not blob.blob_exists(cfg.bronze_blob_container, bronze_name):
            if content is None:
                content = blob.download_bytes(cfg.raw_blob_container, raw_name)
            blob.upload_bytes(
                cfg.bronze_blob_container,
                bronze_name,
                content,
                metadata={
                    "run_id": run_id,
                    "source_blob": raw_name,
                    "original_filename": filename,
                    "sha256": digest,
                    "size_bytes": str(len(content)),
                },
            )
        row_count_value = metadata.get("row_count")
        if row_count_value is None:
            if content is None:
                content = blob.download_bytes(cfg.raw_blob_container, raw_name)
            row_count_value = "0"
            if Path(filename).suffix.lower() == ".csv" and content:
                lines = content.count(b"\n") + (0 if content.endswith(b"\n") else 1)
                row_count_value = str(max(0, lines - 1))
            metadata["row_count"] = row_count_value
            metadata.setdefault("sha256", digest)
            metadata.setdefault("size_bytes", str(len(content)))
            metadata.setdefault("original_filename", filename)
            blob.set_blob_metadata(cfg.raw_blob_container, raw_name, metadata)
        row_count = int(row_count_value or 0)
        bronze_files.append(bronze_name)
        file_records.append({
            "id": _safe_cosmos_id(f"bronze_raw_{run_id}_{filename}"),
            "partitionKey": "_RAW_FILES",
            "docType": "raw_source_file",
            "layer": "bronze",
            "run_id": run_id,
            "source_file": filename,
            "source_blob": f"{cfg.raw_blob_container}/{raw_name}",
            "bronze_blob": f"{cfg.bronze_blob_container}/{bronze_name}",
            "sha256": digest,
            "size_bytes": int(raw_entry.get("size_bytes") or metadata.get("size_bytes", 0)),
            "raw_rows": row_count,
        })

    manifest = {
        "run_id": run_id,
        "files": bronze_files,
        "source_files": [r["source_file"] for r in file_records],
        "rows_by_file": {r["source_file"]: r["raw_rows"] for r in file_records},
        "raw_rows": sum(r["raw_rows"] for r in file_records),
        "sales_rows": next((r["raw_rows"] for r in file_records if r["source_file"].casefold() == "train.csv"), 0),
        "bytes_copied": sum(r["size_bytes"] for r in file_records),
    }
    blob.upload_json(cfg.bronze_blob_container, f"{run_id}/_BRONZE_MANIFEST.json", manifest)
    docs = _sanitize_for_cosmos(file_records)
    cosmos.upsert_documents(cfg.bronze_container, docs)
    return {**manifest, "cosmos_docs_written": len(docs)}


def publish_silver_cleaned_layer(
    cleaned_df: pd.DataFrame,
    run_id: str,
    cleaning_report: dict[str, Any],
    cosmos: CosmosMedallionClient,
    blob: BlobStorageManager,
    config: PipelineConfig | None = None,
    reset_container: bool = False,
) -> dict[str, Any]:
    """Persist the cleaned row-grain data in Silver before feature aggregation."""
    cfg = config or get_config()
    csv_bytes = cleaned_df.to_csv(index=False).encode("utf-8")
    blob.upload_bytes(cfg.silver_blob_container, f"{run_id}/silver_cleaned.csv", csv_bytes)
    if reset_container:
        cosmos.reset_container(cfg.silver_container)
    manifest = {
        "id": _safe_cosmos_id(f"silver_cleaned_manifest_{run_id}"),
        "partitionKey": "_CLEANED",
        "docType": "silver_cleaned_manifest",
        "layer": "silver_cleaned_manifest",
        "run_id": run_id,
        "cleaned_rows": int(len(cleaned_df)),
        "raw_rows": int(cleaning_report.get("raw_rows", 0)),
        "removed_rows": int(cleaning_report.get("total_removed_rows", 0)),
        "cleaned_blob": f"{cfg.silver_blob_container}/{run_id}/silver_cleaned.csv",
    }
    written = cosmos.upsert_documents(cfg.silver_container, [manifest])
    return {
        "cleaned_rows": int(len(cleaned_df)),
        "removed_rows": int(cleaning_report.get("total_removed_rows", 0)),
        "silver_cleaned_blob": manifest["cleaned_blob"],
        "cosmos_docs_written": written,
    }

def publish_bronze_layer(
    eda: EDAResult,
    cosmos: CosmosMedallionClient,
    blob: BlobStorageManager,
    config: PipelineConfig | None = None,
    reset_container: bool = True,
) -> dict[str, Any]:
    """
    Persist intensively cleaned, correlation-screened records into Cosmos DB bronze_layer
    and save the full cleaned Bronze CSV/JSON summary to Azure Blob Storage.
    """
    cfg = config or get_config()
    df = eda.enriched_df.copy()

    # Keep only core keys + correlation-selected columns (exclude dropped low-corr columns)
    core_cols = ["id", "date", "store_nbr", "family", "sales", "city", "state", "type"]
    keep_cols = []
    for c in core_cols + eda.selected_features:
        if c in df.columns and c not in keep_cols:
            keep_cols.append(c)
    bronze_df = df[keep_cols].copy()

    # Silver needs the enriched source fields (transactions, holiday scope,
    # encodings, etc.), so retain the complete enriched frame in Blob Bronze.
    # Cosmos remains a compact, correlation-screened browsing layer.
    bronze_blob_df = eda.enriched_df.copy()
    bronze_csv_bytes = bronze_blob_df.to_csv(index=False).encode("utf-8")
    blob.upload_bytes(cfg.bronze_blob_container, f"{eda.summary['run_id']}/bronze_clean.csv", bronze_csv_bytes)
    bronze_blob_df.to_csv(ARTIFACTS_DIR / "bronze_clean.csv", index=False)

    # Curate representative clean docs for Cosmos DB bronze_layer
    curated = _curate_representative_subset(bronze_df, cfg.cosmos_bronze_max_docs)
    curated["date_str"] = pd.to_datetime(curated["date"]).dt.strftime("%Y-%m-%d")
    curated["id"] = curated.apply(
        lambda r: _safe_cosmos_id(f"bronze_{r['date_str']}_{int(r['store_nbr'])}_{r['family']}"),
        axis=1,
    )
    curated["partitionKey"] = curated["family"].astype(str)
    curated["layer"] = "bronze"
    curated["run_id"] = eda.summary["run_id"]
    curated["date"] = curated["date_str"]
    curated = curated.drop(columns=["date_str"])

    if reset_container:
        cosmos.reset_container(cfg.bronze_container)

    docs = _sanitize_for_cosmos(curated.to_dict(orient="records"))
    manifest = {
        "id": f"bronze_manifest_{eda.summary['run_id']}",
        "partitionKey": "_MANIFEST",
        "layer": "bronze_manifest",
        "run_id": eda.summary["run_id"],
        "total_clean_rows": int(len(bronze_df)),
        "bronze_blob_rows": int(len(bronze_blob_df)),
        "cosmos_docs_stored": len(docs),
        "retained_columns": keep_cols,
        "dropped_columns": [d["feature"] for d in eda.dropped_features],
    }
    written = cosmos.upsert_documents(cfg.bronze_container, [manifest] + docs)
    return {
        "total_clean_rows": int(len(bronze_df)),
        "cosmos_docs_written": written,
        "retained_columns": keep_cols,
    }


def build_silver_features(eda: EDAResult) -> tuple[pd.DataFrame, list[str], list[dict[str, Any]]]:
    """
    Aggregate cleaned Bronze data into daily (date, store_nbr, family) Silver layer
    with time-series lags, rolling statistics, calendar, oil, holiday & transaction features.
    """
    df = eda.enriched_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # Daily aggregation per (date, store_nbr, family)
    agg_df = (
        df.groupby(["date", "store_nbr", "family"], as_index=False)
        .agg(
            sales=("sales", "sum"),
            onpromotion=("onpromotion", "sum"),
            transactions=("transactions", "mean"),
            dcoilwtico=("dcoilwtico", "mean"),
            is_holiday=("is_holiday", "max"),
            is_national_holiday=("is_national_holiday", "max"),
            is_regional_holiday=("is_regional_holiday", "max"),
            is_local_holiday=("is_local_holiday", "max"),
            cluster=("cluster", "first"),
            city=("city", "first"),
            state=("state", "first"),
            type=("type", "first"),
            day_of_week=("day_of_week", "first"),
            day_of_month=("day_of_month", "first"),
            month=("month", "first"),
            quarter=("quarter", "first"),
            year=("year", "first"),
            is_weekend=("is_weekend", "first"),
            is_payday=("is_payday", "first"),
            store_type_enc=("store_type_enc", "first"),
            family_enc=("family_enc", "first"),
            city_enc=("city_enc", "first"),
            state_enc=("state_enc", "first"),
        )
        .sort_values(["store_nbr", "family", "date"])
        .reset_index(drop=True)
    )

    grp = agg_df.groupby(["store_nbr", "family"], sort=False)

    # Time-series lag & rolling features (computed strictly from past values)
    agg_df["sales_lag_1"] = grp["sales"].shift(1)
    agg_df["sales_lag_7"] = grp["sales"].shift(7)
    agg_df["sales_lag_14"] = grp["sales"].shift(14)
    agg_df["sales_lag_28"] = grp["sales"].shift(28)

    shifted_sales = grp["sales"].shift(1)
    agg_df["rolling_mean_7"] = (
        shifted_sales.groupby([agg_df["store_nbr"], agg_df["family"]])
        .transform(lambda s: s.rolling(7, min_periods=1).mean())
    )
    agg_df["rolling_mean_14"] = (
        shifted_sales.groupby([agg_df["store_nbr"], agg_df["family"]])
        .transform(lambda s: s.rolling(14, min_periods=1).mean())
    )
    agg_df["rolling_std_7"] = (
        shifted_sales.groupby([agg_df["store_nbr"], agg_df["family"]])
        .transform(lambda s: s.rolling(7, min_periods=2).std())
        .fillna(0.0)
    )
    agg_df["promo_rolling_7"] = (
        grp["onpromotion"]
        .transform(lambda s: s.rolling(7, min_periods=1).mean())
    )
    agg_df["series_expanding_mean"] = (
        shifted_sales.groupby([agg_df["store_nbr"], agg_df["family"]])
        .transform(lambda s: s.expanding(min_periods=1).mean())
    )

    # Fill initial lag NaNs cleanly using series_expanding_mean or 0.0
    fallback = agg_df["series_expanding_mean"].fillna(0.0)
    for lag_col in ("sales_lag_1", "sales_lag_7", "sales_lag_14", "sales_lag_28", "rolling_mean_7", "rolling_mean_14"):
        agg_df[lag_col] = agg_df[lag_col].fillna(fallback).fillna(0.0)
    agg_df["series_expanding_mean"] = agg_df["series_expanding_mean"].fillna(0.0)

    # Candidate ML feature columns
    base_selected = set(eda.selected_features)
    engineered_cols = [
        "sales_lag_1",
        "sales_lag_7",
        "sales_lag_14",
        "sales_lag_28",
        "rolling_mean_7",
        "rolling_mean_14",
        "rolling_std_7",
        "promo_rolling_7",
        "series_expanding_mean",
    ]
    model_features = [c for c in eda.selected_features if c in agg_df.columns] + engineered_cols
    # Deduplicate preserving order
    model_features = list(dict.fromkeys(model_features))

    # Compute correlation of Silver ML features with target 'sales'
    corr_cols = ["sales"] + model_features
    corr_series = agg_df[corr_cols].corr(method="pearson")["sales"].fillna(0.0)
    silver_correlations = [
        {
            "feature": col,
            "pearson_r": round(float(corr_series[col]), 4),
            "abs_r": round(abs(float(corr_series[col])), 4),
            "selected": col in base_selected or col in engineered_cols,
        }
        for col in model_features
    ]
    silver_correlations.sort(key=lambda x: x["abs_r"], reverse=True)

    agg_df = agg_df.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)
    return agg_df, model_features, silver_correlations


def publish_silver_layer(
    silver_df: pd.DataFrame,
    run_id: str,
    silver_correlations: list[dict[str, Any]],
    cosmos: CosmosMedallionClient,
    blob: BlobStorageManager,
    config: PipelineConfig | None = None,
    reset_container: bool = True,
    write_local_artifact: bool = True,
) -> dict[str, Any]:
    """Save aggregated Silver layer to Blob Storage and Cosmos DB silver_layer."""
    cfg = config or get_config()

    silver_csv_bytes = silver_df.to_csv(index=False).encode("utf-8")
    blob.upload_bytes(cfg.silver_blob_container, f"{run_id}/silver_aggregated.csv", silver_csv_bytes)
    if write_local_artifact:
        silver_df.to_csv(ARTIFACTS_DIR / "silver_aggregated.csv", index=False)

    curated = _curate_representative_subset(silver_df, max(1, cfg.cosmos_silver_max_docs // 2))
    curated["date_str"] = pd.to_datetime(curated["date"]).dt.strftime("%Y-%m-%d")
    curated["id"] = curated.apply(
        lambda r: _safe_cosmos_id(f"silver_{r['date_str']}_{int(r['store_nbr'])}_{r['family']}"),
        axis=1,
    )
    curated["partitionKey"] = curated["family"].astype(str)
    curated["layer"] = "silver"
    curated["run_id"] = run_id
    curated["date"] = curated["date_str"]
    curated = curated.drop(columns=["date_str"])

    if reset_container:
        cosmos.reset_container(cfg.silver_container)

    docs = _sanitize_for_cosmos(curated.to_dict(orient="records"))
    manifest = {
        "id": f"silver_manifest_{run_id}",
        "partitionKey": "_MANIFEST",
        "layer": "silver_manifest",
        "run_id": run_id,
        "total_silver_rows": int(len(silver_df)),
        "cosmos_docs_stored": len(docs),
        "top_silver_correlations": silver_correlations[:10],
    }
    written = cosmos.upsert_documents(cfg.silver_container, [manifest] + docs)
    return {
        "total_silver_rows": int(len(silver_df)),
        "cosmos_docs_written": written,
        "silver_correlations": silver_correlations,
    }


def publish_gold_layer(
    run_id: str,
    cleaning_report: dict[str, Any],
    eda_summary: dict[str, Any],
    silver_correlations: list[dict[str, Any]],
    training_output: dict[str, Any],
    bronze_stats: dict[str, Any],
    silver_stats: dict[str, Any],
    blob_paths: list[str],
    cosmos: CosmosMedallionClient,
    blob: BlobStorageManager,
    config: PipelineConfig | None = None,
    reset_container: bool = True,
) -> dict[str, Any]:
    """Persist metrics, reports, feature importances, and forecast summaries into Cosmos DB gold_layer."""
    cfg = config or get_config()
    if reset_container:
        cosmos.reset_container(cfg.gold_container)

    docs: list[dict[str, Any]] = [
        {
            "id": f"gold_model_metrics_{run_id}",
            "docType": "model_metrics",
            "layer": "gold",
            "run_id": run_id,
            "model_name": "XGBRegressor",
            "split_strategy": "Chronological 70/20/10 (Train/Validation/Test)",
            "splits": training_output["splits"],
            "metrics": training_output["metrics"],
            "hyperparameters": training_output["hyperparameters"],
            "feature_count": len(training_output["feature_names"]),
            "feature_names": training_output["feature_names"],
        },
        {
            "id": f"gold_feature_importance_{run_id}",
            "docType": "feature_importance",
            "layer": "gold",
            "run_id": run_id,
            "feature_importance": training_output["feature_importance"],
            "silver_correlations": silver_correlations,
        },
        {
            "id": f"gold_eda_summary_{run_id}",
            "docType": "eda_summary",
            "layer": "gold",
            "run_id": run_id,
            "overview": eda_summary["overview"],
            "distributions": eda_summary["distributions"],
            "feature_correlations": eda_summary["feature_correlations"],
            "correlation_matrix": eda_summary["correlation_matrix"],
            "top_families": eda_summary["top_families"],
            "top_stores": eda_summary["top_stores"],
            "monthly_trend": eda_summary["monthly_trend"],
            "day_of_week_seasonality": eda_summary["day_of_week_seasonality"],
            "holiday_impact": eda_summary["holiday_impact"],
        },
        {
            "id": f"gold_removed_data_report_{run_id}",
            "docType": "removed_data_report",
            "layer": "gold",
            "run_id": run_id,
            "raw_rows": cleaning_report["raw_rows"],
            "cleaned_rows": cleaning_report["cleaned_rows"],
            "total_removed_rows": cleaning_report["total_removed_rows"],
            "retention_pct": cleaning_report["retention_pct"],
            "removed_pct": cleaning_report["removed_pct"],
            "removal_breakdown": cleaning_report["removal_breakdown"],
            "auxiliary_cleaning": cleaning_report["auxiliary_cleaning"],
            "sample_removed_records": cleaning_report["sample_removed_records"][:30],
        },
        {
            "id": f"gold_forecast_summary_{run_id}",
            "docType": "forecast_summary",
            "layer": "gold",
            "run_id": run_id,
            "horizon_days": cfg.forecast_horizon_days,
            "daily_actual_vs_predicted": training_output["daily_actual_vs_predicted"],
            "daily_future_forecast": training_output["daily_future_forecast"],
            "family_forecast_summary": training_output["family_forecast_summary"],
        },
        {
            "id": f"gold_pipeline_run_{run_id}",
            "docType": "pipeline_run",
            "layer": "gold",
            "run_id": run_id,
            "source_blob_paths": blob_paths,
            "bronze_stats": bronze_stats,
            "silver_stats": {
                "total_silver_rows": silver_stats["total_silver_rows"],
                "cosmos_docs_written": silver_stats["cosmos_docs_written"],
            },
            "test_metrics": training_output["metrics"]["test"],
        },
    ]

    # Also store per-family forecast metric docs for easy querying in Cosmos DB UI
    for row in training_output["family_forecast_summary"]:
        fam_slug = _safe_cosmos_id(str(row["family"]))
        docs.append(
            {
                "id": f"gold_family_metric_{run_id}_{fam_slug}",
                "docType": "family_forecast_metric",
                "layer": "gold",
                "run_id": run_id,
                **row,
            }
        )

    sanitized_docs = _sanitize_for_cosmos(docs)
    written = cosmos.upsert_documents(cfg.gold_container, sanitized_docs)

    # Save reports & Gold summary to Blob Storage
    blob.upload_json(cfg.reports_blob_container, f"{run_id}/removed_data_report.json", cleaning_report)
    blob.upload_json(cfg.reports_blob_container, f"{run_id}/eda_summary.json", eda_summary)
    blob.upload_json(cfg.models_blob_container, f"{run_id}/gold_metrics.json", training_output["metrics"])

    return {"cosmos_docs_written": written}
