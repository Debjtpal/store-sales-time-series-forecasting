"""Intensive EDA and correlation analysis run BEFORE writing data to Cosmos DB."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.cleaning import CleaningResult
from src.config import PipelineConfig, get_config


@dataclass
class EDAResult:
    enriched_df: pd.DataFrame
    selected_features: list[str]
    dropped_features: list[dict[str, Any]]
    summary: dict[str, Any]


def enrich_cleaned_data(cleaned: CleaningResult) -> pd.DataFrame:
    """Join cleaned sales with auxiliary tables and calendar attributes for EDA & Silver."""
    df = cleaned.clean_sales.copy()

    if not cleaned.clean_stores.empty:
        store_cols = [c for c in ("store_nbr", "city", "state", "type", "cluster") if c in cleaned.clean_stores.columns]
        df = df.merge(cleaned.clean_stores[store_cols], on="store_nbr", how="left")
    if "city" not in df.columns:
        df["city"] = "Unknown"
    if "state" not in df.columns:
        df["state"] = "Unknown"
    if "type" not in df.columns:
        df["type"] = "A"
    if "cluster" not in df.columns:
        df["cluster"] = 1

    if not cleaned.clean_oil.empty:
        df = df.merge(cleaned.clean_oil[["date", "dcoilwtico"]], on="date", how="left")
        df["dcoilwtico"] = df["dcoilwtico"].interpolate(method="linear").bfill().ffill().fillna(0.0)
    else:
        df["dcoilwtico"] = 0.0

    if not cleaned.clean_holidays.empty:
        hol = cleaned.clean_holidays.copy()
        hol["locale"] = hol.get("locale", pd.Series("National", index=hol.index)).fillna("National").astype(str).str.lower()
        hol["locale_name"] = hol.get("locale_name", pd.Series("", index=hol.index)).fillna("").astype(str).str.strip().str.lower()
        hol["type"] = hol.get("type", pd.Series("Holiday", index=hol.index)).fillna("Holiday").astype(str)
        hol["is_national_holiday"] = (hol["locale"] == "national").astype(int)
        hol["is_regional_holiday"] = (hol["locale"] == "regional").astype(int)
        hol["is_local_holiday"] = (hol["locale"] == "local").astype(int)
        hol["holiday_event"] = 1
        hol = hol[["date", "locale", "locale_name", "is_national_holiday", "is_regional_holiday", "is_local_holiday", "holiday_event"]]
        df = df.reset_index(drop=True)
        df["_sale_row_id"] = np.arange(len(df))
        df["_city_match"] = df["city"].astype(str).str.strip().str.lower()
        df["_state_match"] = df["state"].astype(str).str.strip().str.lower()
        df = df.merge(hol, on="date", how="left")
        locale_match = (
            ((df["locale"] == "national"))
            | ((df["locale"] == "regional") & (df["locale_name"] == df["_state_match"]))
            | ((df["locale"] == "local") & (df["locale_name"] == df["_city_match"]))
        )
        scoped = df[locale_match]
        holiday_flags = scoped.groupby("_sale_row_id").agg(
            is_holiday=("holiday_event", "max"),
            is_national_holiday=("is_national_holiday", "max"),
            is_regional_holiday=("is_regional_holiday", "max"),
            is_local_holiday=("is_local_holiday", "max"),
        )
        df = df.drop_duplicates("_sale_row_id").set_index("_sale_row_id", drop=False)
        for col in ("is_holiday", "is_national_holiday", "is_regional_holiday", "is_local_holiday"):
            df[col] = df.index.map(holiday_flags[col]).fillna(0).astype(int)
        df = df.drop(columns=["locale", "locale_name", "holiday_event", "_city_match", "_state_match", "_sale_row_id"]).reset_index(drop=True)
    else:
        for col in ("is_holiday", "is_national_holiday", "is_regional_holiday", "is_local_holiday"):
            df[col] = 0

    if not cleaned.clean_transactions.empty:
        tx = cleaned.clean_transactions[["date", "store_nbr", "transactions"]].drop_duplicates(
            ["date", "store_nbr"]
        )
        df = df.merge(tx, on=["date", "store_nbr"], how="left")
        store_tx_med = df.groupby("store_nbr")["transactions"].transform("median")
        df["transactions"] = df["transactions"].fillna(store_tx_med).fillna(0.0)
    else:
        df["transactions"] = 0.0

    # Calendar features
    dt = pd.to_datetime(df["date"])
    df["day_of_week"] = dt.dt.dayofweek.astype(int)
    df["day_of_month"] = dt.dt.day.astype(int)
    df["month"] = dt.dt.month.astype(int)
    df["quarter"] = dt.dt.quarter.astype(int)
    df["year"] = dt.dt.year.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_payday"] = ((df["day_of_month"] == 15) | dt.dt.is_month_end).astype(int)

    # Numeric encodings for correlation analysis
    df["store_type_enc"] = df["type"].astype("category").cat.codes.astype(int)
    df["family_enc"] = df["family"].astype("category").cat.codes.astype(int)
    df["city_enc"] = df["city"].astype("category").cat.codes.astype(int)
    df["state_enc"] = df["state"].astype("category").cat.codes.astype(int)

    return df


def _numeric_stats(series: pd.Series) -> dict[str, Any]:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return {"count": 0}
    q25, q50, q75, q95, q99 = s.quantile([0.25, 0.5, 0.75, 0.95, 0.99]).tolist()
    return {
        "count": int(len(s)),
        "mean": round(float(s.mean()), 4),
        "std": round(float(s.std(ddof=1)) if len(s) > 1 else 0.0, 4),
        "min": round(float(s.min()), 4),
        "p25": round(float(q25), 4),
        "median": round(float(q50), 4),
        "p75": round(float(q75), 4),
        "p95": round(float(q95), 4),
        "p99": round(float(q99), 4),
        "max": round(float(s.max()), 4),
        "iqr": round(float(q75 - q25), 4),
        "skewness": round(float(s.skew()) if len(s) > 2 else 0.0, 4),
        "kurtosis": round(float(s.kurt()) if len(s) > 3 else 0.0, 4),
        "zero_rate_pct": round(float((s == 0).mean() * 100.0), 2),
    }


def run_intensive_eda(
    cleaned: CleaningResult,
    config: PipelineConfig | None = None,
) -> EDAResult:
    """
    Perform intensive Exploratory Data Analysis and Pearson/Spearman correlation
    screening BEFORE persisting Bronze/Silver/Gold layers to Cosmos DB.
    """
    cfg = config or get_config()
    df = enrich_cleaned_data(cleaned)

    # Descriptive distributions
    numeric_cols = [c for c in ("sales", "onpromotion", "transactions", "dcoilwtico") if c in df.columns]
    distributions = {col: _numeric_stats(df[col]) for col in numeric_cols}

    # Correlation analysis against target 'sales'
    candidate_cols = [
        "onpromotion",
        "transactions",
        "dcoilwtico",
        "store_nbr",
        "cluster",
        "day_of_week",
        "day_of_month",
        "month",
        "quarter",
        "year",
        "is_weekend",
        "is_holiday",
        "is_national_holiday",
        "is_regional_holiday",
        "is_local_holiday",
        "is_payday",
        "store_type_enc",
        "family_enc",
        "city_enc",
        "state_enc",
    ]
    present_candidates = [c for c in candidate_cols if c in df.columns]

    # Sample up to 200k rows for fast Spearman rank correlation while keeping Pearson exact
    corr_df = df[["sales"] + present_candidates]
    pearson_mat = corr_df.corr(method="pearson").fillna(0.0)
    spearman_sample = corr_df.sample(n=min(len(corr_df), 100_000), random_state=42)
    spearman_mat = spearman_sample.corr(method="spearman").fillna(0.0)

    feature_correlations: list[dict[str, Any]] = []
    selected_features: list[str] = []
    dropped_features: list[dict[str, Any]] = []

    for feat in present_candidates:
        std_val = float(df[feat].std()) if len(df) > 1 else 0.0
        p_corr = float(pearson_mat.loc[feat, "sales"])
        s_corr = float(spearman_mat.loc[feat, "sales"])
        max_abs = max(abs(p_corr), abs(s_corr))

        if std_val == 0.0:
            dropped_features.append({"feature": feat, "reason": "zero_variance", "pearson_r": 0.0, "spearman_r": 0.0})
            keep = False
        elif max_abs < cfg.min_correlation_threshold and feat not in ("store_nbr", "family_enc", "day_of_week", "month", "transactions", "dcoilwtico", "is_holiday", "is_national_holiday", "is_regional_holiday", "is_local_holiday", "state_enc"):
            dropped_features.append(
                {
                    "feature": feat,
                    "reason": f"below_correlation_threshold ({max_abs:.4f} < {cfg.min_correlation_threshold})",
                    "pearson_r": round(p_corr, 4),
                    "spearman_r": round(s_corr, 4),
                }
            )
            keep = False
        else:
            selected_features.append(feat)
            keep = True

        feature_correlations.append(
            {
                "feature": feat,
                "pearson_r": round(p_corr, 4),
                "spearman_r": round(s_corr, 4),
                "abs_max_r": round(max_abs, 4),
                "selected": keep,
            }
        )

    feature_correlations.sort(key=lambda x: x["abs_max_r"], reverse=True)

    # Full compact correlation matrix (top 10 features + sales) for heatmap visualization
    top_matrix_cols = ["sales"] + [f["feature"] for f in feature_correlations[:10]]
    matrix_dict = {
        row: {col: round(float(pearson_mat.loc[row, col]), 4) for col in top_matrix_cols}
        for row in top_matrix_cols
    }

    # Domain breakdowns
    top_families = (
        df.groupby("family")["sales"]
        .agg(total_sales="sum", mean_sales="mean", records="count")
        .sort_values("total_sales", ascending=False)
        .head(12)
        .reset_index()
    )
    top_stores = (
        df.groupby(["store_nbr", "city", "type"])["sales"]
        .agg(total_sales="sum", mean_sales="mean", records="count")
        .sort_values("total_sales", ascending=False)
        .head(10)
        .reset_index()
    )
    monthly_trend = (
        df.assign(ym=df["date"].dt.to_period("M").astype(str))
        .groupby("ym")["sales"]
        .agg(total_sales="sum", mean_sales="mean")
        .reset_index()
        .sort_values("ym")
    )
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow_seasonality = (
        df.groupby("day_of_week")["sales"]
        .agg(mean_sales="mean", total_sales="sum")
        .reset_index()
        .sort_values("day_of_week")
    )
    dow_seasonality["day_name"] = dow_seasonality["day_of_week"].map(lambda i: dow_names[int(i)])

    holiday_impact = (
        df.groupby("is_holiday")["sales"]
        .agg(mean_sales="mean", records="count")
        .reset_index()
        .to_dict(orient="records")
    )

    summary = {
        "run_id": cleaned.report["run_id"],
        "overview": {
            "clean_rows": int(len(df)),
            "date_min": df["date"].min().strftime("%Y-%m-%d"),
            "date_max": df["date"].max().strftime("%Y-%m-%d"),
            "unique_dates": int(df["date"].nunique()),
            "unique_stores": int(df["store_nbr"].nunique()),
            "unique_families": int(df["family"].nunique()),
            "unique_cities": int(df["city"].nunique()),
            "total_sales": round(float(df["sales"].sum()), 2),
            "avg_daily_record_sales": round(float(df["sales"].mean()), 2),
        },
        "distributions": distributions,
        "feature_correlations": feature_correlations,
        "correlation_matrix": {
            "columns": top_matrix_cols,
            "values": matrix_dict,
        },
        "selected_base_features": selected_features,
        "dropped_features": dropped_features,
        "top_families": top_families.round(2).to_dict(orient="records"),
        "top_stores": top_stores.round(2).to_dict(orient="records"),
        "monthly_trend": monthly_trend.round(2).to_dict(orient="records"),
        "day_of_week_seasonality": dow_seasonality.round(2).to_dict(orient="records"),
        "holiday_impact": holiday_impact,
    }

    return EDAResult(
        enriched_df=df,
        selected_features=selected_features,
        dropped_features=dropped_features,
        summary=summary,
    )
