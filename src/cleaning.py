"""Intensive data cleaning, validation, duplicate/invalid removal, and Removed Data Report."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, PipelineConfig, get_config
from src.ingestion import RawDatasetBundle


@dataclass
class CleaningResult:
    clean_sales: pd.DataFrame
    clean_stores: pd.DataFrame
    clean_oil: pd.DataFrame
    clean_holidays: pd.DataFrame
    clean_transactions: pd.DataFrame
    removed_records: pd.DataFrame
    report: dict[str, Any]


def _append_removed(
    removed_chunks: list[pd.DataFrame],
    df_bad: pd.DataFrame,
    reason: str,
) -> None:
    if df_bad.empty:
        return
    chunk = df_bad.copy()
    chunk["removal_reason"] = reason
    removed_chunks.append(chunk)


def _clean_auxiliary_tables(
    bundle: RawDatasetBundle,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    aux_stats: dict[str, int] = {}

    # Stores
    stores = bundle.stores.copy()
    if not stores.empty:
        before = len(stores)
        stores["store_nbr"] = pd.to_numeric(stores.get("store_nbr"), errors="coerce")
        stores = stores.dropna(subset=["store_nbr"]).drop_duplicates(subset=["store_nbr"])
        stores["store_nbr"] = stores["store_nbr"].astype(int)
        for col in ("city", "state", "type"):
            if col in stores.columns:
                stores[col] = stores[col].astype(str).str.strip().fillna("Unknown")
        if "cluster" in stores.columns:
            stores["cluster"] = pd.to_numeric(stores["cluster"], errors="coerce").fillna(0).astype(int)
        aux_stats["stores_removed"] = before - len(stores)

    # Oil (interpolate missing weekend/holiday dcoilwtico values)
    oil = bundle.oil.copy()
    if not oil.empty:
        before = len(oil)
        oil["date"] = pd.to_datetime(oil.get("date"), errors="coerce")
        oil["dcoilwtico"] = pd.to_numeric(oil.get("dcoilwtico"), errors="coerce")
        oil = oil.dropna(subset=["date"]).sort_values("date").drop_duplicates(subset=["date"])
        missing_oil = int(oil["dcoilwtico"].isna().sum())
        oil["dcoilwtico"] = oil["dcoilwtico"].interpolate(method="linear").bfill().ffill()
        oil.loc[oil["dcoilwtico"] < 0, "dcoilwtico"] = np.nan
        oil["dcoilwtico"] = oil["dcoilwtico"].bfill().ffill().fillna(0.0)
        aux_stats["oil_missing_interpolated"] = missing_oil
        aux_stats["oil_invalid_dates_removed"] = before - len(oil)

    # Holidays
    holidays = bundle.holidays.copy()
    if not holidays.empty:
        before = len(holidays)
        holidays["date"] = pd.to_datetime(holidays.get("date"), errors="coerce")
        holidays = holidays.dropna(subset=["date"])
        if "transferred" in holidays.columns:
            transferred_mask = holidays["transferred"].astype(str).str.lower().isin(["true", "1", "yes"])
            holidays = holidays[~transferred_mask]
        holidays = holidays[holidays.get("type", "Holiday") != "Work Day"]
        # Keep distinct same-day local/regional events; collapsing by date loses scope.
        holiday_key = [c for c in ("date", "type", "locale", "locale_name") if c in holidays.columns]
        holidays = holidays.drop_duplicates(subset=holiday_key or ["date"])
        holidays["is_holiday"] = 1
        aux_stats["holidays_filtered_or_deduped"] = before - len(holidays)

    # Transactions
    tx = bundle.transactions.copy()
    if not tx.empty:
        before = len(tx)
        tx["date"] = pd.to_datetime(tx.get("date"), errors="coerce")
        tx["store_nbr"] = pd.to_numeric(tx.get("store_nbr"), errors="coerce")
        tx["transactions"] = pd.to_numeric(tx.get("transactions"), errors="coerce")
        tx = tx.dropna(subset=["date", "store_nbr", "transactions"])
        tx = tx[(tx["store_nbr"] > 0) & (tx["transactions"] >= 0)]
        tx["store_nbr"] = tx["store_nbr"].astype(int)
        tx = tx.drop_duplicates(subset=["date", "store_nbr"])
        aux_stats["transactions_removed"] = before - len(tx)

    return stores, oil, holidays, tx, aux_stats


def clean_dataset(
    bundle: RawDatasetBundle,
    config: PipelineConfig | None = None,
) -> CleaningResult:
    """
    Intensively clean raw sales & auxiliary data:
      1. Remove exact duplicate rows
      2. Remove incomplete / missing required fields
      3. Remove invalid dates, negative/corrupt numeric values, unknown store_nbr
      4. Remove key duplicates on (date, store_nbr, family)
      5. Remove completely inactive zero-sales (store_nbr, family) series & extreme corrupt spikes
    Generates a full Removed Data Report and saves CSV/JSON artifacts.
    """
    cfg = config or get_config()
    raw_df = bundle.sales.copy()
    raw_count = len(raw_df)

    stores, oil, holidays, tx, aux_stats = _clean_auxiliary_tables(bundle)

    removed_chunks: list[pd.DataFrame] = []
    removal_counts: dict[str, int] = {
        "exact_duplicate": 0,
        "missing_required_fields": 0,
        "invalid_date": 0,
        "invalid_value": 0,
        "invalid_store_reference": 0,
        "key_duplicate": 0,
        "inactive_zero_sales_series": 0,
        "extreme_outlier": 0,
    }

    # Ensure required columns exist (assign default store_nbr=1 if absent in minimal custom sheet)
    if "store_nbr" not in raw_df.columns:
        raw_df["store_nbr"] = 1
    if "family" not in raw_df.columns:
        raw_df["family"] = "GENERAL"
    if "onpromotion" not in raw_df.columns:
        raw_df["onpromotion"] = 0

    df = raw_df.copy()

    # 1. Exact duplicate rows
    exact_dup_mask = df.duplicated(keep="first")
    if exact_dup_mask.any():
        bad = df[exact_dup_mask]
        removal_counts["exact_duplicate"] = int(len(bad))
        _append_removed(removed_chunks, bad, "exact_duplicate")
        df = df[~exact_dup_mask].copy()

    # 2. Missing / incomplete required fields (null, empty string, whitespace)
    for col in ("date", "store_nbr", "family", "sales"):
        if col not in df.columns:
            df[col] = np.nan
    str_empty_date = df["date"].isna() | (df["date"].astype(str).str.strip().isin(["", "nan", "None", "null", "NaT"]))
    str_empty_family = df["family"].isna() | (df["family"].astype(str).str.strip().isin(["", "nan", "None", "null"]))
    missing_mask = str_empty_date | str_empty_family | df["store_nbr"].isna() | df["sales"].isna()
    if missing_mask.any():
        bad = df[missing_mask]
        removal_counts["missing_required_fields"] = int(len(bad))
        _append_removed(removed_chunks, bad, "missing_required_fields")
        df = df[~missing_mask].copy()

    # 3. Invalid dates
    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    bad_date_mask = parsed_dates.isna() | (parsed_dates < "2000-01-01") | (parsed_dates > "2035-12-31")
    if bad_date_mask.any():
        bad = df[bad_date_mask]
        removal_counts["invalid_date"] = int(len(bad))
        _append_removed(removed_chunks, bad, "invalid_date")
        df = df[~bad_date_mask].copy()
        parsed_dates = parsed_dates[~bad_date_mask]
    df["date"] = parsed_dates.dt.normalize()

    # 4. Invalid numeric values (non-numeric or negative sales/store_nbr/onpromotion)
    df["family"] = df["family"].astype(str).str.strip().str.upper()
    num_store = pd.to_numeric(df["store_nbr"], errors="coerce")
    num_sales = pd.to_numeric(df["sales"], errors="coerce")
    num_promo = pd.to_numeric(df["onpromotion"], errors="coerce").fillna(0)

    bad_val_mask = (
        num_store.isna()
        | (num_store <= 0)
        | (num_store % 1 != 0)
        | num_sales.isna()
        | (num_sales < 0)
        | (num_promo < 0)
        | (~np.isfinite(num_sales))
    )
    if bad_val_mask.any():
        bad = df[bad_val_mask]
        removal_counts["invalid_value"] = int(len(bad))
        _append_removed(removed_chunks, bad, "invalid_value")
        df = df[~bad_val_mask].copy()
        num_store = num_store[~bad_val_mask]
        num_sales = num_sales[~bad_val_mask]
        num_promo = num_promo[~bad_val_mask]

    df["store_nbr"] = num_store.astype(int)
    df["sales"] = num_sales.astype(float)
    df["onpromotion"] = num_promo.astype(int)

    # 5. Unknown store reference (only when stores sheet exists and dataset uses store IDs in that range)
    if not stores.empty:
        valid_stores = set(stores["store_nbr"].unique())
        bad_store_mask = ~df["store_nbr"].isin(valid_stores)
        if bad_store_mask.any():
            bad = df[bad_store_mask]
            removal_counts["invalid_store_reference"] = int(len(bad))
            _append_removed(removed_chunks, bad, "invalid_store_reference")
            df = df[~bad_store_mask].copy()

    # 6. Duplicate business keys (date, store_nbr, family)
    key_dup_mask = df.duplicated(subset=["date", "store_nbr", "family"], keep="first")
    if key_dup_mask.any():
        bad = df[key_dup_mask]
        removal_counts["key_duplicate"] = int(len(bad))
        _append_removed(removed_chunks, bad, "key_duplicate")
        df = df[~key_dup_mask].copy()

    # 7. Drop completely inactive (store_nbr, family) pairs with zero historical sales
    if cfg.drop_inactive_zero_series and not df.empty:
        pair_sums = df.groupby(["store_nbr", "family"])["sales"].transform("sum")
        inactive_mask = pair_sums <= 0.0
        if inactive_mask.any():
            bad = df[inactive_mask]
            removal_counts["inactive_zero_sales_series"] = int(len(bad))
            _append_removed(removed_chunks, bad, "inactive_zero_sales_series")
            df = df[~inactive_mask].copy()

    # 8. Extreme corrupt outlier removal per family (sales > Q3 + mult * IQR when IQR > 0)
    if not df.empty and cfg.iqr_outlier_multiplier > 0:
        q1 = df.groupby("family")["sales"].transform(lambda s: s.quantile(0.25))
        q3 = df.groupby("family")["sales"].transform(lambda s: s.quantile(0.75))
        iqr = q3 - q1
        p999 = df.groupby("family")["sales"].transform(lambda s: s.quantile(0.999))
        upper_bound = q3 + cfg.iqr_outlier_multiplier * iqr
        outlier_mask = (iqr > 0) & (df["sales"] > upper_bound) & (df["sales"] > p999 * 2.0)
        if outlier_mask.any():
            bad = df[outlier_mask]
            removal_counts["extreme_outlier"] = int(len(bad))
            _append_removed(removed_chunks, bad, "extreme_outlier")
            df = df[~outlier_mask].copy()

    df = df.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)
    if "id" not in df.columns:
        df["id"] = np.arange(len(df), dtype=int)

    removed_df = pd.concat(removed_chunks, ignore_index=True) if removed_chunks else pd.DataFrame()
    total_removed = int(sum(removal_counts.values()))
    clean_count = int(len(df))
    retention_pct = round((clean_count / raw_count * 100.0), 2) if raw_count > 0 else 0.0

    # Save Removed Data Report artifacts
    removed_csv_path = ARTIFACTS_DIR / "removed_data_report.csv"
    if not removed_df.empty:
        removed_df.head(5000).to_csv(removed_csv_path, index=False)
    else:
        pd.DataFrame(columns=["date", "store_nbr", "family", "sales", "removal_reason"]).to_csv(
            removed_csv_path, index=False
        )

    sample_removed = []
    if not removed_df.empty:
        # Take balanced sample across removal reasons
        samples = (
            removed_df.groupby("removal_reason", group_keys=False)
            .head(15)
            .head(100)
        )
        sample_removed = samples.astype(str).to_dict(orient="records")

    report = {
        "run_id": bundle.run_id,
        "source_files": bundle.source_files,
        "raw_rows": raw_count,
        "cleaned_rows": clean_count,
        "total_removed_rows": total_removed,
        "retention_pct": retention_pct,
        "removed_pct": round(100.0 - retention_pct, 2) if raw_count > 0 else 0.0,
        "removal_breakdown": removal_counts,
        "auxiliary_cleaning": aux_stats,
        "sample_removed_records": sample_removed,
        "report_csv_path": str(removed_csv_path),
    }

    return CleaningResult(
        clean_sales=df,
        clean_stores=stores,
        clean_oil=oil,
        clean_holidays=holidays,
        clean_transactions=tx,
        removed_records=removed_df,
        report=report,
    )
