"""Score sample_submission.csv with trained XGBoost model, compute testing accuracy, and generate business insights."""

from __future__ import annotations

import io
import json
import pickle
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.azure_clients import BlobStorageManager, CosmosMedallionClient
from src.config import ARTIFACTS_DIR, RAW_CSV_DIR, PipelineConfig, get_config
from src.medallion import _sanitize_value
from src.trainer import _compute_regression_metrics


def _load_reference_table(name: str) -> pd.DataFrame:
    path = RAW_CSV_DIR / f"{name}.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _prepare_test_features(
    submission_df: pd.DataFrame,
    test_df: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.Series | None, dict[str, Any]]:
    """
    Merge sample_submission.csv (id, sales) with test.csv (id, date, store_nbr, family, onpromotion)
    and check whether ground-truth sales labels are present or all-zero placeholders.
    """
    sub = submission_df.copy()
    sub.columns = [str(c).strip().lower() for c in sub.columns]

    actual_sales: pd.Series | None = None
    has_real_labels = False
    is_placeholder = False

    if "sales" in sub.columns:
        s_num = pd.to_numeric(sub["sales"], errors="coerce")
        non_null = s_num.dropna()
        if not non_null.empty and (non_null.abs().sum() > 0.0):
            has_real_labels = True
            actual_sales = s_num.fillna(0.0)
        else:
            is_placeholder = True

    # If the uploaded file already includes date, store_nbr, family directly
    if {"date", "store_nbr", "family"}.issubset(set(sub.columns)):
        merged = sub.copy()
    else:
        if test_df is None or test_df.empty:
            test_df = _load_reference_table("test")
        if test_df.empty:
            raise ValueError(
                "test.csv not found. Upload test.csv alongside sample_submission.csv or keep it in store-sales-time-series-forecasting/."
            )
        t_clean = test_df.copy()
        t_clean.columns = [str(c).strip().lower() for c in t_clean.columns]
        if "id" not in sub.columns or "id" not in t_clean.columns:
            raise ValueError("Both sample_submission.csv and test.csv must include an 'id' column.")
        merged = sub[["id"]].merge(t_clean, on="id", how="inner")
        if merged.empty:
            raise ValueError("No matching 'id' rows found between sample_submission.csv and test.csv.")
        if has_real_labels and actual_sales is not None:
            # Re-align actual_sales after inner merge
            label_map = dict(zip(sub["id"], actual_sales))
            actual_sales = merged["id"].map(label_map).astype(float)

    merged["date"] = pd.to_datetime(merged["date"], errors="coerce").dt.normalize()
    merged = merged.dropna(subset=["date", "store_nbr", "family"]).copy()
    merged["store_nbr"] = pd.to_numeric(merged["store_nbr"], errors="coerce").astype(int)
    merged["family"] = merged["family"].astype(str).str.strip().str.upper()
    if "onpromotion" not in merged.columns:
        merged["onpromotion"] = 0
    merged["onpromotion"] = pd.to_numeric(merged["onpromotion"], errors="coerce").fillna(0).astype(int)

    meta = {
        "submission_rows": int(len(sub)),
        "matched_test_rows": int(len(merged)),
        "labels_available": has_real_labels,
        "is_zero_placeholder_template": is_placeholder,
    }
    return merged, actual_sales, meta


def _generate_business_insights(
    scored_df: pd.DataFrame,
    silver_df: pd.DataFrame,
    accuracy_summary: dict[str, Any],
) -> dict[str, Any]:
    """Derive executive KPIs, segment drivers, promo/calendar effects, and actionable recommendations."""
    df = scored_df.copy()
    df["date_str"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    total_pred = float(df["predicted_sales"].sum())
    daily = (
        df.groupby("date_str", as_index=False)
        .agg(
            predicted_sales=("predicted_sales", "sum"),
            promoted_items=("onpromotion", "sum"),
            is_weekend=("is_weekend", "first"),
            is_payday=("is_payday", "first"),
            is_holiday=("is_holiday", "first"),
            dcoilwtico=("dcoilwtico", "mean"),
        )
        .sort_values("date_str")
    )
    avg_daily = float(daily["predicted_sales"].mean()) if not daily.empty else 0.0
    peak_row = daily.loc[daily["predicted_sales"].idxmax()] if not daily.empty else None
    low_row = daily.loc[daily["predicted_sales"].idxmin()] if not daily.empty else None

    # Trained-store historical comparison (apples-to-apples over identical stores)
    trained_stores = set(silver_df["store_nbr"].unique()) if not silver_df.empty else set()
    trained_sub = df[df["store_nbr"].isin(trained_stores)] if trained_stores else df
    trained_daily_avg = (
        float(trained_sub.groupby("date_str")["predicted_sales"].sum().mean())
        if not trained_sub.empty
        else avg_daily
    )

    silver_recent_daily = 0.0
    if not silver_df.empty:
        s_dates = pd.to_datetime(silver_df["date"])
        recent_cutoff = s_dates.max() - pd.Timedelta(days=15)
        recent_s = silver_df[s_dates >= recent_cutoff]
        if not recent_s.empty:
            silver_recent_daily = float(recent_s.groupby("date")["sales"].sum().mean())

    projected_lift_pct = (
        round((trained_daily_avg - silver_recent_daily) / silver_recent_daily * 100.0, 2)
        if silver_recent_daily > 0
        else 0.0
    )

    # Top Product Families + growth vs historical daily mean
    fam_pred = (
        df.groupby("family", as_index=False)
        .agg(
            predicted_sales=("predicted_sales", "sum"),
            avg_daily_pred=("predicted_sales", "mean"),
            total_promos=("onpromotion", "sum"),
        )
        .sort_values("predicted_sales", ascending=False)
    )
    fam_pred["share_pct"] = (fam_pred["predicted_sales"] / max(1e-9, total_pred) * 100.0).round(2)

    if not silver_df.empty:
        hist_fam = (
            silver_df.groupby("family", as_index=False)["sales"]
            .mean()
            .rename(columns={"sales": "hist_mean_sales"})
        )
        fam_pred = fam_pred.merge(hist_fam, on="family", how="left")
        fam_pred["hist_mean_sales"] = fam_pred["hist_mean_sales"].fillna(fam_pred["avg_daily_pred"])
        fam_pred["lift_vs_hist_pct"] = np.where(
            fam_pred["hist_mean_sales"] > 0,
            ((fam_pred["avg_daily_pred"] - fam_pred["hist_mean_sales"]) / fam_pred["hist_mean_sales"] * 100.0),
            0.0,
        ).round(2)
    else:
        fam_pred["hist_mean_sales"] = fam_pred["avg_daily_pred"]
        fam_pred["lift_vs_hist_pct"] = 0.0

    # Store & City Pareto analysis
    store_perf = (
        df.groupby(["store_nbr", "city", "type", "cluster"], as_index=False)
        .agg(predicted_sales=("predicted_sales", "sum"), total_promos=("onpromotion", "sum"))
        .sort_values("predicted_sales", ascending=False)
    )
    store_perf["share_pct"] = (store_perf["predicted_sales"] / max(1e-9, total_pred) * 100.0).round(2)
    top20_count = max(1, int(np.ceil(len(store_perf) * 0.20)))
    pareto_top20_share = round(float(store_perf.head(top20_count)["share_pct"].sum()), 2)

    city_perf = (
        df.groupby("city", as_index=False)
        .agg(predicted_sales=("predicted_sales", "sum"), stores=("store_nbr", "nunique"))
        .sort_values("predicted_sales", ascending=False)
    )
    city_perf["share_pct"] = (city_perf["predicted_sales"] / max(1e-9, total_pred) * 100.0).round(2)

    store_type_perf = (
        df.groupby("type", as_index=False)
        .agg(predicted_sales=("predicted_sales", "sum"), stores=("store_nbr", "nunique"))
        .sort_values("predicted_sales", ascending=False)
    )

    # Promotion impact
    promo_on = df[df["onpromotion"] > 0]["predicted_sales"]
    promo_off = df[df["onpromotion"] == 0]["predicted_sales"]
    mean_promo_on = float(promo_on.mean()) if not promo_on.empty else 0.0
    mean_promo_off = float(promo_off.mean()) if not promo_off.empty else 0.0
    promo_lift_pct = (
        round((mean_promo_on - mean_promo_off) / mean_promo_off * 100.0, 2)
        if mean_promo_off > 0
        else 0.0
    )

    # Weekend & Payday effects
    wknd = daily[daily["is_weekend"] == 1]["predicted_sales"]
    wkday = daily[daily["is_weekend"] == 0]["predicted_sales"]
    wknd_mean = float(wknd.mean()) if not wknd.empty else 0.0
    wkday_mean = float(wkday.mean()) if not wkday.empty else 0.0
    weekend_lift_pct = round((wknd_mean - wkday_mean) / wkday_mean * 100.0, 2) if wkday_mean > 0 else 0.0

    payday_sales = daily[daily["is_payday"] == 1]["predicted_sales"]
    non_payday_sales = daily[daily["is_payday"] == 0]["predicted_sales"]
    payday_lift_pct = (
        round((float(payday_sales.mean()) - float(non_payday_sales.mean())) / float(non_payday_sales.mean()) * 100.0, 2)
        if not payday_sales.empty and not non_payday_sales.empty and float(non_payday_sales.mean()) > 0
        else 0.0
    )

    # Dynamic, quantified business recommendations
    top3_fams = fam_pred.head(3)["family"].tolist()
    top3_share = round(float(fam_pred.head(3)["share_pct"].sum()), 1)
    top_city = city_perf.iloc[0] if not city_perf.empty else None
    top_store = store_perf.iloc[0] if not store_perf.empty else None
    rising_fams = fam_pred[fam_pred["predicted_sales"] > 1000].sort_values("lift_vs_hist_pct", ascending=False).head(3)

    recommendations: list[dict[str, str]] = []
    if top3_fams:
        recommendations.append(
            {
                "category": "Category Concentration",
                "impact": "High",
                "title": f"Top 3 families drive {top3_share}% of forecasted demand",
                "detail": (
                    f"{', '.join(top3_fams)} account for {top3_share}% of total forecasted sales "
                    f"({total_pred:,.0f} units). Prioritize safety stock and shelf replenishment for these lines."
                ),
            }
        )
    if top_store is not None and top_city is not None:
        recommendations.append(
            {
                "category": "Store & Regional Allocation",
                "impact": "High",
                "title": f"Top 20% of stores ({top20_count} stores) generate {pareto_top20_share}% of volume",
                "detail": (
                    f"Store #{int(top_store['store_nbr'])} ({top_store['city']}, Type {top_store['type']}) leads with "
                    f"{top_store['predicted_sales']:,.0f} forecasted units. {top_city['city']} is the #1 city "
                    f"({top_city['share_pct']}% share across {int(top_city['stores'])} stores)."
                ),
            }
        )
    recommendations.append(
        {
            "category": "Promotions & Pricing",
            "impact": "High" if promo_lift_pct > 15 else "Medium",
            "title": f"Promoted SKUs forecast +{promo_lift_pct}% higher average sales",
            "detail": (
                f"Items with active promotions average {mean_promo_on:,.1f} predicted units/day vs "
                f"{mean_promo_off:,.1f} without promotions across {int(df['onpromotion'].gt(0).sum()):,} promoted store-family-days."
            ),
        }
    )
    if peak_row is not None and low_row is not None:
        recommendations.append(
            {
                "category": "Demand Scheduling & Staffing",
                "impact": "Medium",
                "title": f"Peak demand on {peak_row['date_str']} ({peak_row['predicted_sales']:,.0f} units); weekend lift {weekend_lift_pct:+.1f}%",
                "detail": (
                    f"Daily demand swings from {low_row['predicted_sales']:,.0f} ({low_row['date_str']}) to "
                    f"{peak_row['predicted_sales']:,.0f} ({peak_row['date_str']}). Month-end payday lift is {payday_lift_pct:+.1f}%."
                ),
            }
        )
    if not rising_fams.empty:
        rf_text = ", ".join(
            f"{r['family']} ({r['lift_vs_hist_pct']:+.1f}%)" for _, r in rising_fams.iterrows()
        )
        recommendations.append(
            {
                "category": "Growth Momentum",
                "impact": "Medium",
                "title": "Fastest-rising categories vs historical baseline",
                "detail": f"Monitor upward momentum in {rf_text} and pre-position supplier orders ahead of stockouts.",
            }
        )

    holdout_test = accuracy_summary.get("holdout_test_metrics", {})
    recommendations.append(
        {
            "category": "Model Reliability",
            "impact": "Info",
            "title": f"XGBoost Holdout Test R² = {holdout_test.get('r2', '—')} (WAPE Accuracy {holdout_test.get('accuracy_pct', '—')}%)",
            "detail": (
                f"Trained on Silver layer with strict 70/20/10 chronological split; Test RMSLE = {holdout_test.get('rmsle', '—')} "
                f"and MAE = {holdout_test.get('mae', '—')}."
            ),
        }
    )

    return {
        "executive_kpis": {
            "total_predicted_sales": round(total_pred, 2),
            "avg_daily_sales": round(avg_daily, 2),
            "horizon_days": int(len(daily)),
            "unique_stores": int(df["store_nbr"].nunique()),
            "unique_families": int(df["family"].nunique()),
            "trained_stores_count": int(len(trained_stores)),
            "trained_stores_avg_daily_sales": round(trained_daily_avg, 2),
            "historical_recent_avg_daily_sales": round(silver_recent_daily, 2),
            "projected_volume_change_pct": projected_lift_pct,
            "peak_day": {
                "date": str(peak_row["date_str"]) if peak_row is not None else None,
                "sales": round(float(peak_row["predicted_sales"]), 2) if peak_row is not None else 0.0,
            },
            "lowest_day": {
                "date": str(low_row["date_str"]) if low_row is not None else None,
                "sales": round(float(low_row["predicted_sales"]), 2) if low_row is not None else 0.0,
            },
            "pareto_top20_stores_share_pct": pareto_top20_share,
            "promo_lift_pct": promo_lift_pct,
            "weekend_lift_pct": weekend_lift_pct,
            "payday_lift_pct": payday_lift_pct,
            "oil_price_avg": round(float(df["dcoilwtico"].mean()), 2),
        },
        "daily_forecast": daily.round(2).to_dict(orient="records"),
        "top_families": fam_pred.head(15).round(2).to_dict(orient="records"),
        "bottom_families": fam_pred.tail(8).sort_values("predicted_sales").round(2).to_dict(orient="records"),
        "top_stores": store_perf.head(12).round(2).to_dict(orient="records"),
        "top_cities": city_perf.head(10).round(2).to_dict(orient="records"),
        "store_type_breakdown": store_type_perf.round(2).to_dict(orient="records"),
        "recommendations": recommendations,
    }


def score_sample_submission(
    submission_bytes: bytes | None = None,
    test_bytes: bytes | None = None,
    config: PipelineConfig | None = None,
) -> dict[str, Any]:
    """
    Score sample_submission.csv (+ test.csv) using the trained XGBoost model,
    compute testing accuracy, write predicted_submission.csv, generate business insights,
    and persist results to Azurite Blob Storage & Cosmos DB gold_layer.
    """
    cfg = config or get_config()
    model_path = ARTIFACTS_DIR / "xgb_model.pkl"
    silver_path = ARTIFACTS_DIR / "silver_aggregated.csv"
    if not model_path.exists() or not silver_path.exists():
        raise FileNotFoundError("Trained model or Silver layer artifact not found. Run the MLOps pipeline first.")

    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    model = bundle["model"]
    feature_names: list[str] = bundle["feature_names"]
    cat_maps: dict[str, dict[str, int]] = bundle.get("category_maps", {})
    holdout_metrics = bundle.get("metrics", {})
    splits_meta = bundle.get("splits", {})

    # Load submission & test CSVs
    if submission_bytes is not None:
        sub_df = pd.read_csv(io.BytesIO(submission_bytes))
    else:
        sub_path = RAW_CSV_DIR / "sample_submission.csv"
        if not sub_path.exists():
            raise FileNotFoundError(f"sample_submission.csv not found at {sub_path}")
        sub_df = pd.read_csv(sub_path)

    test_df = pd.read_csv(io.BytesIO(test_bytes)) if test_bytes is not None else None
    merged, actual_sales, sub_meta = _prepare_test_features(sub_df, test_df)

    # Enrich with stores, oil, holidays, transactions baselines
    stores = _load_reference_table("stores")
    oil = _load_reference_table("oil")
    holidays = _load_reference_table("holidays_events")
    silver_df = pd.read_csv(silver_path)
    silver_df["date"] = pd.to_datetime(silver_df["date"])

    if not stores.empty:
        merged = merged.merge(stores[["store_nbr", "city", "state", "type", "cluster"]], on="store_nbr", how="left")
    for col, default in (("city", "Unknown"), ("state", "Unknown"), ("type", "A"), ("cluster", 1)):
        if col not in merged.columns:
            merged[col] = default
        merged[col] = merged[col].fillna(default)

    if not oil.empty:
        oil["date"] = pd.to_datetime(oil["date"], errors="coerce")
        oil["dcoilwtico"] = pd.to_numeric(oil["dcoilwtico"], errors="coerce")
        oil = oil.dropna(subset=["date"]).sort_values("date").drop_duplicates("date")
        oil["dcoilwtico"] = oil["dcoilwtico"].interpolate(method="linear").bfill().ffill().fillna(48.0)
        merged = merged.merge(oil[["date", "dcoilwtico"]], on="date", how="left")
        merged["dcoilwtico"] = merged["dcoilwtico"].interpolate(method="linear").bfill().ffill().fillna(48.0)
    else:
        merged["dcoilwtico"] = 48.0

    if not holidays.empty:
        holidays["date"] = pd.to_datetime(holidays["date"], errors="coerce")
        holidays = holidays.dropna(subset=["date"])
        if "transferred" in holidays.columns:
            holidays = holidays[~holidays["transferred"].astype(str).str.lower().isin(["true", "1", "yes"])]
        holidays = holidays[holidays.get("type", "Holiday") != "Work Day"].copy()
        locale_values = holidays["locale"] if "locale" in holidays.columns else pd.Series("National", index=holidays.index)
        locale_name_values = holidays["locale_name"] if "locale_name" in holidays.columns else pd.Series("", index=holidays.index)
        holidays["locale"] = locale_values.fillna("National").astype(str).str.lower()
        holidays["locale_name"] = locale_name_values.fillna("").astype(str).str.strip().str.lower()
        merged["_city_key"] = merged["city"].astype(str).str.strip().str.lower()
        merged["_state_key"] = merged["state"].astype(str).str.strip().str.lower()
        for level, location_col, feature in (
            ("national", None, "is_national_holiday"),
            ("regional", "_state_key", "is_regional_holiday"),
            ("local", "_city_key", "is_local_holiday"),
        ):
            events = holidays[holidays["locale"] == level]
            if events.empty:
                merged[feature] = 0
                continue
            if location_col is None:
                dates = events[["date"]].drop_duplicates()
                dates[feature] = 1
                merged = merged.merge(dates, on="date", how="left")
            else:
                events = events[["date", "locale_name"]].drop_duplicates()
                events[feature] = 1
                merged = merged.merge(events, left_on=["date", location_col], right_on=["date", "locale_name"], how="left")
                merged = merged.drop(columns=["locale_name"])
            merged[feature] = merged[feature].fillna(0).astype(int)
        merged["is_holiday"] = merged[["is_national_holiday", "is_regional_holiday", "is_local_holiday"]].max(axis=1).astype(int)
        merged = merged.drop(columns=["_city_key", "_state_key"])
    else:
        for feature in ("is_holiday", "is_national_holiday", "is_regional_holiday", "is_local_holiday"):
            merged[feature] = 0

    # Historical transaction baseline per store (or global median)
    store_tx_med = silver_df.groupby("store_nbr")["transactions"].median().to_dict() if not silver_df.empty else {}
    global_tx_med = float(silver_df["transactions"].median()) if not silver_df.empty else 1500.0
    merged["transactions"] = merged["store_nbr"].map(store_tx_med).fillna(global_tx_med)

    # Calendar & deterministic category encodings
    dt = pd.to_datetime(merged["date"])
    merged["day_of_week"] = dt.dt.dayofweek.astype(int)
    merged["day_of_month"] = dt.dt.day.astype(int)
    merged["month"] = dt.dt.month.astype(int)
    merged["quarter"] = dt.dt.quarter.astype(int)
    merged["year"] = dt.dt.year.astype(int)
    merged["is_weekend"] = (merged["day_of_week"] >= 5).astype(int)
    merged["is_payday"] = ((merged["day_of_month"] == 15) | dt.dt.is_month_end).astype(int)

    fam_map = cat_maps.get("family_enc", {})
    stype_map = cat_maps.get("store_type_enc", {})
    city_map = cat_maps.get("city_enc", {})
    state_map = cat_maps.get("state_enc", {})
    merged["family_enc"] = merged["family"].map(fam_map).fillna(0).astype(int)
    merged["store_type_enc"] = merged["type"].map(stype_map).fillna(0).astype(int)
    merged["city_enc"] = merged["city"].map(city_map).fillna(0).astype(int)
    merged["state_enc"] = merged["state"].map(state_map).fillna(0).astype(int)

    # Build historical lag/rolling state per (store_nbr, family), with (type, family) & family fallback for unseen stores
    history: dict[tuple[int, str], list[float]] = {}
    promo_history: dict[tuple[int, str], list[float]] = {}
    exp_mean_map: dict[tuple[int, str], float] = {}

    recent_silver = silver_df.sort_values(["store_nbr", "family", "date"]).groupby(["store_nbr", "family"]).tail(28)
    for (s, fam), grp in recent_silver.groupby(["store_nbr", "family"]):
        history[(int(s), str(fam))] = grp["sales"].astype(float).tolist()
        promo_history[(int(s), str(fam))] = grp["onpromotion"].astype(float).tolist()
        exp_mean_map[(int(s), str(fam))] = float(grp["sales"].mean())

    type_fam_history: dict[tuple[str, str], list[float]] = {}
    for (st, fam), grp in silver_df.groupby(["type", "family"]):
        daily_mean = grp.groupby("date")["sales"].mean().tail(28).tolist()
        type_fam_history[(str(st), str(fam))] = [float(x) for x in daily_mean]

    fam_history: dict[str, list[float]] = {}
    for fam, grp in silver_df.groupby("family"):
        daily_mean = grp.groupby("date")["sales"].mean().tail(28).tolist()
        fam_history[str(fam)] = [float(x) for x in daily_mean]

    # Store-type multiplier for unseen stores based on store type average vs overall average
    type_mult = {"A": 1.35, "B": 1.05, "C": 0.75, "D": 1.10, "E": 0.70}

    # Roll forward chronologically across test dates
    merged = merged.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)
    pred_col = np.zeros(len(merged), dtype=float)
    trained_store_set = set(silver_df["store_nbr"].unique())
    merged["in_trained_store_scope"] = merged["store_nbr"].isin(trained_store_set)

    for _, day_idx in merged.groupby("date", sort=True).groups.items():
        day_slice = merged.loc[day_idx].copy()
        lag1, lag7, lag14, lag28, rm7, rm14, rs7, pr7, expm = [], [], [], [], [], [], [], [], []

        for _, row in day_slice.iterrows():
            key = (int(row["store_nbr"]), str(row["family"]))
            hist = history.get(key)
            if hist is None:
                # Initialize unseen (store, family) cleanly from (type, family) or family baseline
                base_hist = type_fam_history.get((str(row["type"]), str(row["family"]))) or fam_history.get(str(row["family"]), [0.0])
                mult = type_mult.get(str(row["type"]), 1.0) if (str(row["type"]), str(row["family"])) not in type_fam_history else 1.0
                hist = [round(v * mult, 2) for v in base_hist]
                history[key] = list(hist)
                promo_history[key] = [float(row["onpromotion"])]
                exp_mean_map[key] = float(np.mean(hist)) if hist else 0.0

            lag1.append(hist[-1] if len(hist) >= 1 else 0.0)
            lag7.append(hist[-7] if len(hist) >= 7 else float(np.mean(hist)))
            lag14.append(hist[-14] if len(hist) >= 14 else float(np.mean(hist)))
            lag28.append(hist[-28] if len(hist) >= 28 else float(np.mean(hist)))
            w7 = hist[-7:]
            w14 = hist[-14:]
            rm7.append(float(np.mean(w7)))
            rm14.append(float(np.mean(w14)))
            rs7.append(float(np.std(w7, ddof=1)) if len(w7) > 1 else 0.0)
            ph = promo_history[key] + [float(row["onpromotion"])]
            promo_history[key] = ph[-14:]
            pr7.append(float(np.mean(ph[-7:])))
            expm.append(exp_mean_map[key])

        day_slice["sales_lag_1"] = lag1
        day_slice["sales_lag_7"] = lag7
        day_slice["sales_lag_14"] = lag14
        day_slice["sales_lag_28"] = lag28
        day_slice["rolling_mean_7"] = rm7
        day_slice["rolling_mean_14"] = rm14
        day_slice["rolling_std_7"] = rs7
        day_slice["promo_rolling_7"] = pr7
        day_slice["series_expanding_mean"] = expm

        X_day = day_slice[feature_names].astype(float)
        day_preds = np.clip(np.expm1(model.predict(X_day)), 0.0, None)
        day_preds = np.round(day_preds, 2)
        pred_col[day_idx] = day_preds

        for i, (_, row) in enumerate(day_slice.iterrows()):
            key = (int(row["store_nbr"]), str(row["family"]))
            history[key].append(float(day_preds[i]))

    merged["predicted_sales"] = pred_col

    # Write predicted_submission.csv (exact Kaggle id,sales format sorted by id)
    submission_out = merged[["id", "predicted_sales"]].rename(columns={"predicted_sales": "sales"}).sort_values("id")
    pred_csv_path = ARTIFACTS_DIR / "predicted_submission.csv"
    submission_out.to_csv(pred_csv_path, index=False)

    # Also save full enriched scored dataframe for interactive filtering
    scored_detail_path = ARTIFACTS_DIR / "scored_submission_detail.csv"
    merged[
        [
            "id",
            "date",
            "store_nbr",
            "family",
            "city",
            "type",
            "cluster",
            "onpromotion",
            "dcoilwtico",
            "is_holiday",
            "is_weekend",
            "is_payday",
            "in_trained_store_scope",
            "predicted_sales",
        ]
    ].to_csv(scored_detail_path, index=False)

    # Compute Testing Accuracy
    holdout_test = holdout_metrics.get("test", {})
    # Recompute accuracy_pct if older model artifact didn't have it
    if "accuracy_pct" not in holdout_test and "mape_pct" in holdout_test:
        holdout_test["accuracy_pct"] = round(max(0.0, 100.0 - float(holdout_test.get("mape_pct", 0.0))), 2)

    live_submission_metrics: dict[str, Any] | None = None
    if sub_meta["labels_available"] and actual_sales is not None:
        live_submission_metrics = _compute_regression_metrics(
            actual_sales.values, merged["predicted_sales"].values
        )

    accuracy_summary = {
        "evaluation_mode": "ground_truth_labels" if sub_meta["labels_available"] else "unlabeled_submission_template",
        "labels_available": sub_meta["labels_available"],
        "is_zero_placeholder_template": sub_meta["is_zero_placeholder_template"],
        "submission_rows": sub_meta["submission_rows"],
        "matched_test_rows": sub_meta["matched_test_rows"],
        "date_min": merged["date"].min().strftime("%Y-%m-%d"),
        "date_max": merged["date"].max().strftime("%Y-%m-%d"),
        "in_trained_store_scope_rows": int(merged["in_trained_store_scope"].sum()),
        "unseen_store_rows_via_cluster_baseline": int((~merged["in_trained_store_scope"]).sum()),
        "holdout_test_metrics": holdout_test,
        "holdout_test_split": splits_meta.get("test", {}),
        "live_submission_metrics": live_submission_metrics,
        "note": (
            "Ground-truth sales labels detected in uploaded CSV — live submission testing accuracy computed directly."
            if sub_meta["labels_available"]
            else "sample_submission.csv contains 0.0 placeholder values (no ground-truth labels for 2017-08-16..2017-08-31). "
            "Testing accuracy reflects the 10% chronological Holdout Test Split, while all 28,512 submission rows are scored."
        ),
    }

    insights = _generate_business_insights(merged, silver_df, accuracy_summary)

    run_ts = datetime.now(timezone.utc).strftime("sub_%Y%m%d_%H%M%S")
    result = {
        "evaluation_id": run_ts,
        "model_run_id": bundle.get("run_id"),
        "accuracy_summary": accuracy_summary,
        "business_insights": insights,
        "sample_predictions": submission_out.head(25).merge(
            merged[["id", "date", "store_nbr", "family", "onpromotion"]].assign(
                date=merged["date"].dt.strftime("%Y-%m-%d")
            ),
            on="id",
        )[["id", "date", "store_nbr", "family", "onpromotion", "sales"]].to_dict(orient="records"),
        "predicted_csv_path": str(pred_csv_path),
    }

    with open(ARTIFACTS_DIR / "latest_submission_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)

    # Persist to Azurite Blob Storage and Cosmos DB gold_layer when available
    try:
        blob = BlobStorageManager(cfg)
        blob.upload_bytes(
            cfg.models_blob_container,
            f"{run_ts}/predicted_submission.csv",
            pred_csv_path.read_bytes(),
        )
        blob.upload_json(cfg.reports_blob_container, f"{run_ts}/business_insights.json", result)
    except Exception:
        pass

    try:
        cosmos = CosmosMedallionClient(cfg)
        gold_docs = [
            _sanitize_value(
                {
                    "id": f"gold_submission_eval_{bundle.get('run_id', 'latest')}",
                    "docType": "submission_evaluation",
                    "layer": "gold",
                    "evaluation_id": run_ts,
                    "model_run_id": bundle.get("run_id"),
                    "accuracy_summary": accuracy_summary,
                    "sample_predictions": result["sample_predictions"][:15],
                }
            ),
            _sanitize_value(
                {
                    "id": f"gold_business_insights_{bundle.get('run_id', 'latest')}",
                    "docType": "business_insights",
                    "layer": "gold",
                    "evaluation_id": run_ts,
                    "model_run_id": bundle.get("run_id"),
                    "executive_kpis": insights["executive_kpis"],
                    "recommendations": insights["recommendations"],
                    "top_families": insights["top_families"][:10],
                    "top_stores": insights["top_stores"][:10],
                }
            ),
        ]
        cosmos.upsert_documents(cfg.gold_container, gold_docs)
    except Exception:
        pass

    return result
