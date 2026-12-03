"""XGBoost training on Silver layer data with strict chronological 70/20/10 split and forecasting."""

from __future__ import annotations

import json
import os
import pickle
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.azure_clients import BlobStorageManager
from src.config import ARTIFACTS_DIR, PipelineConfig, get_config


class XGBFeaturePipeline:
    """Pickleable XGBoost predictor with an optional fitted PCA transform."""

    def __init__(
        self,
        model: XGBRegressor,
        scaler: StandardScaler | None = None,
        pca: PCA | None = None,
        feature_names: list[str] | None = None,
    ):
        self.model = model
        self.scaler = scaler
        self.pca = pca
        self.feature_names = feature_names

    def _transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        values: pd.DataFrame | np.ndarray = X.astype(float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
        if self.scaler is not None:
            values = self.scaler.transform(values)
        if self.pca is not None:
            values = self.pca.transform(values)
        return values

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.model.predict(self._transform(X))

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.model.feature_importances_

    @property
    def best_iteration(self) -> int:
        return int(getattr(self.model, "best_iteration", self.model.n_estimators - 1))


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    if len(y_true) == 0:
        return {"rmse": 0.0, "mae": 0.0, "r2": 0.0, "rmsle": 0.0, "mape_pct": 0.0}

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 and np.var(y_true) > 0 else 0.0
    rmsle = float(np.sqrt(mean_squared_error(np.log1p(np.clip(y_true, 0, None)), np.log1p(y_pred))))

    non_zero = y_true > 1.0
    if np.any(non_zero):
        mape = float(np.mean(np.abs((y_true[non_zero] - y_pred[non_zero]) / y_true[non_zero])) * 100.0)
    else:
        mape = 0.0

    total_actual = float(np.sum(np.abs(y_true)))
    wape = float(np.sum(np.abs(y_true - y_pred)) / total_actual * 100.0) if total_actual > 0 else 0.0
    accuracy_pct = max(0.0, 100.0 - wape)

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "rmsle": round(rmsle, 4),
        "mape_pct": round(mape, 2),
        "wape_pct": round(wape, 2),
        "accuracy_pct": round(accuracy_pct, 2),
    }


def _make_xgb(params: dict[str, Any], early_stopping: bool = True) -> XGBRegressor:
    return XGBRegressor(
        **params,
        n_estimators=500,
        random_state=42,
        n_jobs=-1,
        eval_metric="rmse",
        early_stopping_rounds=35 if early_stopping else None,
    )


def _fit_candidate(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    params: dict[str, Any],
    use_pca: bool,
) -> tuple[XGBFeaturePipeline, float, int, float | None]:
    scaler = StandardScaler() if use_pca else None
    pca = PCA(n_components=0.95, svd_solver="full") if use_pca else None
    train_values = scaler.fit_transform(X_train) if scaler is not None else X_train.to_numpy()
    val_values = scaler.transform(X_val) if scaler is not None else X_val.to_numpy()
    if pca is not None:
        train_values = pca.fit_transform(train_values)
        val_values = pca.transform(val_values)
    model = _make_xgb(params, early_stopping=bool(len(val_values)))
    if len(val_values):
        model.fit(train_values, y_train, eval_set=[(val_values, y_val)], verbose=False)
        score = float(model.best_score)
    else:
        model.fit(train_values, y_train, verbose=False)
        score = float("inf")
    predictor = XGBFeaturePipeline(model, scaler, pca, list(X_train.columns))
    if len(val_values):
        val_pred = np.clip(np.expm1(predictor.predict(X_val)), 0.0, None)
        score = float(np.sqrt(mean_squared_error(np.log1p(np.clip(np.expm1(y_val), 0, None)), np.log1p(val_pred))))
    variance = float(pca.explained_variance_ratio_.sum()) if pca is not None else None
    return predictor, score, int(getattr(model, "best_iteration", model.n_estimators - 1)), variance


def chronological_70_20_10_split(
    silver_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Split Silver layer strictly chronologically into 70% Train, 20% Validation, 10% Test
    along unique sorted date boundaries (preventing temporal leakage).
    """
    df = silver_df.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)
    unique_dates = np.sort(df["date"].unique())
    n_dates = len(unique_dates)

    if n_dates < 5:
        n = len(df)
        i1 = max(1, int(round(n * train_ratio)))
        i2 = max(i1 + 1, int(round(n * (train_ratio + val_ratio))))
        train_df = df.iloc[:i1].copy()
        val_df = df.iloc[i1:i2].copy()
        test_df = df.iloc[i2:].copy()
    else:
        d_train_end = max(1, int(round(n_dates * train_ratio)))
        d_val_end = max(d_train_end + 1, int(round(n_dates * (train_ratio + val_ratio))))
        d_val_end = min(d_val_end, n_dates - 1)

        train_dates = set(unique_dates[:d_train_end])
        val_dates = set(unique_dates[d_train_end:d_val_end])
        test_dates = set(unique_dates[d_val_end:])

        train_df = df[df["date"].isin(train_dates)].copy()
        val_df = df[df["date"].isin(val_dates)].copy()
        test_df = df[df["date"].isin(test_dates)].copy()

    total = max(1, len(df))
    splits_meta = {
        "train": {
            "rows": int(len(train_df)),
            "pct": round(len(train_df) / total * 100.0, 2),
            "date_min": pd.to_datetime(train_df["date"]).min().strftime("%Y-%m-%d") if not train_df.empty else None,
            "date_max": pd.to_datetime(train_df["date"]).max().strftime("%Y-%m-%d") if not train_df.empty else None,
        },
        "validation": {
            "rows": int(len(val_df)),
            "pct": round(len(val_df) / total * 100.0, 2),
            "date_min": pd.to_datetime(val_df["date"]).min().strftime("%Y-%m-%d") if not val_df.empty else None,
            "date_max": pd.to_datetime(val_df["date"]).max().strftime("%Y-%m-%d") if not val_df.empty else None,
        },
        "test": {
            "rows": int(len(test_df)),
            "pct": round(len(test_df) / total * 100.0, 2),
            "date_min": pd.to_datetime(test_df["date"]).min().strftime("%Y-%m-%d") if not test_df.empty else None,
            "date_max": pd.to_datetime(test_df["date"]).max().strftime("%Y-%m-%d") if not test_df.empty else None,
        },
    }
    return train_df, val_df, test_df, splits_meta


def _generate_future_forecast(
    model: XGBRegressor,
    silver_df: pd.DataFrame,
    feature_names: list[str],
    horizon_days: int,
) -> pd.DataFrame:
    """Recursively roll forward predictions day-by-day for the forecast horizon."""
    last_date = pd.to_datetime(silver_df["date"]).max()
    # Build latest state per (store_nbr, family)
    recent_tail = (
        silver_df.sort_values(["store_nbr", "family", "date"])
        .groupby(["store_nbr", "family"], as_index=False)
        .tail(28)
    )
    latest_meta = (
        recent_tail.groupby(["store_nbr", "family"], as_index=False)
        .last()
    )

    # Maintain rolling sales history dict per (store_nbr, family)
    history: dict[tuple[int, str], list[float]] = {}
    for (s, f), grp in recent_tail.groupby(["store_nbr", "family"]):
        history[(int(s), str(f))] = grp["sales"].astype(float).tolist()

    future_rows: list[dict[str, Any]] = []
    for step in range(1, horizon_days + 1):
        f_date = last_date + pd.Timedelta(days=step)
        dow = int(f_date.dayofweek)
        dom = int(f_date.day)
        month = int(f_date.month)
        quarter = int(f_date.quarter)
        year = int(f_date.year)
        is_weekend = 1 if dow >= 5 else 0
        is_payday = 1 if (dom == 15 or f_date.is_month_end) else 0

        step_frame = latest_meta.copy()
        step_frame["date"] = f_date
        step_frame["day_of_week"] = dow
        step_frame["day_of_month"] = dom
        step_frame["month"] = month
        step_frame["quarter"] = quarter
        step_frame["year"] = year
        step_frame["is_weekend"] = is_weekend
        step_frame["is_payday"] = is_payday
        step_frame["is_holiday"] = 0
        for holiday_feature in ("is_national_holiday", "is_regional_holiday", "is_local_holiday"):
            if holiday_feature in step_frame.columns:
                step_frame[holiday_feature] = 0

        lag1, lag7, lag14, lag28, rmean7, rmean14, rstd7 = [], [], [], [], [], [], []
        for _, row in step_frame.iterrows():
            hist = history[(int(row["store_nbr"]), str(row["family"]))]
            lag1.append(hist[-1] if len(hist) >= 1 else 0.0)
            lag7.append(hist[-7] if len(hist) >= 7 else float(np.mean(hist)))
            lag14.append(hist[-14] if len(hist) >= 14 else float(np.mean(hist)))
            lag28.append(hist[-28] if len(hist) >= 28 else float(np.mean(hist)))
            w7 = hist[-7:]
            w14 = hist[-14:]
            rmean7.append(float(np.mean(w7)))
            rmean14.append(float(np.mean(w14)))
            rstd7.append(float(np.std(w7, ddof=1)) if len(w7) > 1 else 0.0)

        step_frame["sales_lag_1"] = lag1
        step_frame["sales_lag_7"] = lag7
        step_frame["sales_lag_14"] = lag14
        step_frame["sales_lag_28"] = lag28
        step_frame["rolling_mean_7"] = rmean7
        step_frame["rolling_mean_14"] = rmean14
        step_frame["rolling_std_7"] = rstd7

        X_step = step_frame[feature_names].astype(float)
        preds = np.clip(np.expm1(model.predict(X_step)), 0.0, None)
        step_frame["predicted_sales"] = np.round(preds, 2)

        for idx, row in step_frame.iterrows():
            key = (int(row["store_nbr"]), str(row["family"]))
            history[key].append(float(row["predicted_sales"]))

        future_rows.append(
            step_frame[
                ["date", "store_nbr", "family", "city", "type", "onpromotion", "predicted_sales"]
            ]
        )

    return pd.concat(future_rows, ignore_index=True)


def train_xgboost_pipeline(
    silver_df: pd.DataFrame,
    feature_names: list[str],
    run_id: str,
    blob: BlobStorageManager | None = None,
    config: PipelineConfig | None = None,
) -> dict[str, Any]:
    """
    Train XGBoost Regressor on Silver layer with 70/20/10 chronological split,
    evaluate metrics on all 3 splits, generate future forecasts, and persist model artifacts.
    """
    cfg = config or get_config()
    train_df, val_df, test_df, splits_meta = chronological_70_20_10_split(
        silver_df, cfg.train_ratio, cfg.val_ratio
    )

    X_train_full = train_df[feature_names].astype(float)
    y_train_full = np.log1p(np.clip(train_df["sales"].astype(float).values, 0.0, None))
    X_val_full = val_df[feature_names].astype(float)
    y_val_full = np.log1p(np.clip(val_df["sales"].astype(float).values, 0.0, None))
    X_test = test_df[feature_names].astype(float)

    # Tune only on the chronological training/validation windows; the final 10% is untouched.
    tune_train = train_df.sample(n=min(250_000, len(train_df)), random_state=42).sort_index()
    tune_val = val_df.sample(n=min(100_000, len(val_df)), random_state=42).sort_index()
    X_tune_train = tune_train[feature_names].astype(float)
    y_tune_train = np.log1p(np.clip(tune_train["sales"].astype(float).values, 0.0, None))
    X_tune_val = tune_val[feature_names].astype(float)
    y_tune_val = np.log1p(np.clip(tune_val["sales"].astype(float).values, 0.0, None))
    param_grid = [
        {"max_depth": 6, "learning_rate": 0.06, "min_child_weight": 3, "subsample": 0.85, "colsample_bytree": 0.85, "reg_alpha": 0.1, "reg_lambda": 1.0},
        {"max_depth": 4, "learning_rate": 0.05, "min_child_weight": 5, "subsample": 0.85, "colsample_bytree": 0.85, "reg_alpha": 0.1, "reg_lambda": 2.0},
        {"max_depth": 6, "learning_rate": 0.04, "min_child_weight": 5, "subsample": 0.85, "colsample_bytree": 0.85, "reg_alpha": 0.2, "reg_lambda": 2.0},
        {"max_depth": 8, "learning_rate": 0.03, "min_child_weight": 8, "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.5, "reg_lambda": 3.0},
    ]
    tuning_trials: list[dict[str, Any]] = []
    best_choice: tuple[float, dict[str, Any], bool, int, float | None] | None = None
    for params in param_grid:
        for use_pca in (False, True):
            candidate, score, best_round, variance = _fit_candidate(
                X_tune_train, y_tune_train, X_tune_val, y_tune_val, params, use_pca
            )
            tuning_trials.append({
                "params": params,
                "pca": use_pca,
                "validation_rmsle": round(score, 6),
                "best_iteration": best_round,
                "pca_explained_variance": round(variance, 6) if variance is not None else None,
            })
            if best_choice is None or score < best_choice[0]:
                best_choice = (score, params, use_pca, best_round, variance)

    assert best_choice is not None
    _, best_params, use_pca, tuned_round, pca_variance = best_choice
    # Refit the selected preprocessing/model using all 70% training rows, with validation early stopping.
    scaler = StandardScaler() if use_pca else None
    pca = PCA(n_components=0.95, svd_solver="full") if use_pca else None
    train_values = scaler.fit_transform(X_train_full) if scaler is not None else X_train_full.to_numpy()
    val_values = scaler.transform(X_val_full) if scaler is not None else X_val_full.to_numpy()
    if pca is not None:
        train_values = pca.fit_transform(train_values)
        val_values = pca.transform(val_values)
    final_xgb = _make_xgb(best_params, early_stopping=bool(len(X_val_full)))
    final_xgb.set_params(n_estimators=max(50, min(500, tuned_round + 1)))
    if len(X_val_full):
        final_xgb.fit(train_values, y_train_full, eval_set=[(val_values, y_val_full)], verbose=False)
    else:
        final_xgb.set_params(early_stopping_rounds=None)
        final_xgb.fit(train_values, y_train_full, verbose=False)
    model = XGBFeaturePipeline(final_xgb, scaler, pca, feature_names)
    hyperparams = {
        **best_params,
        "n_estimators": int(final_xgb.n_estimators),
        "random_state": 42,
        "n_jobs": -1,
        "early_stopping_rounds": 35,
        "target_transform": "log1p",
        "selection_metric": "validation_rmsle",
        "pca_enabled": use_pca,
        "pca_components": int(pca.n_components_) if pca is not None else None,
        "pca_explained_variance": round(float(pca.explained_variance_ratio_.sum()), 6) if pca is not None else None,
        "tuning_trials": tuning_trials,
    }

    train_pred = np.clip(np.expm1(model.predict(X_train_full)), 0.0, None)
    val_pred = np.clip(np.expm1(model.predict(X_val_full)), 0.0, None) if len(X_val_full) > 0 else np.array([])
    test_pred = np.clip(np.expm1(model.predict(X_test)), 0.0, None) if len(X_test) > 0 else np.array([])

    metrics = {
        "train": _compute_regression_metrics(train_df["sales"].values, train_pred),
        "validation": _compute_regression_metrics(val_df["sales"].values, val_pred),
        "test": _compute_regression_metrics(test_df["sales"].values, test_pred),
        "best_iteration": model.best_iteration,
    }

    # Feature importances
    importances = model.feature_importances_
    importance_names = (
        [f"principal_component_{i + 1}" for i in range(len(importances))] if use_pca else feature_names
    )
    feature_importance = [
        {"feature": fname, "importance": round(float(imp), 6)}
        for fname, imp in sorted(zip(importance_names, importances), key=lambda t: t[1], reverse=True)
    ]

    # Build Actual vs Predicted daily series across Train/Val/Test
    train_eval = train_df[["date", "store_nbr", "family", "sales"]].copy()
    train_eval["predicted_sales"] = np.round(train_pred, 2)
    train_eval["split"] = "train"

    val_eval = val_df[["date", "store_nbr", "family", "sales"]].copy()
    val_eval["predicted_sales"] = np.round(val_pred, 2)
    val_eval["split"] = "validation"

    test_eval = test_df[["date", "store_nbr", "family", "sales"]].copy()
    test_eval["predicted_sales"] = np.round(test_pred, 2)
    test_eval["split"] = "test"

    all_eval = pd.concat([train_eval, val_eval, test_eval], ignore_index=True)
    daily_eval = (
        all_eval.groupby(["date", "split"], as_index=False)
        .agg(actual_sales=("sales", "sum"), predicted_sales=("predicted_sales", "sum"))
        .sort_values("date")
    )
    daily_eval["date"] = pd.to_datetime(daily_eval["date"]).dt.strftime("%Y-%m-%d")

    # Future recursive forecast
    future_df = _generate_future_forecast(model, silver_df, feature_names, cfg.forecast_horizon_days)
    daily_future = (
        future_df.groupby("date", as_index=False)
        .agg(predicted_sales=("predicted_sales", "sum"))
        .sort_values("date")
    )
    daily_future["date"] = pd.to_datetime(daily_future["date"]).dt.strftime("%Y-%m-%d")

    # Per-family test + future forecast summary
    fam_test = (
        test_eval.groupby("family", as_index=False)
        .agg(
            test_actual_sales=("sales", "sum"),
            test_predicted_sales=("predicted_sales", "sum"),
        )
    )
    fam_future = (
        future_df.groupby("family", as_index=False)
        .agg(future_forecast_sales=("predicted_sales", "sum"))
    )
    fam_summary = fam_test.merge(fam_future, on="family", how="outer").fillna(0.0)
    fam_summary = fam_summary.sort_values("future_forecast_sales", ascending=False).round(2)

    # Deterministic category mappings for downstream test/submission inference
    family_map = {
        str(k): int(v)
        for k, v in zip(silver_df["family"], silver_df["family_enc"])
    }
    store_type_map = {
        str(k): int(v)
        for k, v in zip(silver_df["type"], silver_df["store_type_enc"])
    }
    city_map = {
        str(k): int(v)
        for k, v in zip(silver_df["city"], silver_df["city_enc"])
    }
    state_map = {
        str(k): int(v)
        for k, v in zip(silver_df["state"], silver_df["state_enc"])
    } if "state_enc" in silver_df.columns and "state" in silver_df.columns else {}

    # Save detailed predictions & model locally and to Blob Storage
    model_bundle = {
        "model": model,
        "feature_names": feature_names,
        "run_id": run_id,
        "metrics": metrics,
        "splits": splits_meta,
        "category_maps": {
            "family_enc": family_map,
            "store_type_enc": store_type_map,
            "city_enc": city_map,
            "state_enc": state_map,
        },
        "preprocessing": {"pca_enabled": use_pca, "pca_components": hyperparams["pca_components"]},
    }
    model_path = ARTIFACTS_DIR / "xgb_model.pkl"
    temporary_model_path = model_path.with_suffix(".pkl.tmp")
    with open(temporary_model_path, "wb") as f:
        pickle.dump(model_bundle, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary_model_path, model_path)

    eval_path = ARTIFACTS_DIR / "eval_predictions.csv"
    all_eval.to_csv(eval_path, index=False)

    future_path = ARTIFACTS_DIR / "future_forecast.csv"
    future_df.to_csv(future_path, index=False)

    if blob is not None:
        with open(model_path, "rb") as f:
            blob.upload_bytes(cfg.models_blob_container, f"{run_id}/xgb_model.pkl", f.read())
        blob.upload_bytes(
            cfg.models_blob_container,
            f"{run_id}/future_forecast.csv",
            future_df.to_csv(index=False).encode("utf-8"),
        )
        blob.upload_json(
            cfg.models_blob_container,
            f"{run_id}/feature_metadata.json",
            {"feature_names": feature_names, "hyperparams": hyperparams, "splits": splits_meta},
        )

    # Store compact state for fast dashboard filtering
    state_json = {
        "run_id": run_id,
        "splits": splits_meta,
        "metrics": metrics,
        "hyperparameters": hyperparams,
        "tuning_trials": tuning_trials,
        "selected_preprocessing": {"pca_enabled": use_pca, "pca_explained_variance": hyperparams["pca_explained_variance"]},
        "feature_names": feature_names,
        "feature_importance": feature_importance,
        "daily_actual_vs_predicted": daily_eval.tail(180).round(2).to_dict(orient="records"),
        "daily_future_forecast": daily_future.round(2).to_dict(orient="records"),
        "family_forecast_summary": fam_summary.to_dict(orient="records"),
    }
    with open(ARTIFACTS_DIR / "latest_training_summary.json", "w", encoding="utf-8") as f:
        json.dump(state_json, f, indent=2)

    return state_json
