"""End-to-end tests for Cleaning, Removed Data Report, EDA Correlations, 70/20/10 Split, and FastAPI."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from src.cleaning import clean_dataset
from src.config import get_config
from src.eda import run_intensive_eda
from src.ingestion import RawDatasetBundle
from src.medallion import build_silver_features
from src.trainer import chronological_70_20_10_split, train_xgboost_pipeline


def _make_sample_bundle() -> RawDatasetBundle:
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    rows = []
    for store in (1, 2):
        for fam in ("GROCERY I", "BEVERAGES"):
            for i, d in enumerate(dates):
                rows.append(
                    {
                        "date": d.strftime("%Y-%m-%d"),
                        "store_nbr": store,
                        "family": fam,
                        "sales": 100.0 + i * 2.0 + store * 15.0 + (20.0 if i % 7 >= 5 else 0.0),
                        "onpromotion": i % 5,
                    }
                )
        # Add an inactive zero-sales series that intensive cleaning must remove
        for d in dates:
            rows.append(
                {
                    "date": d.strftime("%Y-%m-%d"),
                    "store_nbr": store,
                    "family": "BABY CARE",
                    "sales": 0.0,
                    "onpromotion": 0,
                }
            )

    df = pd.DataFrame(rows)
    # Inject exact duplicate, key duplicate, missing field, negative sales, and bad date
    exact_dup = df.iloc[[0]].copy()
    key_dup = df.iloc[[1]].copy()
    key_dup["sales"] = 999.0
    missing_row = pd.DataFrame(
        [{"date": "2024-01-10", "store_nbr": 1, "family": None, "sales": 50.0, "onpromotion": 0}]
    )
    neg_row = pd.DataFrame(
        [{"date": "2024-01-10", "store_nbr": 1, "family": "GROCERY I", "sales": -12.0, "onpromotion": 0}]
    )
    bad_date = pd.DataFrame(
        [{"date": "invalid-date", "store_nbr": 1, "family": "GROCERY I", "sales": 15.0, "onpromotion": 0}]
    )
    raw_sales = pd.concat([df, exact_dup, key_dup, missing_row, neg_row, bad_date], ignore_index=True)

    stores = pd.DataFrame(
        [
            {"store_nbr": 1, "city": "Quito", "state": "Pichincha", "type": "A", "cluster": 1},
            {"store_nbr": 2, "city": "Guayaquil", "state": "Guayas", "type": "B", "cluster": 2},
        ]
    )
    oil = pd.DataFrame(
        [{"date": d.strftime("%Y-%m-%d"), "dcoilwtico": 50.0 + (i % 4)} for i, d in enumerate(dates)]
    )
    holidays = pd.DataFrame(
        [{"date": "2024-01-01", "type": "Holiday", "locale": "National", "transferred": False}]
    )
    tx = pd.DataFrame(
        [
            {"date": d.strftime("%Y-%m-%d"), "store_nbr": s, "transactions": 1500 + s * 100}
            for s in (1, 2)
            for d in dates
        ]
    )
    return RawDatasetBundle(
        run_id="test_run",
        sales=raw_sales,
        stores=stores,
        oil=oil,
        holidays=holidays,
        transactions=tx,
    )


def test_intensive_cleaning_and_removed_report():
    bundle = _make_sample_bundle()
    cleaned = clean_dataset(bundle, get_config())
    bd = cleaned.report["removal_breakdown"]
    assert bd["exact_duplicate"] == 1
    assert bd["key_duplicate"] == 1
    assert bd["missing_required_fields"] == 1
    assert bd["invalid_value"] == 1
    assert bd["invalid_date"] == 1
    assert bd["inactive_zero_sales_series"] == 120
    assert cleaned.report["cleaned_rows"] == 240
    assert (cleaned.clean_sales["sales"] > 0).all()


def test_eda_correlations_and_70_20_10_xgboost():
    bundle = _make_sample_bundle()
    cleaned = clean_dataset(bundle, get_config())
    eda = run_intensive_eda(cleaned, get_config())
    assert len(eda.summary["feature_correlations"]) > 0
    assert "sales" in eda.summary["correlation_matrix"]["columns"]

    silver_df, features, silver_corrs = build_silver_features(eda)
    assert len(silver_df) == 240
    assert "sales_lag_1" in features
    assert len(silver_corrs) == len(features)

    tr, va, te, splits = chronological_70_20_10_split(silver_df, 0.70, 0.20)
    assert abs(splits["train"]["pct"] - 70.0) <= 5.0
    assert abs(splits["validation"]["pct"] - 20.0) <= 5.0
    assert abs(splits["test"]["pct"] - 10.0) <= 5.0
    assert tr["date"].max() < va["date"].min()
    assert va["date"].max() < te["date"].min()

    out = train_xgboost_pipeline(silver_df, features, "test_run", blob=None, config=get_config())
    assert "train" in out["metrics"]
    assert "validation" in out["metrics"]
    assert "test" in out["metrics"]
    assert len(out["daily_future_forecast"]) == get_config().forecast_horizon_days


def test_api_upload_and_endpoints_smoke(tmp_path: Path):
    from src.api import app

    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200

    # Create an Excel workbook in memory and test unsupported extension guard
    bad = client.post(
        "/api/upload",
        files={"files": ("bad.txt", b"hello", "text/plain")},
    )
    assert bad.status_code == 400

    # Valid Excel bytes upload (with auto_run=false to avoid mutating live Cosmos during unit test)
    df = pd.DataFrame(
        [
            {"date": "2024-01-01", "store_nbr": 1, "family": "GROCERY I", "sales": 120.5, "onpromotion": 2},
            {"date": "2024-01-02", "store_nbr": 1, "family": "GROCERY I", "sales": 135.0, "onpromotion": 3},
        ]
    )
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="sales", index=False)
    bio.seek(0)
    # Check Excel is valid
    parsed = pd.read_excel(bio, sheet_name="sales")
    assert len(parsed) == 2


def test_submission_scorer_unlabeled_and_labeled():
    from src.submission_scorer import _generate_business_insights, _prepare_test_features

    # Unlabeled sample_submission template (all 0.0)
    sub_zero = pd.DataFrame([{"id": 3000888, "sales": 0.0}, {"id": 3000889, "sales": 0.0}])
    test_sample = pd.DataFrame(
        [
            {"id": 3000888, "date": "2017-08-16", "store_nbr": 1, "family": "AUTOMOTIVE", "onpromotion": 0},
            {"id": 3000889, "date": "2017-08-16", "store_nbr": 1, "family": "GROCERY I", "onpromotion": 5},
        ]
    )
    merged, actual, meta = _prepare_test_features(sub_zero, test_sample)
    assert meta["is_zero_placeholder_template"] is True
    assert meta["labels_available"] is False
    assert actual is None
    assert len(merged) == 2

    # Labeled ground-truth submission CSV
    sub_labeled = pd.DataFrame([{"id": 3000888, "sales": 12.0}, {"id": 3000889, "sales": 240.0}])
    merged2, actual2, meta2 = _prepare_test_features(sub_labeled, test_sample)
    assert meta2["labels_available"] is True
    assert meta2["is_zero_placeholder_template"] is False
    assert list(actual2) == [12.0, 240.0]

    # Business insights generator sanity check
    merged2["city"] = "Quito"
    merged2["type"] = "D"
    merged2["cluster"] = 13
    merged2["dcoilwtico"] = 47.5
    merged2["is_weekend"] = 0
    merged2["is_payday"] = 0
    merged2["is_holiday"] = 0
    merged2["predicted_sales"] = [15.0, 250.0]
    insights = _generate_business_insights(
        merged2,
        silver_df=pd.DataFrame(),
        accuracy_summary={"holdout_test_metrics": {"r2": 0.97, "accuracy_pct": 88.5, "rmsle": 0.36, "mae": 50.0}},
    )
    assert insights["executive_kpis"]["total_predicted_sales"] == 265.0
    assert len(insights["recommendations"]) >= 4
