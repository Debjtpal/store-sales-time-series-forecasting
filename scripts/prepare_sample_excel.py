"""Build raw Excel (.xlsx) workbooks from store-sales-time-series-forecasting CSVs."""

from __future__ import annotations

import pandas as pd

from src.config import RAW_CSV_DIR, SAMPLE_EXCEL_DIR


def build_sample_workbooks(
    start_date: str = "2016-08-15",
    store_limit: int = 10,
) -> tuple[str, str]:
    """
    Create two Excel workbooks in data/sample_excel/:
      1. store_sales_raw.xlsx: faithful raw subset from store-sales-time-series-forecasting CSVs
      2. store_sales_dirty_demo.xlsx: raw subset + realistic duplicate/invalid/incomplete rows to demo cleaning report
    """
    train_df = pd.read_csv(RAW_CSV_DIR / "train.csv")
    stores_df = pd.read_csv(RAW_CSV_DIR / "stores.csv")
    oil_df = pd.read_csv(RAW_CSV_DIR / "oil.csv")
    holidays_df = pd.read_csv(RAW_CSV_DIR / "holidays_events.csv")
    tx_df = pd.read_csv(RAW_CSV_DIR / "transactions.csv")

    selected_stores = sorted(stores_df["store_nbr"].unique())[:store_limit]
    sales_sub = train_df[
        (train_df["date"] >= start_date) & (train_df["store_nbr"].isin(selected_stores))
    ].copy()
    tx_sub = tx_df[
        (tx_df["date"] >= start_date) & (tx_df["store_nbr"].isin(selected_stores))
    ].copy()

    clean_raw_xlsx = SAMPLE_EXCEL_DIR / "store_sales_raw.xlsx"
    with pd.ExcelWriter(clean_raw_xlsx, engine="openpyxl") as writer:
        sales_sub.to_excel(writer, sheet_name="sales", index=False)
        stores_df.to_excel(writer, sheet_name="stores", index=False)
        oil_df.to_excel(writer, sheet_name="oil", index=False)
        holidays_df.to_excel(writer, sheet_name="holidays_events", index=False)
        tx_sub.to_excel(writer, sheet_name="transactions", index=False)

    # Create a smaller demo Excel file containing realistic duplicates, nulls, negatives, and bad dates
    demo_base = sales_sub.tail(5000).copy()
    exact_dups = demo_base.iloc[:35].copy()
    key_dups = demo_base.iloc[35:60].copy()
    key_dups["sales"] = key_dups["sales"] + 1.0
    missing_rows = demo_base.iloc[60:85].copy()
    missing_rows.loc[missing_rows.index[:10], "sales"] = None
    missing_rows.loc[missing_rows.index[10:20], "family"] = None
    missing_rows.loc[missing_rows.index[20:], "date"] = None
    invalid_rows = demo_base.iloc[85:115].copy()
    invalid_rows.loc[invalid_rows.index[:15], "sales"] = -42.5
    invalid_rows.loc[invalid_rows.index[15:25], "date"] = "not-a-date"
    invalid_rows.loc[invalid_rows.index[25:], "store_nbr"] = 9999

    dirty_sales = pd.concat(
        [demo_base, exact_dups, key_dups, missing_rows, invalid_rows],
        ignore_index=True,
    )

    dirty_xlsx = SAMPLE_EXCEL_DIR / "store_sales_dirty_demo.xlsx"
    with pd.ExcelWriter(dirty_xlsx, engine="openpyxl") as writer:
        dirty_sales.to_excel(writer, sheet_name="sales", index=False)
        stores_df.to_excel(writer, sheet_name="stores", index=False)
        oil_df.to_excel(writer, sheet_name="oil", index=False)
        holidays_df.to_excel(writer, sheet_name="holidays_events", index=False)
        tx_sub.to_excel(writer, sheet_name="transactions", index=False)

    return str(clean_raw_xlsx), str(dirty_xlsx)


if __name__ == "__main__":
    raw_path, dirty_path = build_sample_workbooks()
    print(f"Generated:\n  - {raw_path}\n  - {dirty_path}")
