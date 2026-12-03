"""Raw Excel / CSV ingestion to Azure Blob Storage and sheet parsing from Blob Storage."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import openpyxl
import pandas as pd

from src.azure_clients import BlobStorageManager
from src.config import RAW_CSV_DIR, PipelineConfig, get_config

logger = logging.getLogger(__name__)

COLUMN_ALIASES = {
    "store": "store_nbr",
    "store_id": "store_nbr",
    "storenumber": "store_nbr",
    "category": "family",
    "product_family": "family",
    "product": "family",
    "revenue": "sales",
    "amount": "sales",
    "total_sales": "sales",
    "promo": "onpromotion",
    "promotions": "onpromotion",
    "oil_price": "dcoilwtico",
}


@dataclass
class RawDatasetBundle:
    run_id: str
    blob_paths: list[str] = field(default_factory=list)
    source_files: list[str] = field(default_factory=list)
    sales: pd.DataFrame = field(default_factory=pd.DataFrame)
    stores: pd.DataFrame = field(default_factory=pd.DataFrame)
    oil: pd.DataFrame = field(default_factory=pd.DataFrame)
    holidays: pd.DataFrame = field(default_factory=pd.DataFrame)
    transactions: pd.DataFrame = field(default_factory=pd.DataFrame)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = []
    for c in df.columns:
        clean = str(c).strip().lower().replace(" ", "_")
        cols.append(COLUMN_ALIASES.get(clean, clean))
    out = df.copy()
    out.columns = cols
    return out


def _classify_sheet(sheet_name: str, df: pd.DataFrame) -> str:
    name = sheet_name.strip().lower()
    cols = set(df.columns)
    if "dcoilwtico" in cols or "oil" in name:
        return "oil"
    if "city" in cols and "cluster" in cols or "store" in name and "sales" not in cols:
        return "stores"
    if "transferred" in cols or "locale_name" in cols or "holiday" in name:
        return "holidays"
    if "transactions" in cols and "sales" not in cols or "transaction" in name:
        return "transactions"
    if "sales" in cols or "train" in name or "sales" in name or "family" in cols:
        return "sales"
    return "sales"


def upload_files_to_blob(
    file_items: Iterable[tuple[str, bytes]],
    blob_manager: BlobStorageManager,
    run_id: str,
    config: PipelineConfig | None = None,
) -> list[str]:
    cfg = config or get_config()
    uploaded: list[str] = []
    now_iso = datetime.now(timezone.utc).isoformat()
    for filename, raw_bytes in file_items:
        safe_name = Path(filename).name
        blob_name = f"{run_id}/{safe_name}"
        blob_manager.upload_bytes(
            container_name=cfg.raw_blob_container,
            blob_name=blob_name,
            data=raw_bytes,
            metadata={
                "run_id": run_id,
                "original_filename": safe_name,
                "uploaded_at": now_iso,
            },
        )
        uploaded.append(blob_name)
        logger.info("Uploaded raw file to Blob Storage: %s/%s", cfg.raw_blob_container, blob_name)
    # Workers only claim a run after this marker exists, preventing them from
    # reading a partially uploaded multi-file dataset.
    blob_manager.upload_json(
        cfg.raw_blob_container,
        f"{run_id}/_READY.json",
        {"run_id": run_id, "files": uploaded},
    )
    return uploaded


def _read_excel_or_csv_bytes(filename: str, content: bytes) -> dict[str, pd.DataFrame]:
    ext = Path(filename).suffix.lower()
    if ext in (".xlsx", ".xlsm", ".xls"):
        bio = io.BytesIO(content)
        sheets = pd.read_excel(bio, sheet_name=None, engine="openpyxl" if ext != ".xls" else None)
        return {name: _normalize_columns(df) for name, df in sheets.items() if not df.empty}
    if ext == ".csv":
        df = pd.read_csv(io.BytesIO(content))
        return {Path(filename).stem: _normalize_columns(df)}
    raise ValueError(f"Unsupported file format '{ext}' for {filename}. Upload .xlsx, .xls, or .csv.")


def load_bundle_from_blob(
    blob_names: list[str],
    blob_manager: BlobStorageManager,
    run_id: str,
    config: PipelineConfig | None = None,
    use_reference_fallback: bool = True,
) -> RawDatasetBundle:
    """Download raw Excel/CSV blobs from Azure Blob Storage and assemble typed DataFrames."""
    cfg = config or get_config()
    bundle = RawDatasetBundle(run_id=run_id)
    sales_parts: list[pd.DataFrame] = []
    stores_parts: list[pd.DataFrame] = []
    oil_parts: list[pd.DataFrame] = []
    holidays_parts: list[pd.DataFrame] = []
    tx_parts: list[pd.DataFrame] = []

    for blob_name in blob_names:
        raw_bytes = blob_manager.download_bytes(cfg.raw_blob_container, blob_name)
        bundle.blob_paths.append(f"{cfg.raw_blob_container}/{blob_name}")
        bundle.source_files.append(Path(blob_name).name)
        sheets = _read_excel_or_csv_bytes(blob_name, raw_bytes)
        for sheet_name, df in sheets.items():
            role = _classify_sheet(sheet_name, df)
            if role == "sales":
                sales_parts.append(df)
            elif role == "stores":
                stores_parts.append(df)
            elif role == "oil":
                oil_parts.append(df)
            elif role == "holidays":
                holidays_parts.append(df)
            elif role == "transactions":
                tx_parts.append(df)

    if sales_parts:
        bundle.sales = pd.concat(sales_parts, ignore_index=True)
    if stores_parts:
        bundle.stores = pd.concat(stores_parts, ignore_index=True)
    if oil_parts:
        bundle.oil = pd.concat(oil_parts, ignore_index=True)
    if holidays_parts:
        bundle.holidays = pd.concat(holidays_parts, ignore_index=True)
    if tx_parts:
        bundle.transactions = pd.concat(tx_parts, ignore_index=True)

    # Fallback to workspace reference lookup sheets if user uploaded only a sales Excel sheet
    if use_reference_fallback and RAW_CSV_DIR.exists():
        if bundle.stores.empty and (RAW_CSV_DIR / "stores.csv").exists():
            bundle.stores = _normalize_columns(pd.read_csv(RAW_CSV_DIR / "stores.csv"))
        if bundle.oil.empty and (RAW_CSV_DIR / "oil.csv").exists():
            bundle.oil = _normalize_columns(pd.read_csv(RAW_CSV_DIR / "oil.csv"))
        if bundle.holidays.empty and (RAW_CSV_DIR / "holidays_events.csv").exists():
            bundle.holidays = _normalize_columns(pd.read_csv(RAW_CSV_DIR / "holidays_events.csv"))
        if bundle.transactions.empty and (RAW_CSV_DIR / "transactions.csv").exists():
            bundle.transactions = _normalize_columns(pd.read_csv(RAW_CSV_DIR / "transactions.csv"))

    if bundle.sales.empty:
        raise ValueError("No sales sheet/data found in uploaded files.")

    return bundle


def inspect_excel_workbook(path: Path) -> dict[str, int]:
    """Quick sheet row-count inspection using openpyxl read_only mode."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    counts = {}
    for name in wb.sheetnames:
        ws = wb[name]
        counts[name] = max(0, (ws.max_row or 1) - 1)
    wb.close()
    return counts
