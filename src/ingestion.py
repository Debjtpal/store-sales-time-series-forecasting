"""Raw Excel / CSV ingestion to Azure Blob Storage and sheet parsing from Blob Storage."""

from __future__ import annotations

import hashlib
import io
import json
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



def count_source_rows(filename: str, content: bytes) -> int | None:
    """Count data lines for ordinary CSV inputs without parsing/transforming the data."""
    if Path(filename).suffix.lower() != ".csv" or not content:
        return None
    line_count = content.count(b"\n")
    if not content.endswith(b"\n"):
        line_count += 1
    return max(0, line_count - 1)

def _file_identities(
    file_items: Iterable[tuple[str, bytes]],
) -> list[tuple[str, bytes, str, int]]:
    identities = []
    seen_names: dict[str, str] = {}
    for filename, content in file_items:
        safe_name = Path(filename).name
        if not safe_name or safe_name in {".", ".."}:
            raise ValueError("Every upload must have a valid filename.")
        digest = hashlib.sha256(content).hexdigest()
        normalized_name = safe_name.casefold()
        previous = seen_names.get(normalized_name)
        if previous is not None and previous != digest:
            raise ValueError(f"Upload contains different file contents with the same name '{safe_name}'.")
        if previous is None:
            identities.append((safe_name, content, digest, len(content)))
            seen_names[normalized_name] = digest
    return identities


def upload_batch_fingerprint(file_items: Iterable[tuple[str, bytes]]) -> str:
    identities = _file_identities(file_items)
    signature = sorted((name.casefold(), digest) for name, _, digest, _ in identities)
    packed = json.dumps(signature, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(packed).hexdigest()


def _resolve_existing_files(
    identities: list[tuple[str, bytes, str, int]],
    blob_manager: BlobStorageManager,
    cfg: PipelineConfig,
) -> tuple[list[dict], dict[str, str | None]]:
    entries = blob_manager.list_blobs(cfg.raw_blob_container)
    resolved: dict[str, str | None] = {}
    for filename, _, digest, size in identities:
        match = None
        for entry in entries:
            metadata = entry.get("metadata") or {}
            if not metadata.get("original_filename"):
                continue
            if str(metadata["original_filename"]).casefold() != filename.casefold():
                continue
            if int(entry.get("size_bytes") or 0) != size:
                continue
            stored_digest = metadata.get("sha256")
            if not stored_digest:
                # Backfill metadata for raw blobs uploaded before fingerprinting existed.
                existing_bytes = blob_manager.download_bytes(cfg.raw_blob_container, entry["name"])
                stored_digest = hashlib.sha256(existing_bytes).hexdigest()
                refreshed = {str(k): str(v) for k, v in metadata.items()}
                refreshed.update({
                    "sha256": stored_digest,
                    "size_bytes": str(size),
                    "row_count": str(count_source_rows(filename, existing_bytes) or 0),
                })
                blob_manager.set_blob_metadata(cfg.raw_blob_container, entry["name"], refreshed)
                metadata.update(refreshed)
            if stored_digest == digest:
                match = entry["name"]
                break
        resolved[filename.casefold()] = match
    return entries, resolved


def find_duplicate_batch_run(
    file_items: Iterable[tuple[str, bytes]],
    blob_manager: BlobStorageManager,
    config: PipelineConfig | None = None,
) -> str | None:
    """Return the prior run for an identical batch, using Blob metadata and legacy manifests."""
    cfg = config or get_config()
    identities = _file_identities(file_items)
    fingerprint = upload_batch_fingerprint((name, content) for name, content, _, _ in identities)
    entries, resolved = _resolve_existing_files(identities, blob_manager, cfg)

    marker_entries = [e for e in entries if e["name"].endswith("/_READY.json")]
    for marker in marker_entries:
        metadata = marker.get("metadata") or {}
        if metadata.get("batch_sha256") == fingerprint:
            return marker["name"].rsplit("/", 1)[0]

    if not identities or any(resolved.get(name.casefold()) is None for name, _, _, _ in identities):
        return None

    expected = sorted((name.casefold(), digest) for name, _, digest, _ in identities)
    for marker in marker_entries:
        try:
            manifest = json.loads(blob_manager.download_bytes(cfg.raw_blob_container, marker["name"]))
        except Exception:
            continue
        files = manifest.get("files", [])
        actual = []
        for blob_name in files:
            file_entry = next((e for e in entries if e["name"] == blob_name), None)
            if file_entry is None:
                actual = []
                break
            metadata = file_entry.get("metadata") or {}
            original_name = metadata.get("original_filename", Path(blob_name).name)
            digest = metadata.get("sha256")
            if not digest:
                actual = []
                break
            actual.append((str(original_name).casefold(), digest))
        if sorted(actual) == expected:
            run_id = marker["name"].rsplit("/", 1)[0]
            marker_metadata = {str(k): str(v) for k, v in (marker.get("metadata") or {}).items()}
            marker_metadata.update({"batch_sha256": fingerprint, "run_id": run_id})
            blob_manager.set_blob_metadata(cfg.raw_blob_container, marker["name"], marker_metadata)
            return run_id
    return None


def upload_files_to_blob(
    file_items: Iterable[tuple[str, bytes]],
    blob_manager: BlobStorageManager,
    run_id: str,
    config: PipelineConfig | None = None,
) -> list[str]:
    cfg = config or get_config()
    identities = _file_identities(file_items)
    batch_sha256 = upload_batch_fingerprint((name, content) for name, content, _, _ in identities)
    entries, resolved = _resolve_existing_files(identities, blob_manager, cfg)
    uploaded: list[str] = []
    now_iso = datetime.now(timezone.utc).isoformat()
    for filename, raw_bytes, digest, size in identities:
        blob_name = resolved.get(filename.casefold())
        if blob_name is None:
            blob_name = f"{run_id}/{filename}"
            blob_manager.upload_bytes(
                container_name=cfg.raw_blob_container,
                blob_name=blob_name,
                data=raw_bytes,
                metadata={
                    "run_id": run_id,
                    "original_filename": filename,
                    "uploaded_at": now_iso,
                    "sha256": digest,
                    "size_bytes": str(size),
                    "row_count": str(count_source_rows(filename, raw_bytes) or 0),
                },
            )
            logger.info("Uploaded raw file to Blob Storage: %s/%s", cfg.raw_blob_container, blob_name)
        else:
            logger.info("Reusing matching raw blob %s/%s", cfg.raw_blob_container, blob_name)
        uploaded.append(blob_name)

    marker_name = f"{run_id}/_READY.json"
    if not blob_manager.blob_exists(cfg.raw_blob_container, marker_name):
        blob_manager.upload_json(
            cfg.raw_blob_container,
            marker_name,
            {"run_id": run_id, "files": uploaded, "batch_sha256": batch_sha256},
            metadata={"run_id": run_id, "batch_sha256": batch_sha256},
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
    source_container: str | None = None,
) -> RawDatasetBundle:
    """Download raw Excel/CSV blobs from Azure Blob Storage and assemble typed DataFrames."""
    cfg = config or get_config()
    bundle = RawDatasetBundle(run_id=run_id)
    sales_parts: list[pd.DataFrame] = []
    stores_parts: list[pd.DataFrame] = []
    oil_parts: list[pd.DataFrame] = []
    holidays_parts: list[pd.DataFrame] = []
    tx_parts: list[pd.DataFrame] = []

    input_container = source_container or cfg.raw_blob_container
    for blob_name in blob_names:
        raw_bytes = blob_manager.download_bytes(input_container, blob_name)
        bundle.blob_paths.append(f"{input_container}/{blob_name}")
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
