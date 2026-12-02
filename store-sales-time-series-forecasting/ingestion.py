import argparse
from pathlib import Path
import tempfile
from typing import Dict, Mapping, Tuple

import pandas as pd
from azure.storage.blob import ContainerClient

from blob_storage import get_blob_container_client


SOURCE_COLUMNS = {
    "train.csv": {"id", "date", "store_nbr", "family", "sales", "onpromotion"},
    "test.csv": {"id", "date", "store_nbr", "family", "onpromotion"},
    "stores.csv": {"store_nbr", "city", "state", "type", "cluster"},
    "transactions.csv": {"date", "store_nbr", "transactions"},
    "oil.csv": {"date", "dcoilwtico"},
    "holidays_events.csv": {
        "date",
        "type",
        "locale",
        "locale_name",
        "description",
        "transferred",
    },
    "sample_submission.csv": {"id", "sales"},
}
DATE_COLUMNS = {
    "train.csv": ("date",),
    "test.csv": ("date",),
    "transactions.csv": ("date",),
    "oil.csv": ("date",),
    "holidays_events.csv": ("date",),
}
NUMERIC_COLUMNS = {
    "train.csv": ("id", "store_nbr", "sales", "onpromotion"),
    "test.csv": ("id", "store_nbr", "onpromotion"),
    "stores.csv": ("store_nbr", "cluster"),
    "transactions.csv": ("store_nbr", "transactions"),
    "oil.csv": ("dcoilwtico",),
    "sample_submission.csv": ("id", "sales"),
}
NON_NULL_COLUMNS = {
    "train.csv": ("id", "date", "store_nbr", "family", "sales", "onpromotion"),
    "test.csv": ("id", "date", "store_nbr", "family", "onpromotion"),
    "stores.csv": ("store_nbr", "city", "state", "type", "cluster"),
    "transactions.csv": ("date", "store_nbr", "transactions"),
    "oil.csv": ("date",),
    "holidays_events.csv": ("date", "type", "locale", "locale_name"),
    "sample_submission.csv": ("id", "sales"),
}
FACT_FILES = ("train.csv", "test.csv")
CHUNK_SIZE = 100_000
DATASET_PREFIX = "store-sales-time-series-forecasting"


def _validate_header(csv_path: Path) -> None:
    columns = set(pd.read_csv(csv_path, nrows=0).columns)
    required = SOURCE_COLUMNS[csv_path.name]
    missing = sorted(required - columns)
    if missing:
        raise ValueError(
            f"{csv_path.name} is missing required columns: {', '.join(missing)}"
        )


def _normalize_chunk(filename: str, chunk: pd.DataFrame) -> pd.DataFrame:
    for column in NON_NULL_COLUMNS[filename]:
        if chunk[column].isna().any():
            raise ValueError(
                f"{filename} contains empty values in required column '{column}'"
            )

    for column in DATE_COLUMNS.get(filename, ()):
        parsed_dates = pd.to_datetime(chunk[column], format="%Y-%m-%d", errors="raise")
        chunk[column] = parsed_dates.dt.strftime("%Y-%m-%d")

    for column in NUMERIC_COLUMNS.get(filename, ()):
        chunk[column] = pd.to_numeric(chunk[column], errors="raise")

    if filename == "holidays_events.csv":
        transferred = chunk["transferred"].astype("string").str.lower()
        invalid_values = ~transferred.isin(("true", "false"))
        if invalid_values.any():
            raise ValueError("holidays_events.csv has invalid values in 'transferred'")
        chunk["transferred"] = transferred.eq("true")

    return chunk


def _write_silver_csv(source_path: Path, destination: Path, chunk_size: int) -> int:
    _validate_header(source_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0

    for chunk in pd.read_csv(source_path, chunksize=chunk_size):
        normalized = _normalize_chunk(source_path.name, chunk)
        normalized.to_csv(
            destination,
            index=False,
            mode="w" if row_count == 0 else "a",
            header=row_count == 0,
        )
        row_count += len(normalized)

    if row_count == 0:
        raise ValueError(f"{source_path.name} contains no data rows")
    return row_count


def _validate_reference_keys(silver_dir: Path) -> None:
    stores = pd.read_csv(silver_dir / "stores.csv")
    transactions = pd.read_csv(silver_dir / "transactions.csv")
    oil = pd.read_csv(silver_dir / "oil.csv")

    checks = (
        (stores, ("store_nbr",), "stores.csv"),
        (transactions, ("date", "store_nbr"), "transactions.csv"),
        (oil, ("date",), "oil.csv"),
    )
    for frame, keys, filename in checks:
        if frame.duplicated(list(keys)).any():
            joined_keys = ", ".join(keys)
            raise ValueError(f"{filename} contains duplicate key values for {joined_keys}")


def _write_gold_fact(
    silver_dir: Path,
    destination: Path,
    filename: str,
    chunk_size: int,
    stores: pd.DataFrame,
    transactions: pd.DataFrame,
    oil: pd.DataFrame,
    holiday_features: pd.DataFrame,
) -> int:
    source_path = silver_dir / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0

    for chunk in pd.read_csv(source_path, chunksize=chunk_size):
        features = (
            chunk.merge(stores, on="store_nbr", how="left", validate="many_to_one")
            .merge(
                transactions,
                on=["date", "store_nbr"],
                how="left",
                validate="many_to_one",
            )
            .merge(oil, on="date", how="left", validate="many_to_one")
            .merge(holiday_features, on="date", how="left", validate="many_to_one")
        )
        if len(features) != len(chunk):
            raise RuntimeError(f"Feature joins changed the row count for {filename}")
        features.to_csv(
            destination,
            index=False,
            mode="w" if row_count == 0 else "a",
            header=row_count == 0,
        )
        row_count += len(features)

    return row_count


def prepare_layers(
    input_dir: Path, work_dir: Path, chunk_size: int = CHUNK_SIZE
) -> Tuple[Dict[str, Dict[str, Path]], Dict[str, int]]:
    """Validate local CSVs and prepare Silver and Gold files without uploading."""
    missing_files = [
        name for name in SOURCE_COLUMNS if not (input_dir / name).is_file()
    ]
    if missing_files:
        raise FileNotFoundError(f"Missing input CSV files: {', '.join(missing_files)}")

    silver_dir = work_dir / "silver"
    gold_dir = work_dir / "gold"
    row_counts: Dict[str, int] = {}
    for filename in SOURCE_COLUMNS:
        row_counts[filename] = _write_silver_csv(
            input_dir / filename, silver_dir / filename, chunk_size
        )

    _validate_reference_keys(silver_dir)

    stores = pd.read_csv(silver_dir / "stores.csv")
    transactions = pd.read_csv(silver_dir / "transactions.csv")
    oil = pd.read_csv(silver_dir / "oil.csv")
    holidays = pd.read_csv(silver_dir / "holidays_events.csv")
    holiday_features = (
        holidays.groupby("date", as_index=False)
        .agg(
            holiday_event_count=("type", "size"),
            holiday_event_types=(
                "type",
                lambda values: "|".join(sorted(set(values.astype(str)))),
            ),
        )
    )

    for filename in FACT_FILES:
        output_name = "forecast_" + filename
        row_counts[output_name] = _write_gold_fact(
            silver_dir,
            gold_dir / output_name,
            filename,
            chunk_size,
            stores,
            transactions,
            oil,
            holiday_features,
        )

    layers: Dict[str, Dict[str, Path]] = {
        "bronze": {filename: input_dir / filename for filename in SOURCE_COLUMNS},
        "silver": {filename: silver_dir / filename for filename in SOURCE_COLUMNS},
        "gold": {
            "forecast_train.csv": gold_dir / "forecast_train.csv",
            "forecast_test.csv": gold_dir / "forecast_test.csv",
        },
    }
    return layers, row_counts


def publish_layers(
    container: ContainerClient,
    layers: Mapping[str, Mapping[str, Path]],
    dataset_prefix: str = DATASET_PREFIX,
) -> int:
    uploaded = 0
    for layer_name, files in layers.items():
        for filename, local_path in files.items():
            blob_name = f"{layer_name}/{dataset_prefix}/{filename}"
            blob_client = container.get_blob_client(blob_name)
            with local_path.open("rb") as input_file:
                blob_client.upload_blob(input_file, overwrite=True)
            uploaded += 1
            print(f"Published {blob_name}")
    return uploaded


def ingest_dataset(input_dir: Path, chunk_size: int = CHUNK_SIZE) -> int:
    with tempfile.TemporaryDirectory(prefix="store-sales-ingestion-") as work_dir:
        layers, row_counts = prepare_layers(input_dir, Path(work_dir), chunk_size)
        container = get_blob_container_client()
        uploaded = publish_layers(container, layers)

    for filename, count in row_counts.items():
        print(f"Validated {filename}: {count} rows")
    return uploaded


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate Store Sales CSVs and publish Bronze, Silver, and Gold layers."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing the Store Sales CSV files.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=CHUNK_SIZE,
        help="Number of rows to process at a time.",
    )
    args = parser.parse_args()
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be greater than zero")

    uploaded = ingest_dataset(args.input_dir, args.chunk_size)
    print(f"Published {uploaded} files to Azure Blob Storage.")


if __name__ == "__main__":
    main()
