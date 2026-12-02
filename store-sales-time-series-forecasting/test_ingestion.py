import csv
from pathlib import Path

import pandas as pd
import pytest

from ingestion import prepare_layers, publish_layers


def _write_csv(directory: Path, filename: str, rows: list) -> None:
    columns = list(rows[0])
    with (directory / filename).open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _write_dataset(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _write_csv(
        directory,
        "train.csv",
        [
            {
                "id": 1,
                "date": "2017-01-01",
                "store_nbr": 1,
                "family": "GROCERY",
                "sales": 10.0,
                "onpromotion": 0,
            },
            {
                "id": 2,
                "date": "2017-01-02",
                "store_nbr": 1,
                "family": "GROCERY",
                "sales": 12.0,
                "onpromotion": 1,
            },
        ],
    )
    _write_csv(
        directory,
        "test.csv",
        [
            {
                "id": 3,
                "date": "2017-01-03",
                "store_nbr": 1,
                "family": "GROCERY",
                "onpromotion": 0,
            }
        ],
    )
    _write_csv(
        directory,
        "stores.csv",
        [
            {
                "store_nbr": 1,
                "city": "Quito",
                "state": "Pichincha",
                "type": "A",
                "cluster": 1,
            }
        ],
    )
    _write_csv(
        directory,
        "transactions.csv",
        [{"date": "2017-01-01", "store_nbr": 1, "transactions": 100}],
    )
    _write_csv(
        directory,
        "oil.csv",
        [{"date": "2017-01-01", "dcoilwtico": 50.0}],
    )
    _write_csv(
        directory,
        "holidays_events.csv",
        [
            {
                "date": "2017-01-01",
                "type": "Holiday",
                "locale": "National",
                "locale_name": "Ecuador",
                "description": "New Year",
                "transferred": "False",
            },
            {
                "date": "2017-01-01",
                "type": "Additional",
                "locale": "National",
                "locale_name": "Ecuador",
                "description": "New Year Extra",
                "transferred": "False",
            },
        ],
    )
    _write_csv(directory, "sample_submission.csv", [{"id": 3, "sales": 0.0}])


def test_prepare_layers_builds_joined_forecast_tables_without_row_multiplication(
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "input"
    work_dir = tmp_path / "work"
    _write_dataset(input_dir)

    layers, counts = prepare_layers(input_dir, work_dir, chunk_size=1)

    assert counts["train.csv"] == 2
    assert counts["forecast_train.csv"] == 2
    assert counts["forecast_test.csv"] == 1
    assert len(layers["bronze"]) == 7
    assert len(layers["silver"]) == 7
    assert len(layers["gold"]) == 2

    train = pd.read_csv(layers["gold"]["forecast_train.csv"])
    assert train.loc[0, "transactions"] == 100
    assert train.loc[0, "holiday_event_count"] == 2
    assert train.loc[0, "holiday_event_types"] == "Additional|Holiday"
    assert len(train) == 2

    test = pd.read_csv(layers["gold"]["forecast_test.csv"])
    assert "sales" not in test.columns
    assert pd.isna(test.loc[0, "transactions"])


def test_prepare_layers_fails_with_a_clear_error_for_missing_columns(
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "input"
    _write_dataset(input_dir)
    (input_dir / "test.csv").write_text(
        "id,date,store_nbr,onpromotion\n3,2017-01-03,1,0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="test.csv is missing required columns: family"):
        prepare_layers(input_dir, tmp_path / "work", chunk_size=1)


def test_publish_layers_writes_each_layer_to_its_prefixed_blob_path(
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "input"
    _write_dataset(input_dir)
    layers, _ = prepare_layers(input_dir, tmp_path / "work", chunk_size=1)
    container = _FakeContainer()

    uploaded = publish_layers(container, layers)

    assert uploaded == 16
    assert "bronze/store-sales-time-series-forecasting/train.csv" in container.blobs
    assert "silver/store-sales-time-series-forecasting/train.csv" in container.blobs
    assert (
        "gold/store-sales-time-series-forecasting/forecast_test.csv" in container.blobs
    )


class _FakeBlobClient:
    def __init__(self, blob_name: str, blobs: dict) -> None:
        self.blob_name = blob_name
        self.blobs = blobs

    def upload_blob(self, data, overwrite: bool = False) -> None:
        assert overwrite
        self.blobs[self.blob_name] = data.read()


class _FakeContainer:
    def __init__(self) -> None:
        self.blobs = {}

    def get_blob_client(self, blob_name: str) -> _FakeBlobClient:
        return _FakeBlobClient(blob_name, self.blobs)
