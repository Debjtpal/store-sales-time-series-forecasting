"""Local Azure Blob Storage (Azurite) and Azure Cosmos DB Emulator clients."""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Iterable

from azure.core.exceptions import ResourceExistsError
from azure.cosmos import CosmosClient, PartitionKey

from src.monitoring import (
    LAYER_BYTES_WRITTEN, LAYER_DOCUMENTS, LAYER_DOCUMENTS_WRITTEN,
    LAYER_OPERATION_SECONDS, LAYER_OPERATIONS, layer_label,
)
from azure.storage.blob import BlobServiceClient

from src.config import PipelineConfig, get_config

logger = logging.getLogger(__name__)
logging.getLogger("azure").setLevel(logging.WARNING)


class BlobStorageManager:
    """Manages raw Excel uploads and pipeline artifacts in Azure Blob Storage (Azurite)."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or get_config()
        self.client = BlobServiceClient.from_connection_string(
            self.config.blob_connection_string
        )

    def ensure_containers(self) -> None:
        containers = (
            self.config.raw_blob_container,
            self.config.bronze_blob_container,
            self.config.silver_blob_container,
            self.config.reports_blob_container,
            self.config.models_blob_container,
        )
        for name in containers:
            try:
                self.client.create_container(name)
            except ResourceExistsError:
                pass

    def upload_bytes(
        self,
        container_name: str,
        blob_name: str,
        data: bytes,
        metadata: dict[str, str] | None = None,
        overwrite: bool = True,
    ) -> str:
        self.ensure_containers()
        blob_client = self.client.get_blob_client(container=container_name, blob=blob_name)
        blob_client.upload_blob(data, overwrite=overwrite, metadata=metadata or {})
        return f"{container_name}/{blob_name}"

    def upload_json(
        self,
        container_name: str,
        blob_name: str,
        payload: Any,
        metadata: dict[str, str] | None = None,
    ) -> str:
        raw = json.dumps(payload, default=str, indent=2).encode("utf-8")
        return self.upload_bytes(container_name, blob_name, raw, metadata=metadata)

    def blob_exists(self, container_name: str, blob_name: str) -> bool:
        blob_client = self.client.get_blob_client(container=container_name, blob=blob_name)
        return blob_client.exists()

    def set_blob_metadata(
        self, container_name: str, blob_name: str, metadata: dict[str, str]
    ) -> None:
        blob_client = self.client.get_blob_client(container=container_name, blob=blob_name)
        blob_client.set_blob_metadata(metadata)

    def download_bytes(self, container_name: str, blob_name: str) -> bytes:
        blob_client = self.client.get_blob_client(container=container_name, blob=blob_name)
        return blob_client.download_blob().readall()

    def list_blobs(self, container_name: str | None = None) -> list[dict[str, Any]]:
        self.ensure_containers()
        containers = (
            [container_name]
            if container_name
            else [
                self.config.raw_blob_container,
                self.config.bronze_blob_container,
                self.config.silver_blob_container,
                self.config.reports_blob_container,
                self.config.models_blob_container,
            ]
        )
        results: list[dict[str, Any]] = []
        for cname in containers:
            cc = self.client.get_container_client(cname)
            for blob in cc.list_blobs(include=["metadata"]):
                results.append(
                    {
                        "container": cname,
                        "name": blob.name,
                        "size_bytes": blob.size,
                        "last_modified": blob.last_modified.isoformat()
                        if blob.last_modified
                        else None,
                        "metadata": blob.metadata or {},
                    }
                )
        return results


class CosmosMedallionClient:
    """Manages Medallion layers (bronze_layer, silver_layer, gold_layer) in Azure Cosmos DB."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or get_config()
        self.client = CosmosClient(self.config.cosmos_endpoint, credential=self.config.cosmos_key)
        self.database = None
        self._containers: dict[str, Any] = {}

    def ensure_schema(self) -> dict[str, str]:
        self.database = self.client.create_database_if_not_exists(id=self.config.cosmos_database)
        specs = {
            self.config.bronze_container: "/partitionKey",
            self.config.silver_container: "/partitionKey",
            self.config.gold_container: "/docType",
        }
        for cname, pk in specs.items():
            self._containers[cname] = self.database.create_container_if_not_exists(
                id=cname,
                partition_key=PartitionKey(path=pk),
            )
        return {k: v.id for k, v in self._containers.items()}

    def get_container(self, container_name: str):
        if container_name not in self._containers:
            self.ensure_schema()
        return self._containers[container_name]

    def reset_container(self, container_name: str) -> None:
        """Recreate a layer container cleanly so each full pipeline run shows fresh layer contents."""
        if self.database is None:
            self.database = self.client.create_database_if_not_exists(id=self.config.cosmos_database)
        pk_path = "/docType" if container_name == self.config.gold_container else "/partitionKey"
        try:
            self.database.delete_container(container_name)
        except Exception:
            pass
        self._containers[container_name] = self.database.create_container_if_not_exists(
            id=container_name,
            partition_key=PartitionKey(path=pk_path),
        )

    def upsert_documents(
        self,
        container_name: str,
        documents: Iterable[dict[str, Any]],
        max_workers: int | None = None,
    ) -> int:
        container = self.get_container(container_name)
        docs = list(documents)
        if not docs:
            return 0
        label = layer_label(container_name, self.config)
        started = time.perf_counter()
        workers = max_workers or self.config.cosmos_write_workers
        if workers <= 1 or len(docs) <= 10:
            for doc in docs:
                container.upsert_item(doc)
            written = len(docs)
        else:
            written = 0
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(container.upsert_item, doc) for doc in docs]
                for fut in as_completed(futures):
                    fut.result()
                    written += 1
        elapsed = time.perf_counter() - started
        LAYER_OPERATIONS.labels(label, "upsert").inc()
        LAYER_DOCUMENTS_WRITTEN.labels(label).inc(written)
        LAYER_BYTES_WRITTEN.labels(label).inc(sum(len(json.dumps(doc, ensure_ascii=False, default=str).encode("utf-8")) for doc in docs))
        LAYER_OPERATION_SECONDS.labels(label, "upsert").observe(elapsed)
        return written

    def query_layer(
        self,
        container_name: str,
        query: str = "SELECT * FROM c",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        container = self.get_container(container_name)
        label = layer_label(container_name, self.config)
        started = time.perf_counter()
        q_norm = query.strip()
        if q_norm.upper().startswith("SELECT *") and "TOP " not in q_norm.upper():
            q_norm = f"SELECT TOP {int(limit)} " + q_norm[len("SELECT "):]
        items: list[dict[str, Any]] = []
        iterator = container.query_items(
            query=q_norm,
            enable_cross_partition_query=True,
            max_item_count=limit,
        )
        for item in iterator:
            items.append(item)
            if len(items) >= limit:
                break
        LAYER_OPERATIONS.labels(label, "query").inc()
        LAYER_OPERATION_SECONDS.labels(label, "query").observe(time.perf_counter() - started)
        return items

    def count_layer(self, container_name: str) -> int:
        container = self.get_container(container_name)
        label = layer_label(container_name, self.config)
        started = time.perf_counter()
        res = list(
            container.query_items(
                query="SELECT VALUE COUNT(1) FROM c",
                enable_cross_partition_query=True,
            )
        )
        count = int(res[0]) if res else 0
        LAYER_OPERATIONS.labels(label, "count").inc()
        LAYER_DOCUMENTS.labels(label).set(count)
        LAYER_OPERATION_SECONDS.labels(label, "count").observe(time.perf_counter() - started)
        return count

    def get_layer_overview(self) -> dict[str, Any]:
        self.ensure_schema()
        layers = {}
        for cname in (
            self.config.bronze_container,
            self.config.silver_container,
            self.config.gold_container,
        ):
            count = self.count_layer(cname)
            sample = self.query_layer(cname, "SELECT * FROM c", limit=5)
            layers[cname] = {
                "container": cname,
                "document_count": count,
                "sample_documents": sample,
            }
        return {
            "database": self.config.cosmos_database,
            "endpoint": self.config.cosmos_endpoint,
            "cosmos_ui_url": self.config.cosmos_ui_url,
            "layers": layers,
        }
