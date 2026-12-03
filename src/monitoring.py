"""Prometheus instruments shared by the API and pipeline workers."""
from prometheus_client import Counter, Gauge, Histogram

LAYER_OPERATIONS = Counter(
    "medallion_layer_operations_total",
    "Cosmos operations performed against each medallion layer.",
    ("layer", "operation"),
)
LAYER_DOCUMENTS_WRITTEN = Counter(
    "medallion_layer_documents_written_total",
    "Documents upserted to each medallion layer.",
    ("layer",),
)
LAYER_BYTES_WRITTEN = Counter(
    "medallion_layer_payload_bytes_written_total",
    "Approximate UTF-8 JSON payload bytes submitted for upsert.",
    ("layer",),
)
LAYER_OPERATION_SECONDS = Histogram(
    "medallion_layer_operation_duration_seconds",
    "Duration of Cosmos operations by layer and operation.",
    ("layer", "operation"),
)
LAYER_DOCUMENTS = Gauge(
    "medallion_layer_documents",
    "Current Cosmos document count for a medallion layer.",
    ("layer",),
)
LAYER_ESTIMATED_BYTES = Gauge(
    "medallion_layer_estimated_document_bytes",
    "Estimated serialized document bytes, extrapolated from a document sample.",
    ("layer",),
)
LAYER_AVAILABLE = Gauge(
    "medallion_layer_available",
    "Whether the layer was reachable during the latest inventory refresh.",
    ("layer",),
)

def layer_label(container_name: str, config) -> str:
    return {
        config.bronze_container: "bronze",
        config.silver_container: "silver",
        config.gold_container: "gold",
    }.get(container_name, "other")


from pathlib import Path
import os

CONTAINER_CPU = Gauge(
    "mlops_container_cpu_usage_seconds_total",
    "Cumulative CPU time consumed by this application container from its cgroup.",
    ("container",),
)
CONTAINER_MEMORY = Gauge(
    "mlops_container_memory_current_bytes",
    "Current memory charged to this application container cgroup.",
    ("container",),
)
CONTAINER_MEMORY_LIMIT = Gauge(
    "mlops_container_memory_limit_bytes",
    "Configured memory limit for this application container cgroup (0 means unlimited).",
    ("container",),
)

def _read_number(path: str, key: str | None = None) -> float:
    try:
        content = Path(path).read_text().strip()
        if key:
            content = next(line.split()[1] for line in content.splitlines() if line.startswith(key + " "))
        return float(content)
    except (OSError, StopIteration, ValueError, IndexError):
        return 0.0

def _cpu_seconds() -> float:
    usage = _read_number("/sys/fs/cgroup/cpu.stat", "usage_usec")
    return usage / 1_000_000 if usage else _read_number("/sys/fs/cgroup/cpuacct/cpuacct.usage") / 1_000_000_000

def _memory_current() -> float:
    value = _read_number("/sys/fs/cgroup/memory.current")
    return value if value else _read_number("/sys/fs/cgroup/memory/memory.usage_in_bytes")

def _memory_limit() -> float:
    raw = Path("/sys/fs/cgroup/memory.max")
    try:
        value = raw.read_text().strip()
        if value != "max":
            return float(value)
    except OSError:
        pass
    value = _read_number("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    return 0.0 if value > 1e18 else value

def configure_container_metrics(container: str) -> None:
    """Expose resource readings from the current container's cgroup (no host mounts)."""
    CONTAINER_CPU.labels(container).set_function(_cpu_seconds)
    CONTAINER_MEMORY.labels(container).set_function(_memory_current)
    CONTAINER_MEMORY_LIMIT.labels(container).set_function(_memory_limit)
