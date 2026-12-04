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

_DURATION_BUCKETS = (1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000, 60000, 120000, 300000, 900000)
UPLOAD_LATENCY_MS = Histogram("pipeline_upload_latency_ms", "End-to-end upload endpoint latency in milliseconds.", buckets=_DURATION_BUCKETS)
UPLOAD_COMPUTATION_MS = Histogram("pipeline_upload_computation_time_ms", "Upload endpoint computation time excluding request body transfer.", buckets=_DURATION_BUCKETS)
UPLOAD_CPU_TIME_MS = Histogram("pipeline_upload_cpu_time_ms", "Process CPU time spent handling uploads in milliseconds.", buckets=_DURATION_BUCKETS)
UPLOAD_CPU_UTILIZATION = Histogram("pipeline_upload_cpu_utilization_percent", "Upload endpoint CPU time divided by wall time, in percent.", buckets=(0, 1, 5, 10, 20, 40, 60, 80, 100, 150, 200, 400))
UPLOAD_BYTES = Counter("pipeline_upload_bytes_total", "Bytes received by the upload endpoint.")
UPLOAD_INPUT_ROWS = Counter("pipeline_upload_input_rows_total", "Input CSV data rows received by upload requests.")
STAGE_DURATION_MS = Histogram("pipeline_stage_duration_ms", "Pipeline stage wall-clock duration in milliseconds.", ("stage",), buckets=_DURATION_BUCKETS)
STAGE_CPU_TIME_MS = Histogram("pipeline_stage_cpu_time_ms", "Pipeline stage process CPU time in milliseconds.", ("stage",), buckets=_DURATION_BUCKETS)
STAGE_CPU_UTILIZATION = Histogram("pipeline_stage_cpu_utilization_percent", "Pipeline stage CPU time divided by wall time, in percent.", ("stage",), buckets=(0, 1, 5, 10, 20, 40, 60, 80, 100, 150, 200, 400))
STAGE_ROWS_PROCESSED = Counter("pipeline_stage_rows_processed_total", "Rows processed by pipeline stage.", ("stage",))

def record_upload_metrics(metrics: dict) -> None:
    UPLOAD_LATENCY_MS.observe(float(metrics.get("latency_ms", 0)))
    UPLOAD_COMPUTATION_MS.observe(float(metrics.get("computation_time_ms", 0)))
    UPLOAD_CPU_TIME_MS.observe(float(metrics.get("cpu_time_ms", 0)))
    UPLOAD_CPU_UTILIZATION.observe(float(metrics.get("cpu_utilization_pct", 0)))
    UPLOAD_BYTES.inc(float(metrics.get("bytes_received", 0)))
    UPLOAD_INPUT_ROWS.inc(float(metrics.get("input_rows_total", 0)))

def record_stage_metrics(stage: str, metrics: dict) -> None:
    STAGE_DURATION_MS.labels(stage).observe(float(metrics.get("duration_ms", 0)))
    STAGE_CPU_TIME_MS.labels(stage).observe(float(metrics.get("cpu_time_ms", 0)))
    STAGE_CPU_UTILIZATION.labels(stage).observe(float(metrics.get("cpu_utilization_pct", 0)))
    STAGE_ROWS_PROCESSED.labels(stage).inc(float(metrics.get("rows_processed", 0)))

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
