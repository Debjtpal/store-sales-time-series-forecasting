# Containerized pipeline

## Target flow

1. **Blob-to-Bronze worker** watches the configured raw input prefix, claims a run, downloads its source files, validates and cleans them, enriches the records, then writes a complete Bronze dataset and run manifest to Blob. Cosmos Bronze remains a capped browsing/index layer. A durable run status makes retries idempotent.
2. **Bronze-to-Silver and training worker** claims completed Bronze manifests, builds causal lag/rolling features, publishes Silver, trains the model using the chronological split, and publishes versioned model artifacts plus a `model-ready` manifest. It must process one run at a time per dataset and never overwrite a model artifact still used by serving.
3. **Prediction API** loads the active model and matching Silver state at startup (or on a model-ready version change), validates prediction requests, predicts, and writes each request/result as an append-only Gold record. It does not train models in the request path.

Azurite and Cosmos are infrastructure dependencies, not part of those three application containers. Use named volumes locally, health checks and `depends_on: condition: service_healthy`, environment-based endpoints, and a shared read-only artifact volume only for local development. In Azure, replace Azurite with Blob Storage and use managed identity; keep secrets out of images and compose files.

## Implemented local flow

`docker compose up --build` starts `api`, `bronze-worker`, `silver-worker`, Azurite, and the Cosmos emulator. Uploads through the dashboard/API and the sample-data endpoint are queued in `raw-uploads/<run_id>/`; the API returns a run ID without waiting for training. The uploader writes `_READY.json` after all files have landed, so the Bronze worker does not read a partially uploaded batch.

The Bronze worker writes the complete enriched frame to `bronze-clean/<run_id>/bronze_clean.csv`, compact representative documents to Cosmos Bronze, and context/status JSON to `eda-reports`. The Silver worker waits for the Bronze completion status, then writes Silver, trains the model, publishes metrics and forecast documents to Gold, stores model files in `model-artifacts/<run_id>/`, and updates `model-artifacts/active_model.json` only after the matching Silver and model artifacts are ready. Both workers poll and retry incomplete runs; status records are under `eda-reports/<run_id>/`.

`worker_artifacts` is shared by the Silver worker and API for the current local serving files. The versioned model and Silver data are also in Blob Storage; use an object-store version lookup or immutable per-run mounts instead of the shared volume when moving to multiple API replicas or cloud deployment. Configure credentials through deployment secrets outside this local emulator Compose file.

## Operations

- Start: `docker compose up --build -d`
- View services: `docker compose ps`
- Follow worker progress: `docker compose logs -f bronze-worker silver-worker`
- Stop: `docker compose down` (keeps named data volumes); add `-v` only when intentionally clearing local state.
- Training data is not copied into the image or checked into Git. Upload the sales input and auxiliary tables (stores, oil, holidays, and transactions) together, or mount a local reference-data directory for development. This avoids committing the 122 MB `train.csv` file.
