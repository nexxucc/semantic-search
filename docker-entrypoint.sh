#!/bin/bash
# docker-entrypoint.sh
#
# Runs ingestion if the vector store / clustering pipeline are missing,
# then starts the uvicorn server.
# This makes the container self-contained on first run.

set -e

PIPELINE_FILE="/app/data/clusters/pipeline.pkl"

if [ ! -f "$PIPELINE_FILE" ]; then
    echo "==> First run: running ingestion script (this may take several minutes) ..."
    python -m scripts.ingest
    echo "==> Ingestion complete."
else
    echo "==> Data already ingested — skipping ingest."
fi

echo "==> Starting uvicorn on port ${API_PORT:-8000} ..."
exec uvicorn app.main:app \
    --host "${API_HOST:-0.0.0.0}" \
    --port "${API_PORT:-8000}" \
    --log-level "${LOG_LEVEL:-info}"
