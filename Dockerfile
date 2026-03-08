# ── Stage 1: builder ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt


# ── Stage 2: runtime ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

COPY src/       ./src/
COPY app/       ./app/
COPY scripts/   ./scripts/

# Create all runtime directories that non-root user needs to write to
RUN mkdir -p /app/data /app/models /app/sklearn_data \
    && chmod 755 /app/data /app/models /app/sklearn_data

ENV API_HOST=0.0.0.0 \
    API_PORT=8000 \
    LOG_LEVEL=info \
    # HuggingFace / sentence-transformers model cache
    HF_HOME=/app/models \
    # Redirect sklearn dataset downloads away from ~/scikit_learn_data
    SCIKIT_LEARN_DATA=/app/sklearn_data

EXPOSE 8000

COPY docker-entrypoint.sh /docker-entrypoint.sh

# Strip Windows CRLF endings (no-op if already LF), create non-root user
RUN sed -i 's/\r//' /docker-entrypoint.sh \
    && groupadd --gid 1001 appgroup \
    && useradd --uid 1001 --gid appgroup --no-create-home appuser \
    && chown -R appuser:appgroup /app \
    && chmod +x /docker-entrypoint.sh

USER appuser

ENTRYPOINT ["/docker-entrypoint.sh"]