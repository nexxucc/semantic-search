from __future__ import annotations
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from src.search import SearchService
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)
_service: Optional[SearchService] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _service
    logger.info("Initialising SearchService ...")
    try:
        _service = SearchService()
        logger.info("SearchService ready.")
    except FileNotFoundError as e:
        logger.error("Missing data: %s", e)
        logger.error(
            "Run python -m scripts.ingest before starting the server.")
        raise
    except Exception as e:
        logger.error("Failed to initialise SearchService: %s",
                     e, exc_info=True)
        raise
    yield
    logger.info("Shutting down.")
app = FastAPI(
    title="Trademarkia Semantic Search",
    description="Semantic search over the 20 Newsgroups corpus.",
    version="1.0.0",
    lifespan=lifespan,
)


def strip_whitespace_validator(v: str) -> str:
    stripped = v.strip()
    if not stripped:
        raise ValueError("query must not be blank")
    return stripped


class QueryBase(BaseModel):
    query: str = Field(..., min_length=1)

    @field_validator("query")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return strip_whitespace_validator(v)


class QueryRequest(QueryBase):
    pass


class ThresholdRequest(BaseModel):
    threshold: float = Field(..., gt=0.0, le=1.0)


class ThresholdExplainRequest(QueryBase):
    pass


def _require_service() -> SearchService:
    if _service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service is not initialised.",
        )
    return _service


@app.post("/query")
async def query_endpoint(request: QueryRequest):
    svc = _require_service()
    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, svc.query, request.query)
        return result
    except Exception as e:
        logger.error("Query failed: %s", e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        )


@app.get("/cache/stats")
async def cache_stats():
    return _require_service().cache.stats


@app.delete("/cache")
async def flush_cache():
    _require_service().cache.flush()
    return {"status": "ok", "message": "Cache flushed and statistics reset."}


@app.get("/health")
async def health():
    if _service is None:
        return {"status": "initialising", "vector_store_docs": 0, "cache_entries": 0}
    return {
        "status": "ok",
        "vector_store_docs": _service.vector_store.count(),
        "cache_entries": _service.cache.size,
        "similarity_threshold": _service.cache.threshold,
    }


@app.post("/cache/threshold")
async def set_threshold(request: ThresholdRequest):
    svc = _require_service()
    old = svc.cache.threshold
    svc.cache.set_threshold(request.threshold)
    logger.info("Threshold updated: %.4f -> %.4f", old, request.threshold)
    return {"status": "ok", "old_threshold": old, "new_threshold": request.threshold}


@app.post("/cache/threshold/explain")
async def explain_threshold(request: ThresholdExplainRequest):
    svc = _require_service()
    raw = svc.explain_threshold(request.query)
    return {
        "query": request.query,
        "current_threshold": svc.cache.threshold,
        "threshold_sweep": {str(k): v for k, v in raw.items()},
    }
