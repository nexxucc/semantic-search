from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

import chromadb
import numpy as np

from src.config import CHROMA_DIR, COLLECTION_NAME, TOP_K_RESULTS

try:
    import httpx
except ImportError:  # pragma: no cover - optional dependency
    httpx = None

try:
    import requests
except ImportError:  # pragma: no cover - optional dependency
    requests = None

_TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (ConnectionError, TimeoutError)
if httpx is not None:
    _TRANSIENT_ERRORS += (httpx.HTTPError,)
if requests is not None:
    _TRANSIENT_ERRORS += (requests.exceptions.RequestException,)

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, persist_dir: str = str(CHROMA_DIR)) -> None:
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,  # we supply our own embeddings; avoid DefaultEmbeddingFunction
        )

    def add_documents(
        self,
        ids: List[str],
        embeddings: np.ndarray,
        documents: List[str],
        metadatas: List[Dict[str, Any]],
        batch_size: int = 512,
    ) -> None:
        n = len(ids)
        max_attempts = 3
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_ids = ids[start:end]
            batch_embeddings = embeddings[start:end].tolist()
            batch_documents = documents[start:end]
            batch_metadatas = metadatas[start:end]

            for attempt in range(1, max_attempts + 1):
                try:
                    self._collection.upsert(
                        ids=batch_ids,
                        embeddings=batch_embeddings,
                        documents=batch_documents,
                        metadatas=batch_metadatas,
                    )
                    logger.info("  Inserted %d/%d documents", end, n)
                    break
                except _TRANSIENT_ERRORS as e:
                    logger.error(
                        "Failed to insert batch start=%d end=%d n=%d attempt=%d/%d ids=%s: %s",
                        start,
                        end,
                        n,
                        attempt,
                        max_attempts,
                        batch_ids,
                        e,
                        exc_info=True,
                    )
                    if attempt == max_attempts:
                        raise
                    time.sleep(0.5 * attempt)

    def query(
        self,
        query_embedding: np.ndarray,
        n_results: int = TOP_K_RESULTS,
        where: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding.tolist()],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        return self._collection.query(**kwargs)

    def count(self) -> int:
        return self._collection.count()

    def is_populated(self) -> bool:
        return self.count() > 0