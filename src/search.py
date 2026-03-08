from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np

from src.cache import SemanticCache
from src.clustering import ClusteringPipeline
from src.config import TOP_K_RESULTS
from src.embedder import Embedder
from src.vector_store import VectorStore

logger = logging.getLogger(__name__)


def _format_result(chroma_response: Dict[str, Any], query: str) -> Dict[str, Any]:
    empty_result = {
        "query": query,
        "top_results": [],
        "result_count": 0,
    }

    if not isinstance(chroma_response, dict):
        return empty_result

    documents_outer = chroma_response.get("documents", [])
    metadatas_outer = chroma_response.get("metadatas", [])
    distances_outer = chroma_response.get("distances", [])

    if not (
        isinstance(documents_outer, list)
        and isinstance(metadatas_outer, list)
        and isinstance(distances_outer, list)
        and documents_outer
        and metadatas_outer
        and distances_outer
    ):
        return empty_result

    documents = documents_outer[0] if isinstance(documents_outer[0], list) else []
    metadatas = metadatas_outer[0] if isinstance(metadatas_outer[0], list) else []
    distances = distances_outer[0] if isinstance(distances_outer[0], list) else []

    if not (
        isinstance(documents, list)
        and isinstance(metadatas, list)
        and isinstance(distances, list)
        and len(documents) == len(metadatas) == len(distances)
        and len(documents) > 0
    ):
        return empty_result

    hits = []
    for doc, meta, dist in zip(documents, metadatas, distances):
        similarity = round(1.0 - float(dist), 4) if isinstance(dist, (int, float)) else None
        category = meta.get("category", "unknown") if isinstance(meta, dict) else "unknown"
        text = doc[:600] if isinstance(doc, str) else ""
        hits.append({
            "text": text,
            "category": category,
            "cosine_similarity": similarity,
        })

    return {
        "query": query,
        "top_results": hits,
        "result_count": len(hits),
    }


class SearchService:
    def __init__(self) -> None:
        self.embedder = Embedder.get_instance()
        self.vector_store = VectorStore()
        self.clustering = ClusteringPipeline.load()
        self.cache = SemanticCache()

        doc_count = self.vector_store.count()
        if doc_count == 0:
            raise RuntimeError(
                "Vector store is empty. Run python -m scripts.ingest first."
            )
        logger.info("SearchService ready — %d documents indexed.", doc_count)

    def query(self, query_text: str) -> Dict[str, Any]:
        query_emb: np.ndarray = self.embedder.embed_query(query_text)
        query_membership: np.ndarray = self.clustering.transform(
            query_emb.reshape(1, -1)
        )[0]
        dominant_cluster: int = ClusteringPipeline.dominant_cluster(query_membership)

        cache_result = self.cache.lookup(query_emb, query_membership)
        if cache_result is not None:
            entry, sim_score = cache_result
            return {
                "query": query_text,
                "cache_hit": True,
                "matched_query": entry.query,
                "similarity_score": round(float(sim_score), 4),
                "result": entry.result,
                "dominant_cluster": dominant_cluster,
            }

        raw_response = self.vector_store.query(query_emb, n_results=TOP_K_RESULTS)
        result = _format_result(raw_response, query_text)
        self.cache.store(
            query=query_text,
            embedding=query_emb,
            membership=query_membership,
            result=result,
        )

        return {
            "query": query_text,
            "cache_hit": False,
            "matched_query": None,
            "similarity_score": None,
            "result": result,
            "dominant_cluster": dominant_cluster,
        }

    def explain_threshold(self, query_text: str) -> Dict[str, Any]:
        query_emb = self.embedder.embed_query(query_text)
        query_membership = self.clustering.transform(query_emb.reshape(1, -1))[0]
        return self.cache.explain_threshold_behaviour(query_emb, query_membership)
