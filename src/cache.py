from __future__ import annotations

import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from src.config import DEFAULT_SIMILARITY_THRESHOLD


@dataclass
class CacheEntry:
    query: str
    embedding: np.ndarray
    membership: np.ndarray
    dominant_cluster: int
    result: Any
    timestamp: float = field(default_factory=time.time)
    hit_count: int = 0


class SemanticCache:
    def __init__(self, similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD) -> None:
        self.threshold = similarity_threshold
        self._entries: List[CacheEntry] = []
        self._cluster_index: Dict[int, List[int]] = defaultdict(list)
        self._hit_count: int = 0
        self._miss_count: int = 0
        self._lock = threading.RLock()

    # ── Private helpers ────────────────────────────────────────────────────────

    def _select_candidate_indices(
        self,
        query_membership: np.ndarray,
        boundary_threshold: float = 0.20,
    ) -> Set[int]:
        """Return the set of cache entry indices to compare against for a query.

        Includes entries from the dominant cluster and, when the second-best
        cluster membership exceeds *boundary_threshold*, entries from that
        cluster too (to catch boundary queries).
        """
        sorted_clusters = np.argsort(query_membership)[::-1]
        dominant = int(sorted_clusters[0])
        candidate_indices: Set[int] = set(self._cluster_index[dominant])
        if len(sorted_clusters) > 1:
            second = int(sorted_clusters[1])
            if float(query_membership[second]) > boundary_threshold:
                candidate_indices.update(self._cluster_index[second])
        return candidate_indices

    # ── Public API ─────────────────────────────────────────────────────────────

    def lookup(
        self,
        query_embedding: np.ndarray,
        query_membership: np.ndarray,
    ) -> Optional[Tuple[CacheEntry, float]]:
        if not self._entries:
            self._miss_count += 1
            return None

        candidate_indices = self._select_candidate_indices(query_membership)

        if not candidate_indices:
            self._miss_count += 1
            return None

        best_similarity = -1.0
        best_entry: Optional[CacheEntry] = None

        for idx in candidate_indices:
            entry = self._entries[idx]
            # cosine_similarity = dot product (embeddings are L2-normalised)
            sim = float(np.dot(query_embedding, entry.embedding))
            if sim > best_similarity:
                best_similarity = sim
                best_entry = entry

        if best_similarity >= self.threshold:
            assert best_entry is not None
            best_entry.hit_count += 1
            self._hit_count += 1
            return best_entry, best_similarity
        else:
            self._miss_count += 1
            return None

    def store(
        self,
        query: str,
        embedding: np.ndarray,
        membership: np.ndarray,
        result: Any,
    ) -> CacheEntry:
        dominant = int(np.argmax(membership))
        entry = CacheEntry(
            query=query,
            embedding=embedding.copy(),
            membership=membership.copy(),
            dominant_cluster=dominant,
            result=result,
        )
        with self._lock:
            idx = len(self._entries)
            self._entries.append(entry)
            self._cluster_index[dominant].append(idx)
        return entry

    def flush(self) -> None:
        self._entries.clear()
        self._cluster_index.clear()
        self._hit_count = 0
        self._miss_count = 0

    @property
    def stats(self) -> Dict[str, Any]:
        total = self._hit_count + self._miss_count
        return {
            "total_entries": len(self._entries),
            "hit_count": self._hit_count,
            "miss_count": self._miss_count,
            "hit_rate": round(self._hit_count / total, 4) if total > 0 else 0.0,
        }

    @property
    def size(self) -> int:
        """Number of cached entries — O(1), no copy."""
        return len(self._entries)

    @property
    def entries(self) -> List[CacheEntry]:
        return list(self._entries)

    def set_threshold(self, threshold: float) -> None:
        if not (0.0 < threshold <= 1.0):
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        self.threshold = threshold

    def explain_threshold_behaviour(
        self,
        query_embedding: np.ndarray,
        query_membership: np.ndarray,
        thresholds: Optional[List[float]] = None,
    ) -> Dict[float, Optional[str]]:
        if thresholds is None:
            thresholds = [0.70, 0.75, 0.80, 0.82, 0.85, 0.90, 0.95]
        if not self._entries:
            return {t: None for t in thresholds}

        candidate_indices = self._select_candidate_indices(query_membership)

        if not candidate_indices:
            return {t: None for t in thresholds}

        best_sim = -1.0
        best_query = None
        for idx in candidate_indices:
            entry = self._entries[idx]
            sim = float(np.dot(query_embedding, entry.embedding))
            if sim > best_sim:
                best_sim = sim
                best_query = entry.query

        return {t: best_query if best_sim >= t else None for t in thresholds}