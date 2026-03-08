import logging
import threading
from typing import List, Union

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_DIM, EMBEDDING_MODEL

logger = logging.getLogger(__name__)


class Embedder:
    _instance: "Embedder | None" = None
    _lock: threading.Lock = threading.Lock()

    def __init__(self) -> None:
        logger.info("Loading embedding model: %s ...", EMBEDDING_MODEL)
        self.model = SentenceTransformer(EMBEDDING_MODEL)

        actual_dim = self.model.get_sentence_embedding_dimension()
        if actual_dim != EMBEDDING_DIM:
            logger.warning(
                "Model output dimension %d does not match EMBEDDING_DIM=%d — "
                "using actual model dimension.",
                actual_dim, EMBEDDING_DIM,
            )
        self.dim = actual_dim
        logger.info("Model ready. Output dim: %d", self.dim)

    @classmethod
    def get_instance(cls) -> "Embedder":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:  # double-checked locking
                    cls._instance = cls()
        return cls._instance

    def embed(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 256,
        show_progress: bool = False,
    ) -> np.ndarray:
        single = isinstance(texts, str)
        if single:
            texts = [texts]

        embeddings: np.ndarray = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,  # L2-norm: cosine_sim == dot product
            convert_to_numpy=True,
        )

        return embeddings[0] if single else embeddings

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed(query)
