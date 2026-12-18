"""Embedding models. The pipeline only depends on the Embedder protocol, so tests can
swap in a tiny fake and never download a model."""

import logging
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 64


class Embedder(Protocol):
    """Anything that maps texts to L2-normalised vectors of shape (len(texts), dim)."""

    model_name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Local, free embeddings via sentence-transformers (runs on CPU)."""

    def __init__(self, model_name: str) -> None:
        # Imported here so the API and tests can start without loading torch.
        from sentence_transformers import SentenceTransformer

        logger.info("loading embedding model %s", model_name)
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return normalised float32 vectors, so a dot product equals cosine similarity."""
        vectors = self._model.encode(
            texts,
            batch_size=EMBED_BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > EMBED_BATCH_SIZE,
        )
        return vectors.astype(np.float32)
