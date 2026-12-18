"""A brute-force vector index: a numpy matrix plus the show_id of each row.

For ~6k titles x 384 dims (~9 MB) a full scan is a single matrix-vector product and takes
about a millisecond, so FAISS/Chroma would add a dependency without a real benefit.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VECTORS_FILE = "vectors.npy"
META_FILE = "meta.json"


@dataclass
class SearchHit:
    """One retrieved title and its cosine similarity to the query."""

    show_id: str
    score: float


class VectorIndex:
    """Holds normalised vectors; search is cosine similarity via a dot product."""

    def __init__(self, show_ids: list[str], vectors: np.ndarray, model_name: str) -> None:
        if len(show_ids) != vectors.shape[0]:
            raise ValueError("show_ids and vectors must have the same length")
        self.show_ids = show_ids
        self.vectors = vectors
        self.model_name = model_name
        self._row_of = {show_id: row for row, show_id in enumerate(show_ids)}

    def search(
        self, query_vector: np.ndarray, top_k: int, allowed_ids: set[str] | None = None
    ) -> list[SearchHit]:
        """Return the top_k most similar titles, optionally only among allowed_ids."""
        if allowed_ids is None:
            rows = np.arange(len(self.show_ids))
        else:
            rows = np.array([self._row_of[i] for i in allowed_ids if i in self._row_of], dtype=int)
        if rows.size == 0:
            return []
        scores = self.vectors[rows] @ query_vector
        k = min(top_k, rows.size)
        # argpartition finds the top k in O(n); we then sort only those k.
        best = np.argpartition(-scores, k - 1)[:k]
        best = best[np.argsort(-scores[best])]
        return [SearchHit(self.show_ids[rows[i]], float(scores[i])) for i in best]

    def save(self, directory: Path) -> None:
        """Write vectors as .npy and ids/model name as JSON."""
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / VECTORS_FILE, self.vectors)
        meta = {"model_name": self.model_name, "show_ids": self.show_ids}
        (directory / META_FILE).write_text(json.dumps(meta))

    @classmethod
    def load(cls, directory: Path) -> "VectorIndex":
        """Load an index written by save()."""
        meta = json.loads((directory / META_FILE).read_text())
        vectors = np.load(directory / VECTORS_FILE)
        return cls(meta["show_ids"], vectors, meta["model_name"])
