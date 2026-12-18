"""Embed every title in the database and save the vector index.

Run after ingest.py:  python -m rag.build_index
"""

import logging
import time
from contextlib import closing

import config
from rag.documents import build_embedding_text
from rag.embedder import SentenceTransformerEmbedder
from rag.index import VectorIndex
from storage import connect, get_all_titles

logger = logging.getLogger(__name__)


def build_index() -> VectorIndex:
    """Load titles, embed their documents, and return the index (not yet saved)."""
    # closing(): sqlite3's own context manager only commits, it does not close.
    with closing(connect(config.DB_PATH)) as conn:
        titles = get_all_titles(conn)
    documents = [build_embedding_text(t) for t in titles]
    embedder = SentenceTransformerEmbedder(config.EMBEDDING_MODEL)

    started = time.perf_counter()
    vectors = embedder.embed(documents)
    logger.info("embedded %d titles in %.1fs", len(documents), time.perf_counter() - started)
    return VectorIndex([t["show_id"] for t in titles], vectors, embedder.model_name)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    index = build_index()
    index.save(config.INDEX_DIR)
    logger.info("saved %d vectors to %s", len(index.show_ids), config.INDEX_DIR)
