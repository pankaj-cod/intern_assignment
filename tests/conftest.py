"""Shared fixtures: a tiny CSV ingested into a temporary database, and fake RAG parts.

Nothing here downloads a model or calls a real LLM, so the suite runs offline in seconds.
"""

import csv
import hashlib
import re
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import ingest
from api.main import create_app
from rag.documents import build_embedding_text
from rag.index import VectorIndex
from rag.pipeline import RagPipeline
from storage import connect, get_all_titles

FAKE_DIM = 256

# Deliberately messy rows: whitespace, a trailing comma, a duplicate, a row with no title.
FIXTURE_ROWS = [
    [
        "1",
        "Movie",
        "Desi Comedy",
        "Dir A",
        "Actress One, Actor Two",
        "India",
        " January 1, 2019",
        "2018",
        "TV-14",
        "120 min",
        "Comedies, International Movies",
        "A fearless woman runs a chaotic family business in Mumbai.",
    ],
    [
        "2",
        "Movie",
        "Mumbai Thriller",
        "Dir B",
        "Actor Three",
        "India, United States",
        "March 5, 2019",
        "2017",
        "TV-MA",
        "110 min",
        "Thrillers",
        "A cop hunts a killer across Mumbai.",
    ],
    [
        "3",
        "TV Show",
        "London Laughs",
        "",
        "Actor Four",
        "United Kingdom,",
        "June 1, 2018",
        "2018",
        "TV-PG",
        "2 Seasons",
        "British TV Shows, TV Comedies",
        "Flatmates in London get into absurd trouble.",
    ],
    [
        "4",
        "Movie",
        "Nigeria Nights",
        "Dir C",
        "",
        "Nigeria",
        "",
        "2019",
        "UR",
        "95 min",
        "Dramas",
        "Two sisters in Lagos chase a music career.",
    ],
    [
        "5",
        "Movie",
        "",
        "Dir D",
        "Actor Five",
        "India",
        "May 1, 2019",
        "2019",
        "TV-14",
        "100 min",
        "Dramas",
        "A row with no title.",
    ],
    [
        "6",
        "Movie",
        "Mumbai Thriller",
        "Dir B",
        "Actor Three",
        "India, United States",
        "March 5, 2019",
        "2017",
        "TV-MA",
        "110 min",
        "Thrillers",
        "A cop hunts a killer across Mumbai.",
    ],
    [
        "7",
        "Movie",
        "Bollywood Romance",
        "Dir E",
        "Actress Six",
        "India",
        "July 1, 2019",
        "2016",
        "TV-14",
        "140 min",
        "Romantic Movies, International Movies",
        "Two strangers fall in love on a train to Delhi.",
    ],
]


class FakeEmbedder:
    """Hashes words into a fixed-size bag-of-words vector. Deterministic and instant."""

    model_name = "fake-bow"

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), FAKE_DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % FAKE_DIM
                vectors[row, bucket] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-9)


class FakeLLM:
    """Returns a scripted answer; by default cites the first title in the prompt."""

    def __init__(self, reply: str | None = None) -> None:
        self.reply = reply
        self.last_user_prompt = ""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.last_user_prompt = user_prompt
        if self.reply is not None:
            return self.reply
        first_id = re.search(r"^\[(\d+)\]", user_prompt, re.MULTILINE).group(1)
        return f"Try this one [{first_id}]."


@pytest.fixture
def csv_path(tmp_path: Path) -> Path:
    path = tmp_path / "titles.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(ingest.REQUIRED_COLUMNS)
        writer.writerows(FIXTURE_ROWS)
    return path


@pytest.fixture
def db_path(tmp_path: Path, csv_path: Path) -> Path:
    path = tmp_path / "test.db"
    ingest.run(csv_path, path)
    return path


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def pipeline(db_path: Path, fake_llm: FakeLLM) -> RagPipeline:
    embedder = FakeEmbedder()
    conn = connect(db_path)
    titles = get_all_titles(conn)
    conn.close()
    vectors = embedder.embed([build_embedding_text(t) for t in titles])
    index = VectorIndex([t["show_id"] for t in titles], vectors, embedder.model_name)
    return RagPipeline(index, embedder, fake_llm)


@pytest.fixture
def client(db_path: Path, pipeline: RagPipeline) -> TestClient:
    app = create_app(db_path, pipeline=pipeline, load_pipeline=False)
    with TestClient(app) as test_client:  # `with` runs the lifespan (startup checks)
        yield test_client
