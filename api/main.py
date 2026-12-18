"""FastAPI app: structured search over the catalogue plus RAG question answering.

Run:  uvicorn api.main:app --reload
"""

import logging
import sqlite3
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import config
from api.schemas import AskRequest, AskResponse, Health, Stats, Title, TitlePage, TitleType
from rag.llm import LLMError
from rag.pipeline import RagPipeline
from storage import TitleFilters, connect, get_stats, get_title, list_titles

logger = logging.getLogger(__name__)

DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100
TOP_N = 10  # countries and genres shown in /stats
STATIC_DIR = Path(__file__).parent / "static"
MIN_YEAR = 1900
MAX_YEAR = 2100


def load_default_pipeline() -> RagPipeline | None:
    """Build the real pipeline from config; None (with a log line) if it can't be built yet."""
    if not config.LLM_API_KEY:
        logger.warning("LLM_API_KEY is not set; /ask will return 503")
        return None
    if not config.INDEX_DIR.exists():
        logger.warning("no index at %s; run `python -m rag.build_index`", config.INDEX_DIR)
        return None
    # Imported lazily: sentence-transformers pulls in torch, which is slow to import.
    from rag.embedder import SentenceTransformerEmbedder
    from rag.index import VectorIndex
    from rag.llm import OpenAICompatibleClient

    llm = OpenAICompatibleClient(
        config.LLM_BASE_URL, config.LLM_API_KEY, config.LLM_MODEL, config.LLM_TIMEOUT_SECONDS
    )
    index = VectorIndex.load(config.INDEX_DIR)
    return RagPipeline(index, SentenceTransformerEmbedder(index.model_name), llm)


def create_app(
    db_path: Path, pipeline: RagPipeline | None = None, load_pipeline: bool = True
) -> FastAPI:
    """Build the app. Tests pass their own db_path and a pipeline with fake dependencies."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        connect(db_path).close()  # fail at startup, not on the first request, if the DB is missing
        if app.state.pipeline is None and load_pipeline:
            app.state.pipeline = load_default_pipeline()
        yield

    app = FastAPI(title="Netflix Catalogue Q&A", lifespan=lifespan)
    app.state.db_path = db_path
    app.state.pipeline = pipeline

    @app.exception_handler(RequestValidationError)
    async def bad_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        """Return 400 (not FastAPI's default 422) for invalid input, as the brief asks."""
        return JSONResponse(status_code=400, content={"detail": jsonable_errors(exc)})

    register_routes(app)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def jsonable_errors(exc: RequestValidationError) -> list[dict]:
    """Keep only the parts of pydantic errors that are safe and useful to return."""
    return [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]


def get_db(request: Request) -> Iterator[sqlite3.Connection]:
    """One read-only connection per request, always closed afterwards."""
    conn = connect(request.app.state.db_path)
    try:
        yield conn
    finally:
        conn.close()


Db = Annotated[sqlite3.Connection, Depends(get_db)]


def register_routes(app: FastAPI) -> None:
    """Attach every endpoint to the app."""

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        """The dashboard page; it only calls the JSON endpoints below, like any other client."""
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health", response_model=Health)
    def health(request: Request) -> Health:
        """Liveness check, and whether /ask is configured (used by the dashboard header)."""
        return Health(status="ok", qa_enabled=request.app.state.pipeline is not None)

    @app.get("/titles", response_model=TitlePage)
    def titles(
        db: Db,
        country: Annotated[str | None, Query(min_length=1, max_length=100)] = None,
        release_year: Annotated[int | None, Query(ge=MIN_YEAR, le=MAX_YEAR)] = None,
        title_type: Annotated[TitleType | None, Query(alias="type")] = None,
        rating: Annotated[str | None, Query(min_length=1, max_length=20)] = None,
        limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = DEFAULT_PAGE_SIZE,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict:
        """List titles matching all given filters, newest first, paginated with limit/offset."""
        filters = TitleFilters(
            country=country,
            release_year=release_year,
            type=title_type.value if title_type else None,
            rating=rating,
        )
        total, items = list_titles(db, filters, limit, offset)
        return {"total": total, "limit": limit, "offset": offset, "items": items}

    @app.get("/titles/{show_id}", response_model=Title)
    def title(db: Db, show_id: str) -> dict:
        """One title by id, or 404."""
        found = get_title(db, show_id)
        if found is None:
            raise HTTPException(status_code=404, detail=f"title {show_id} not found")
        return found

    @app.get("/stats", response_model=Stats)
    def stats(db: Db) -> dict:
        """Totals, counts per type/rating/year added, and the top 10 countries and genres."""
        return get_stats(db, TOP_N)

    @app.post("/ask", response_model=AskResponse)
    def ask(db: Db, body: AskRequest, request: Request) -> AskResponse:
        """Answer a natural-language question using only catalogue titles, with sources."""
        pipeline: RagPipeline | None = request.app.state.pipeline
        if pipeline is None:
            raise HTTPException(
                status_code=503,
                detail="Q&A is not configured: set LLM_API_KEY and run `python -m rag.build_index`",
            )
        try:
            result = pipeline.ask(db, body.question)
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return AskResponse(
            answer=result.answer,
            sources=[{"show_id": s.show_id, "title": s.title} for s in result.sources],
            filters_applied=result.filters_applied,
        )


logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
app = create_app(config.DB_PATH)
