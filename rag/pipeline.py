"""The RAG pipeline: parse question -> filter -> vector search -> LLM -> verify citations."""

import logging
import sqlite3
from dataclasses import dataclass
from functools import reduce

from rag.embedder import Embedder
from rag.index import VectorIndex
from rag.llm import LLMClient
from rag.prompt import NO_MATCH_TOKEN, SYSTEM_PROMPT, build_user_prompt, extract_citations
from rag.query_parser import ParsedQuery, parse_question, remove_terms
from storage import (
    TitleFilters,
    get_ids_with_any,
    get_known_countries,
    get_known_people,
    get_show_ids,
    get_titles_by_ids,
)

logger = logging.getLogger(__name__)

TOP_K = 8  # titles passed to the LLM; enough choice, small enough prompt (~2k tokens)
MIN_FILTERED_CANDIDATES = 3  # fewer than this and the filter was probably too strict
# When the full filter leaves too few titles, drop the softest constraints first.
# Genre keywords are the fuzziest rule, so they go first; then everything.
RELAXATION_ORDER = [(), ("genres",)]
UNVERIFIED_MARKER = "[not in catalogue - unverified]"
NO_ANSWER_MESSAGE = "I couldn't find a title in the catalogue that answers this question."


@dataclass
class Source:
    """A catalogue title the answer is based on."""

    show_id: str
    title: str


@dataclass
class AskResult:
    """What /ask returns: the answer, the titles it cites, and how retrieval was filtered."""

    answer: str
    sources: list[Source]
    filters_applied: dict[str, object]


class RagPipeline:
    """Answers questions grounded in the catalogue. Dependencies are injected for testing."""

    def __init__(self, index: VectorIndex, embedder: Embedder, llm: LLMClient) -> None:
        if index.model_name != embedder.model_name:
            raise ValueError(
                f"index was built with {index.model_name} but the embedder is "
                f"{embedder.model_name}; rebuild with `python -m rag.build_index`"
            )
        self._index = index
        self._embedder = embedder
        self._llm = llm
        # Vocabulary for the query parser, loaded on first use and then cached:
        # the catalogue does not change while the API runs.
        self._countries: list[str] | None = None
        self._people: dict[str, str] | None = None

    def ask(self, conn: sqlite3.Connection, question: str) -> AskResult:
        """Retrieve relevant titles, ask the LLM, and keep only citations we actually sent it."""
        titles, filters_applied = self.retrieve(conn, question)
        if not titles:
            return AskResult(NO_ANSWER_MESSAGE, [], filters_applied)
        answer = self._llm.complete(SYSTEM_PROMPT, build_user_prompt(question, titles)).strip()
        return self._verify(answer, titles, filters_applied)

    def retrieve(self, conn: sqlite3.Connection, question: str) -> tuple[list[dict], dict]:
        """Top-K titles for the question, plus the filters that were actually used."""
        parsed = self._parse(conn, question)
        allowed_ids, filters_applied = self._candidate_ids(conn, parsed)
        query_vector = self._embedder.embed([semantic_query(question, parsed, filters_applied)])[0]
        hits = self._index.search(query_vector, TOP_K, allowed_ids)
        return get_titles_by_ids(conn, [hit.show_id for hit in hits]), filters_applied

    def _parse(self, conn: sqlite3.Connection, question: str) -> ParsedQuery:
        """Run the rule-based parser with the cached catalogue vocabulary."""
        if self._countries is None or self._people is None:
            self._countries = get_known_countries(conn)
            self._people = get_known_people(conn)
        return parse_question(question, self._countries, self._people)

    @staticmethod
    def _constraint_sets(conn: sqlite3.Connection, parsed: ParsedQuery) -> dict[str, tuple]:
        """Each detected constraint -> (value to report, set of show_ids satisfying it)."""
        sets: dict[str, tuple] = {}
        if parsed.people:  # every named person must be in the title
            ids = [
                get_ids_with_any(conn, "title_cast", [p])
                | get_ids_with_any(conn, "title_directors", [p])
                for p in parsed.people
            ]
            sets["people"] = (parsed.people, reduce(set.intersection, ids))
        if parsed.countries:  # any of the named countries
            sets["countries"] = (
                parsed.countries,
                get_ids_with_any(conn, "title_countries", parsed.countries),
            )
        if parsed.type:
            sets["type"] = (parsed.type, get_show_ids(conn, TitleFilters(type=parsed.type)))
        if parsed.genre_groups:  # every keyword, any genre within a keyword
            ids = [get_ids_with_any(conn, "title_genres", g) for g in parsed.genre_groups]
            sets["genres"] = (parsed.genre_groups, reduce(set.intersection, ids))
        return sets

    def _candidate_ids(
        self, conn: sqlite3.Connection, parsed: ParsedQuery
    ) -> tuple[set[str] | None, dict[str, object]]:
        """show_ids satisfying the constraints (None = whole catalogue) and what was applied.

        If the full filter is too strict, constraints are relaxed in RELAXATION_ORDER.
        """
        sets = self._constraint_sets(conn, parsed)
        for dropped in RELAXATION_ORDER:
            active = {name: c for name, c in sets.items() if name not in dropped}
            if not active:
                break
            candidates = reduce(set.intersection, (ids for _, ids in active.values()))
            if len(candidates) >= MIN_FILTERED_CANDIDATES:
                return candidates, {name: value for name, (value, _) in active.items()}
            logger.info("filters %s matched %d titles; relaxing", list(active), len(candidates))
        return None, {}

    @staticmethod
    def _verify(answer: str, titles: list[dict], filters_applied: dict) -> AskResult:
        """Drop citations to titles we never retrieved; with no valid citation, refuse."""
        retrieved = {t["show_id"]: t["title"] for t in titles}
        cited = extract_citations(answer)
        hallucinated = [c for c in cited if c not in retrieved]
        if hallucinated:
            logger.warning("LLM cited ids it was not given: %s", hallucinated)
            for show_id in hallucinated:  # keep the text, but make the bad claim visible
                answer = answer.replace(f"[{show_id}]", UNVERIFIED_MARKER)
        sources = [Source(c, retrieved[c]) for c in cited if c in retrieved]
        if not sources or answer == NO_MATCH_TOKEN:
            return AskResult(NO_ANSWER_MESSAGE, [], filters_applied)
        return AskResult(answer, sources, filters_applied)


def semantic_query(question: str, parsed: ParsedQuery, filters_applied: dict) -> str:
    """The part of the question left for embeddings once hard filters handle the rest.

    Falls back to the full question if stripping would leave nothing to embed.
    """
    terms: list[str] = []
    if "countries" in filters_applied:
        terms += parsed.country_terms
    if "people" in filters_applied:
        terms += parsed.people
    return remove_terms(question, terms) or question
