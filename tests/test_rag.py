"""RAG invariants: answers are grounded, cited ids are real, filters are applied."""

from fastapi.testclient import TestClient

from rag.pipeline import NO_ANSWER_MESSAGE, UNVERIFIED_MARKER
from rag.query_parser import parse_question
from tests.conftest import FakeLLM


def test_ask_returns_sources_that_were_retrieved(client: TestClient, fake_llm: FakeLLM) -> None:
    response = client.post("/ask", json={"question": "a comedy about a family business"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] != NO_ANSWER_MESSAGE
    assert len(body["sources"]) >= 1
    for source in body["sources"]:
        assert f"[{source['show_id']}]" in fake_llm.last_user_prompt


def test_mixed_citations_keep_only_real_sources(client: TestClient, fake_llm: FakeLLM) -> None:
    fake_llm.reply = "Watch Desi Comedy [1], or Sholay [99999999]."

    body = client.post("/ask", json={"question": "indian comedy"}).json()

    assert body["sources"] == [{"show_id": "1", "title": "Desi Comedy"}]
    assert "[99999999]" not in body["answer"]
    assert UNVERIFIED_MARKER in body["answer"]


def test_hallucinated_citations_are_dropped(client: TestClient, fake_llm: FakeLLM) -> None:
    fake_llm.reply = "You should watch Sholay [99999999]."  # id the LLM was never given

    body = client.post("/ask", json={"question": "classic indian action movie"}).json()

    assert body["sources"] == []
    assert body["answer"] == NO_ANSWER_MESSAGE


def test_country_and_type_in_question_filter_retrieval(
    client: TestClient, fake_llm: FakeLLM
) -> None:
    body = client.post("/ask", json={"question": "Suggest an Indian movie"}).json()

    assert body["filters_applied"] == {"countries": ["India"], "type": "Movie"}
    assert "London Laughs" not in fake_llm.last_user_prompt
    assert "Nigeria Nights" not in fake_llm.last_user_prompt


def test_blank_question_is_rejected(client: TestClient) -> None:
    assert client.post("/ask", json={"question": "   "}).status_code == 400
    assert client.post("/ask", json={}).status_code == 400


def test_parse_question_extracts_constraints() -> None:
    countries = ["India", "South Korea", "United Kingdom"]
    people = {"shah rukh khan": "Shah Rukh Khan", "common": "Common"}

    parsed = parse_question("any funny korean series with Shah Rukh Khan?", countries, people)
    assert parsed.countries == ["South Korea"]
    assert parsed.type == "TV Show"
    assert parsed.genre_groups == [["Comedies", "TV Comedies"]]
    assert parsed.people == ["Shah Rukh Khan"]

    # Both types mentioned -> no type filter; one-word names like 'Common' are never matched.
    vague = parse_question("common movies or shows from the United Kingdom", countries, people)
    assert vague.countries == ["United Kingdom"]
    assert vague.type is None
    assert vague.people == []


def test_filters_relax_when_too_strict(client: TestClient) -> None:
    # Only one Indian romance exists in the fixture: below MIN_FILTERED_CANDIDATES, so the
    # genre constraint is dropped but the country constraint is kept.
    body = client.post("/ask", json={"question": "an Indian romance"}).json()

    assert body["filters_applied"] == {"countries": ["India"]}
