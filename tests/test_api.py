"""Structured-search endpoints against the fixture database."""

from fastapi.testclient import TestClient


def test_filter_by_country_returns_only_that_country(client: TestClient) -> None:
    response = client.get("/titles", params={"country": "india"})  # case-insensitive

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 3
    assert all("India" in item["countries"] for item in body["items"])


def test_country_filter_is_exact_not_substring(client: TestClient) -> None:
    # 'Niger' is a substring of 'Nigeria' - a LIKE query would wrongly return it.
    response = client.get("/titles", params={"country": "Niger"})

    assert response.json()["total"] == 0


def test_filters_combine_and_pagination_is_stable(client: TestClient) -> None:
    first = client.get("/titles", params={"type": "Movie", "limit": 2, "offset": 0}).json()
    second = client.get("/titles", params={"type": "Movie", "limit": 2, "offset": 2}).json()

    assert first["total"] == 4
    ids = [t["show_id"] for t in first["items"] + second["items"]]
    assert len(ids) == len(set(ids)) == 4  # no overlap between pages, nothing missing


def test_invalid_query_params_return_400(client: TestClient) -> None:
    assert client.get("/titles", params={"type": "Cartoon"}).status_code == 400
    assert client.get("/titles", params={"limit": 0}).status_code == 400
    assert client.get("/titles", params={"release_year": "abc"}).status_code == 400


def test_get_title_and_404(client: TestClient) -> None:
    found = client.get("/titles/2")
    assert found.status_code == 200
    assert found.json()["countries"] == ["India", "United States"]

    assert client.get("/titles/999").status_code == 404


def test_stats(client: TestClient) -> None:
    body = client.get("/stats").json()

    assert body["total_titles"] == 5
    assert body["count_by_type"] == {"Movie": 4, "TV Show": 1}
    assert body["top_countries"][0] == {"country": "India", "count": 3}
