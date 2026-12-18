"""Read-only queries against the SQLite catalogue, shared by the API and the RAG code."""

import sqlite3
from dataclasses import dataclass
from pathlib import Path

# child table -> (value column, field name on Title)
CHILD_TABLES = {
    "title_directors": ("name", "directors"),
    "title_cast": ("name", "cast"),
    "title_countries": ("country", "countries"),
    "title_genres": ("genre", "genres"),
}
TITLE_ORDER_BY = "t.release_year DESC, t.title, t.show_id"


@dataclass
class TitleFilters:
    """Optional filters for listing titles; None means 'don't filter on this'."""

    country: str | None = None
    release_year: int | None = None
    type: str | None = None
    rating: str | None = None


def connect(db_path: Path) -> sqlite3.Connection:
    """Open the database read-only. Fails loudly if ingest.py has not been run yet.

    check_same_thread=False because FastAPI may create the connection in one worker thread
    and use it in another; each request still gets its own connection.
    """
    if not db_path.exists():
        raise FileNotFoundError(f"{db_path} not found - run `python ingest.py` first")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _where_clause(filters: TitleFilters) -> tuple[str, list[object]]:
    """Build a parameterised WHERE clause (never string-format user input into SQL)."""
    conditions: list[str] = []
    params: list[object] = []
    if filters.country is not None:
        # Exact match against the normalised country table. A LIKE '%Niger%' on the raw
        # comma-separated string would also match 'Nigeria'; this cannot.
        conditions.append(
            "EXISTS (SELECT 1 FROM title_countries c "
            "WHERE c.show_id = t.show_id AND c.country = ? COLLATE NOCASE)"
        )
        params.append(filters.country)
    if filters.release_year is not None:
        conditions.append("t.release_year = ?")
        params.append(filters.release_year)
    if filters.type is not None:
        conditions.append("t.type = ?")
        params.append(filters.type)
    if filters.rating is not None:
        conditions.append("t.rating = ? COLLATE NOCASE")
        params.append(filters.rating)
    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    return where, params


def _attach_children(conn: sqlite3.Connection, rows: list[sqlite3.Row]) -> list[dict]:
    """Turn title rows into dicts with their list fields, using one query per child table."""
    titles = {row["show_id"]: dict(row) for row in rows}
    for title in titles.values():
        for _, field_name in CHILD_TABLES.values():
            title[field_name] = []
    if not titles:
        return []
    placeholders = ",".join("?" * len(titles))
    for table, (value_column, field_name) in CHILD_TABLES.items():
        child_rows = conn.execute(
            f"SELECT show_id, {value_column} AS value FROM {table} "
            f"WHERE show_id IN ({placeholders}) ORDER BY show_id, position",
            list(titles),
        )
        for child in child_rows:
            titles[child["show_id"]][field_name].append(child["value"])
    return list(titles.values())


def list_titles(
    conn: sqlite3.Connection, filters: TitleFilters, limit: int, offset: int
) -> tuple[int, list[dict]]:
    """Return (total matching count, one page of titles) in a stable order."""
    where, params = _where_clause(filters)
    total = conn.execute(f"SELECT COUNT(*) FROM titles t {where}", params).fetchone()[0]
    rows = conn.execute(
        f"SELECT t.* FROM titles t {where} ORDER BY {TITLE_ORDER_BY} LIMIT ? OFFSET ?",
        [*params, limit, offset],
    ).fetchall()
    return total, _attach_children(conn, rows)


def get_titles_by_ids(conn: sqlite3.Connection, show_ids: list[str]) -> list[dict]:
    """Fetch full titles for the given ids, returned in the same order as show_ids."""
    if not show_ids:
        return []
    placeholders = ",".join("?" * len(show_ids))
    rows = conn.execute(
        f"SELECT * FROM titles WHERE show_id IN ({placeholders})", show_ids
    ).fetchall()
    by_id = {t["show_id"]: t for t in _attach_children(conn, rows)}
    return [by_id[i] for i in show_ids if i in by_id]


def get_title(conn: sqlite3.Connection, show_id: str) -> dict | None:
    """Fetch one title, or None if the id does not exist."""
    found = get_titles_by_ids(conn, [show_id])
    return found[0] if found else None


def get_all_titles(conn: sqlite3.Connection) -> list[dict]:
    """Every title with its list fields - used to build the embedding index."""
    rows = conn.execute("SELECT * FROM titles ORDER BY show_id").fetchall()
    return _attach_children(conn, rows)


def get_show_ids(conn: sqlite3.Connection, filters: TitleFilters) -> set[str]:
    """All show_ids matching the filters - used to restrict vector search."""
    where, params = _where_clause(filters)
    return {row[0] for row in conn.execute(f"SELECT t.show_id FROM titles t {where}", params)}


def get_known_countries(conn: sqlite3.Connection) -> list[str]:
    """Distinct country names present in the catalogue."""
    return [row[0] for row in conn.execute("SELECT DISTINCT country FROM title_countries")]


def get_stats(conn: sqlite3.Connection, top_countries: int) -> dict:
    """Total titles, counts per type, and the top-N countries by number of titles."""
    total = conn.execute("SELECT COUNT(*) FROM titles").fetchone()[0]
    by_type = {
        row["type"]: row["n"]
        for row in conn.execute("SELECT type, COUNT(*) AS n FROM titles GROUP BY type")
    }
    countries = [
        {"country": row["country"], "count": row["n"]}
        for row in conn.execute(
            "SELECT country, COUNT(*) AS n FROM title_countries "
            "GROUP BY country ORDER BY n DESC, country LIMIT ?",
            (top_countries,),
        )
    ]
    return {"total_titles": total, "count_by_type": by_type, "top_countries": countries}


def get_known_people(conn: sqlite3.Connection) -> dict[str, str]:
    """Every cast member and director, keyed by lowercased name for case-insensitive lookup."""
    rows = conn.execute("SELECT name FROM title_cast UNION SELECT name FROM title_directors")
    return {row[0].lower(): row[0] for row in rows}


def get_ids_with_any(conn: sqlite3.Connection, table: str, values: list[str]) -> set[str]:
    """show_ids linked to any of the values in a child table (e.g. any of several genres).

    `table` comes from our own code (CHILD_TABLES), never from user input, so it is safe to
    put in the SQL string; the values are still passed as parameters.
    """
    if table not in CHILD_TABLES:
        raise ValueError(f"unknown child table {table}")
    value_column = CHILD_TABLES[table][0]
    placeholders = ",".join("?" * len(values))
    rows = conn.execute(
        f"SELECT DISTINCT show_id FROM {table} WHERE {value_column} IN ({placeholders})", values
    )
    return {row[0] for row in rows}
