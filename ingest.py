"""Load the raw Netflix CSV, clean it, and write it into a normalised SQLite database.

Run from the project root:  python ingest.py
"""

import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

import config

REQUIRED_COLUMNS = [
    "show_id",
    "type",
    "title",
    "director",
    "cast",
    "country",
    "date_added",
    "release_year",
    "rating",
    "duration",
    "listed_in",
    "description",
]
VALID_TYPES = {"Movie", "TV Show"}
MIN_RELEASE_YEAR = 1900
MAX_RELEASE_YEAR = date.today().year
DATE_ADDED_FORMAT = "%B %d, %Y"  # e.g. "September 9, 2019"
DURATION_PATTERN = re.compile(r"^(\d+)\s*(min|Seasons?)$")
# "UR" (unrated) and "NR" (not rated) mean the same thing; keep one spelling.
RATING_ALIASES = {"UR": "NR"}
# CSV column -> (table name, column name inside that table)
MULTI_VALUE_COLUMNS = {
    "director": ("title_directors", "name"),
    "cast": ("title_cast", "name"),
    "country": ("title_countries", "country"),
    "listed_in": ("title_genres", "genre"),
}
TITLE_COLUMNS = [
    "show_id",
    "type",
    "title",
    "date_added",
    "release_year",
    "rating",
    "duration_value",
    "duration_unit",
    "description",
]

SCHEMA_SQL = """
DROP TABLE IF EXISTS title_directors;
DROP TABLE IF EXISTS title_cast;
DROP TABLE IF EXISTS title_countries;
DROP TABLE IF EXISTS title_genres;
DROP TABLE IF EXISTS titles;

CREATE TABLE titles (
    show_id        TEXT PRIMARY KEY,
    type           TEXT NOT NULL CHECK (type IN ('Movie', 'TV Show')),
    title          TEXT NOT NULL,
    date_added     TEXT,            -- ISO 8601 date, NULL when unknown
    release_year   INTEGER NOT NULL,
    rating         TEXT,            -- NULL when missing in the source
    duration_value INTEGER,
    duration_unit  TEXT CHECK (duration_unit IN ('min', 'season')),
    description    TEXT
);
CREATE TABLE title_directors (
    show_id TEXT NOT NULL REFERENCES titles(show_id),
    name TEXT NOT NULL, position INTEGER NOT NULL
);
CREATE TABLE title_cast (
    show_id TEXT NOT NULL REFERENCES titles(show_id),
    name TEXT NOT NULL, position INTEGER NOT NULL
);
CREATE TABLE title_countries (
    show_id TEXT NOT NULL REFERENCES titles(show_id),
    country TEXT NOT NULL, position INTEGER NOT NULL
);
CREATE TABLE title_genres (
    show_id TEXT NOT NULL REFERENCES titles(show_id),
    genre TEXT NOT NULL, position INTEGER NOT NULL
);

CREATE INDEX idx_titles_type ON titles(type);
CREATE INDEX idx_titles_release_year ON titles(release_year);
CREATE INDEX idx_titles_rating ON titles(rating);
CREATE INDEX idx_countries_country ON title_countries(country COLLATE NOCASE, show_id);
CREATE INDEX idx_countries_show ON title_countries(show_id);
CREATE INDEX idx_genres_show ON title_genres(show_id);
CREATE INDEX idx_cast_show ON title_cast(show_id);
CREATE INDEX idx_directors_show ON title_directors(show_id);
"""


@dataclass
class IngestReport:
    """Counts of what happened during ingestion, printed at the end."""

    rows_read: int = 0
    dropped: Counter = field(default_factory=Counter)
    fixed: Counter = field(default_factory=Counter)
    anomalies: list[str] = field(default_factory=list)
    rows_written: int = 0


def load_csv(path: Path) -> pd.DataFrame:
    """Read the CSV with every column as a string so nothing is silently coerced."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    return df[REQUIRED_COLUMNS]


def normalise_whitespace(df: pd.DataFrame, report: IngestReport) -> pd.DataFrame:
    """Replace non-breaking spaces, collapse runs of spaces, strip ends; '' becomes None."""
    df = df.copy()
    for column in df.columns:
        original = df[column]
        cleaned = (
            original.str.replace("\xa0", " ", regex=False)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )
        changed = int((cleaned != original).sum())
        if changed:
            report.fixed[f"whitespace in {column}"] += changed
        df[column] = cleaned.where(cleaned != "", None)
    return df


def drop_invalid_rows(df: pd.DataFrame, report: IngestReport) -> pd.DataFrame:
    """Drop rows we cannot use at all: no id, no title, unknown type, bad year, repeated id."""
    years = pd.to_numeric(df["release_year"], errors="coerce")
    rules = {
        "missing show_id": df["show_id"].isna(),
        "missing title": df["title"].isna(),
        "unknown type": ~df["type"].isin(VALID_TYPES),
        "invalid release_year": years.isna()
        | (years < MIN_RELEASE_YEAR)
        | (years > MAX_RELEASE_YEAR),
    }
    keep = pd.Series(True, index=df.index)
    for reason, bad in rules.items():
        newly_bad = bad & keep  # count each row under its first failing rule only
        report.dropped[reason] += int(newly_bad.sum())
        keep &= ~bad
    df = df[keep].copy()

    repeated_id = df["show_id"].duplicated(keep="first")
    report.dropped["duplicate show_id"] += int(repeated_id.sum())
    df = df[~repeated_id].copy()
    df["release_year"] = df["release_year"].astype(int)
    return df


def drop_content_duplicates(df: pd.DataFrame, report: IngestReport) -> pd.DataFrame:
    """Drop rows identical in every column except show_id (the same title listed twice)."""
    content_columns = [c for c in df.columns if c != "show_id"]
    duplicated = df.duplicated(subset=content_columns, keep="first")
    for _, row in df[duplicated].iterrows():
        report.anomalies.append(f"exact duplicate dropped: show_id={row.show_id} ({row.title})")
    report.dropped["duplicate content, different show_id"] += int(duplicated.sum())
    return df[~duplicated].copy()


def parse_date_added(df: pd.DataFrame, report: IngestReport) -> pd.DataFrame:
    """Convert 'September 9, 2019' into ISO '2019-09-09'; unparseable values become None."""
    df = df.copy()
    parsed = pd.to_datetime(df["date_added"], format=DATE_ADDED_FORMAT, errors="coerce")
    unparseable = parsed.isna() & df["date_added"].notna()
    report.fixed["unparseable date_added set to NULL"] += int(unparseable.sum())
    report.fixed["missing date_added kept as NULL"] += int(df["date_added"].isna().sum())
    df["date_added"] = parsed.dt.strftime("%Y-%m-%d").where(parsed.notna(), None)
    return df


def parse_duration(df: pd.DataFrame, report: IngestReport) -> pd.DataFrame:
    """Split '90 min' / '2 Seasons' into an integer value and a unit ('min' or 'season')."""
    df = df.copy()
    parts = df["duration"].fillna("").str.extract(DURATION_PATTERN)
    df["duration_value"] = pd.to_numeric(parts[0], errors="coerce").astype("Int64")
    df["duration_unit"] = parts[1].map(lambda u: None if pd.isna(u) else u.rstrip("s").lower())

    unparsed = df["duration_value"].isna()
    report.fixed["unparseable duration set to NULL"] += int(unparsed.sum())

    mismatched = ((df["type"] == "Movie") & (df["duration_unit"] == "season")) | (
        (df["type"] == "TV Show") & (df["duration_unit"] == "min")
    )
    for _, row in df[mismatched].iterrows():
        report.anomalies.append(f"duration unit does not match type: {row.show_id} ({row.title})")
    return df.drop(columns=["duration"])


def normalise_ratings(df: pd.DataFrame, report: IngestReport) -> pd.DataFrame:
    """Merge rating spellings that mean the same thing; missing ratings stay None."""
    df = df.copy()
    aliased = df["rating"].isin(RATING_ALIASES.keys())
    report.fixed["rating UR merged into NR"] += int(aliased.sum())
    report.fixed["missing rating kept as NULL"] += int(df["rating"].isna().sum())
    df["rating"] = df["rating"].replace(RATING_ALIASES)
    return df


def flag_anomalies(df: pd.DataFrame, report: IngestReport) -> None:
    """Record suspicious-but-kept rows; we can't tell which field is wrong, so we don't fix them."""
    added_year = pd.to_datetime(df["date_added"], errors="coerce").dt.year
    added_before_release = added_year < df["release_year"]
    for _, row in df[added_before_release].iterrows():
        report.anomalies.append(
            f"added to Netflix ({row.date_added}) before release year "
            f"({row.release_year}): {row.show_id} ({row.title})"
        )
    for column in ("director", "cast", "country"):
        count = int(df[column].isna().sum())
        report.anomalies.append(f"{count} titles have no {column} (kept, stored as no rows)")


def split_multi_value(df: pd.DataFrame, source_column: str, value_column: str) -> pd.DataFrame:
    """Explode a comma-separated column into (show_id, value, position) rows, dropping empties.

    Empty pieces come from trailing commas in the source, e.g. 'Poland,'.
    """
    rows: list[tuple[str, str, int]] = []
    for show_id, raw in zip(df["show_id"], df[source_column], strict=True):
        if raw is None:
            continue
        seen: set[str] = set()
        position = 0
        for piece in raw.split(","):
            value = piece.strip()
            if not value or value in seen:
                continue
            seen.add(value)
            rows.append((show_id, value, position))
            position += 1
    return pd.DataFrame(rows, columns=["show_id", value_column, "position"])


def count_trailing_commas(df: pd.DataFrame, report: IngestReport) -> None:
    """Record how many multi-value cells had empty pieces (e.g. 'Poland,') that we drop."""
    for column in MULTI_VALUE_COLUMNS:
        values = df[column].dropna()
        empty_pieces = values.str.split(",").map(lambda parts: any(not p.strip() for p in parts))
        if empty_pieces.any():
            report.fixed[f"empty list item removed in {column}"] += int(empty_pieces.sum())


def clean(raw: pd.DataFrame, report: IngestReport) -> pd.DataFrame:
    """Run every cleaning step in order and return the cleaned wide table."""
    report.rows_read = len(raw)
    df = normalise_whitespace(raw, report)
    df = drop_invalid_rows(df, report)
    df = drop_content_duplicates(df, report)
    df = parse_date_added(df, report)
    df = parse_duration(df, report)
    df = normalise_ratings(df, report)
    count_trailing_commas(df, report)
    flag_anomalies(df, report)
    return df


def build_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split the cleaned wide table into the main table plus one table per multi-value field."""
    tables = {"titles": df[TITLE_COLUMNS]}
    for source_column, (table, value_column) in MULTI_VALUE_COLUMNS.items():
        tables[table] = split_multi_value(df, source_column, value_column)
    return tables


def write_database(tables: dict[str, pd.DataFrame], db_path: Path) -> None:
    """Recreate the schema and insert every table inside a single transaction."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        for name, table in tables.items():
            # if_exists="append" keeps our CREATE TABLE (types, CHECKs) instead of pandas' own.
            table.to_sql(name, conn, if_exists="append", index=False)


def print_report(report: IngestReport, tables: dict[str, pd.DataFrame], db_path: Path) -> None:
    """Print the human-readable summary the assignment asks for."""
    print("\n=== Ingestion summary ===")
    print(f"Rows read:     {report.rows_read}")
    print(f"Rows written:  {report.rows_written}  ->  {db_path}")
    print(f"Rows dropped:  {sum(report.dropped.values())}")
    for reason, count in report.dropped.items():
        if count:
            print(f"  - {reason}: {count}")
    print("Values fixed / normalised:")
    for reason, count in report.fixed.items():
        if count:
            print(f"  - {reason}: {count}")
    print("Child-table rows:")
    for name, table in tables.items():
        if name != "titles":
            print(f"  - {name}: {len(table)}")
    print(f"Anomalies ({len(report.anomalies)}):")
    for line in report.anomalies:
        print(f"  - {line}")


def run(csv_path: Path, db_path: Path) -> IngestReport:
    """Full pipeline: load -> clean -> split -> write. Returns the report for callers/tests."""
    report = IngestReport()
    raw = load_csv(csv_path)
    cleaned = clean(raw, report)
    tables = build_tables(cleaned)
    write_database(tables, db_path)
    report.rows_written = len(tables["titles"])
    print_report(report, tables, db_path)
    return report


if __name__ == "__main__":
    run(config.CSV_PATH, config.DB_PATH)
