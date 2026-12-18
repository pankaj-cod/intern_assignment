"""Ingestion behaviour on a tiny messy CSV."""

import sqlite3
from pathlib import Path

import ingest


def test_drops_rows_without_title_and_exact_duplicates(csv_path: Path, tmp_path: Path) -> None:
    report = ingest.run(csv_path, tmp_path / "out.db")

    assert report.rows_read == 7
    assert report.dropped["missing title"] == 1
    assert report.dropped["duplicate content, different show_id"] == 1
    assert report.rows_written == 5


def test_multi_value_fields_are_split_and_trailing_commas_removed(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        countries_of_3 = [
            r[0]
            for r in conn.execute(
                "SELECT country FROM title_countries WHERE show_id = '3' ORDER BY position"
            )
        ]
        countries_of_2 = [
            r[0]
            for r in conn.execute(
                "SELECT country FROM title_countries WHERE show_id = '2' ORDER BY position"
            )
        ]

    assert countries_of_3 == ["United Kingdom"]  # source was "United Kingdom,"
    assert countries_of_2 == ["India", "United States"]


def test_dates_durations_and_ratings_are_normalised(db_path: Path) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = {r["show_id"]: r for r in conn.execute("SELECT * FROM titles")}

    assert rows["1"]["date_added"] == "2019-01-01"  # had a leading space in the CSV
    assert rows["4"]["date_added"] is None  # missing stays NULL, not ''
    assert (rows["3"]["duration_value"], rows["3"]["duration_unit"]) == (2, "season")
    assert (rows["1"]["duration_value"], rows["1"]["duration_unit"]) == (120, "min")
    assert rows["4"]["rating"] == "NR"  # UR merged into NR
