"""Turn a catalogue row into the text we embed and the text we show the LLM.

One title = one document. Descriptions are ~150 characters, so there is nothing to chunk.
"""

MAX_CAST_IN_DOCUMENT = 5  # top-billed actors only; long cast lists drown out the description
MAX_CAST_IN_CONTEXT = 8


def _join(values: list[str], limit: int | None = None) -> str:
    """Comma-join a list, optionally truncated; 'unknown' when empty."""
    if not values:
        return "unknown"
    return ", ".join(values[:limit])


def build_embedding_text(title: dict) -> str:
    """Text that represents a title in vector space.

    Genres and country go in because users ask 'Indian comedy'; the description carries
    plot and themes ('strong female lead'); the top cast lets 'films with Shah Rukh Khan' work.
    Rating, date_added and duration are left out: they are better served by exact filters.
    """
    kind = "movie" if title["type"] == "Movie" else "TV show"
    return (
        f"{title['title']} ({kind}, {title['release_year']}). "
        f"Genres: {_join(title['genres'])}. "
        f"Country: {_join(title['countries'])}. "
        f"Director: {_join(title['directors'])}. "
        f"Cast: {_join(title['cast'], MAX_CAST_IN_DOCUMENT)}. "
        f"{title['description'] or ''}"
    ).strip()


def build_context_block(title: dict) -> str:
    """Text block for one retrieved title inside the LLM prompt, tagged with its show_id."""
    duration = (
        f"{title['duration_value']} {title['duration_unit']}"
        if title["duration_value"] is not None
        else "unknown"
    )
    return "\n".join(
        [
            f"[{title['show_id']}] {title['title']}",
            f"Type: {title['type']} | Year: {title['release_year']} | "
            f"Rating: {title['rating'] or 'unknown'} | Duration: {duration}",
            f"Genres: {_join(title['genres'])}",
            f"Country: {_join(title['countries'])}",
            f"Director: {_join(title['directors'])}",
            f"Cast: {_join(title['cast'], MAX_CAST_IN_CONTEXT)}",
            f"Description: {title['description'] or 'none'}",
        ]
    )
