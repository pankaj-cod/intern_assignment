"""Request and response models. These define the API contract and drive input validation."""

from enum import Enum

from pydantic import BaseModel, Field, field_validator

MAX_QUESTION_LENGTH = 500


class TitleType(str, Enum):
    """The only two values of `type` in the catalogue."""

    movie = "Movie"
    tv_show = "TV Show"


class Title(BaseModel):
    show_id: str
    type: TitleType
    title: str
    directors: list[str]
    cast: list[str]
    countries: list[str]
    genres: list[str]
    date_added: str | None
    release_year: int
    rating: str | None
    duration_value: int | None
    duration_unit: str | None
    description: str | None


class TitlePage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[Title]


class CountryCount(BaseModel):
    country: str
    count: int


class GenreCount(BaseModel):
    genre: str
    count: int


class YearCount(BaseModel):
    year: int
    count: int


class Stats(BaseModel):
    total_titles: int
    count_by_type: dict[str, int]
    count_by_rating: dict[str, int]
    top_countries: list[CountryCount]
    top_genres: list[GenreCount]
    titles_added_by_year: list[YearCount]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        """Reject questions that are only whitespace."""
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class Source(BaseModel):
    show_id: str
    title: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    filters_applied: dict[str, object]


class Health(BaseModel):
    status: str
    qa_enabled: bool
