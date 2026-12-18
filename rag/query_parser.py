"""Pull hard constraints (country, movie vs show, genre, people) out of a question.

Embeddings are good at 'vibe' (strong female lead, revenge) but bad at hard facts: the
query 'movies starring Shah Rukh Khan' ranks a film titled 'Rukh' first, and 'Indian
comedy' happily ranks a Spanish comedy. So we detect the facts with simple rules and use
them as a pre-filter before vector search. Rules are predictable and easy to debug; an LLM
could do this extraction better, at the cost of a second LLM call per question.
"""

import re
from dataclasses import dataclass, field

# Adjectives people actually type -> the country name used in the catalogue.
# 'us' and 'english' are left out on purpose: 'suggest us a film' / 'English-language'.
DEMONYMS = {
    "american": "United States",
    "usa": "United States",
    "indian": "India",
    "bollywood": "India",
    "british": "United Kingdom",
    "uk": "United Kingdom",
    "korean": "South Korea",
    "japanese": "Japan",
    "chinese": "China",
    "french": "France",
    "german": "Germany",
    "spanish": "Spain",
    "mexican": "Mexico",
    "canadian": "Canada",
    "australian": "Australia",
    "italian": "Italy",
    "turkish": "Turkey",
    "brazilian": "Brazil",
    "nigerian": "Nigeria",
    "egyptian": "Egypt",
    "thai": "Thailand",
    "filipino": "Philippines",
    "argentinian": "Argentina",
    "argentine": "Argentina",
}

# Keyword (regex) -> catalogue genres it means. Within one keyword any genre may match;
# different keywords in the same question must all match ('romantic comedy').
GENRE_KEYWORDS = {
    # 'comedy' deliberately excludes stand-up: 'a comedy movie' means a film, not a special.
    r"comed(y|ies)|funny|hilarious": ["Comedies", "TV Comedies"],
    r"horror|scary": ["Horror Movies", "TV Horror"],
    r"thrillers?": ["Thrillers", "TV Thrillers"],
    r"romcom|romantic|romance|love stor(y|ies)": ["Romantic Movies", "Romantic TV Shows"],
    r"documentar(y|ies)|docuseries": ["Documentaries", "Docuseries"],
    r"anime": ["Anime Series", "Anime Features"],
    r"kids?|children|family": ["Children & Family Movies", "Kids' TV"],
    r"sci-?fi|science fiction|fantasy": ["Sci-Fi & Fantasy", "TV Sci-Fi & Fantasy"],
    r"action": ["Action & Adventure", "TV Action & Adventure"],
    r"stand-?up": ["Stand-Up Comedy", "Stand-Up Comedy & Talk Shows"],
    r"reality": ["Reality TV"],
    r"musicals?": ["Music & Musicals"],
}

MOVIE_WORDS = re.compile(r"\b(movie|movies|film|films)\b", re.IGNORECASE)
SHOW_WORDS = re.compile(
    r"\b(tv show|tv shows|show|shows|series|sitcom|docuseries)\b", re.IGNORECASE
)
WORD = re.compile(r"[a-z0-9'.-]+")
# Single-word names ('Common', 'Helen', 'Rekha') collide with ordinary words, so only
# names of 2-4 words are matched.
MIN_NAME_WORDS = 2
MAX_NAME_WORDS = 4


@dataclass
class ParsedQuery:
    """Constraints found in the question; empty/None means 'not mentioned'."""

    countries: list[str] = field(default_factory=list)
    country_terms: list[str] = field(default_factory=list)  # the words that matched
    type: str | None = None
    genre_groups: list[list[str]] = field(default_factory=list)
    people: list[str] = field(default_factory=list)


def find_countries(question: str, known_countries: list[str]) -> tuple[list[str], list[str]]:
    """Catalogue countries named in the question (by name or demonym), and the matched words."""
    lowered = question.lower()
    found = [c for c in known_countries if re.search(rf"\b{re.escape(c.lower())}\b", lowered)]
    terms = [c.lower() for c in found]
    known = set(known_countries)
    for word in WORD.findall(lowered):
        country = DEMONYMS.get(word)
        if country in known:
            terms.append(word)
            if country not in found:
                found.append(country)
    return found, terms


def find_type(question: str) -> str | None:
    """'Movie' or 'TV Show' if exactly one is mentioned, otherwise None."""
    wants_movie = bool(MOVIE_WORDS.search(question))
    wants_show = bool(SHOW_WORDS.search(question))
    if wants_movie and not wants_show:
        return "Movie"
    if wants_show and not wants_movie:
        return "TV Show"
    return None


def find_genre_groups(question: str) -> list[list[str]]:
    """One list of acceptable genres per genre keyword found in the question."""
    return [
        genres
        for pattern, genres in GENRE_KEYWORDS.items()
        if re.search(rf"\b({pattern})\b", question, re.IGNORECASE)
    ]


def find_people(question: str, known_people: dict[str, str]) -> list[str]:
    """Cast/director names in the question, matched on word n-grams (case-insensitive).

    known_people maps lowercased name -> name as stored in the catalogue. Longer n-grams
    are tried first so 'Shah Rukh Khan' wins over a shorter name inside it.
    """
    words = WORD.findall(question.lower())
    found: list[str] = []
    for size in range(MAX_NAME_WORDS, MIN_NAME_WORDS - 1, -1):
        for start in range(len(words) - size + 1):
            name = known_people.get(" ".join(words[start : start + size]))
            if name and not any(name in longer for longer in found):
                found.append(name)
    return found


def parse_question(
    question: str, known_countries: list[str], known_people: dict[str, str]
) -> ParsedQuery:
    """Extract every supported constraint from the question."""
    countries, country_terms = find_countries(question, known_countries)
    return ParsedQuery(
        countries=countries,
        country_terms=country_terms,
        type=find_type(question),
        genre_groups=find_genre_groups(question),
        people=find_people(question, known_people),
    )


def remove_terms(question: str, terms: list[str]) -> str:
    """Delete whole-word occurrences of terms (case-insensitive) and tidy the spaces.

    Used to build the text we embed: once 'Korean' is enforced by a filter, leaving it in
    the query makes titles like 'A Korean Odyssey' win on the word alone.
    """
    for term in terms:
        question = re.sub(rf"\b{re.escape(term)}\b", " ", question, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", question).strip()
