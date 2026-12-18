# NOTES

## 1. Problems found in the CSV

6,234 rows in, 6,233 out. `ingest.py` prints every fix and anomaly when it runs.

| Problem | Count | What I did | Why |
|---|---|---|---|
| Leading space in `date_added` (`" January 1, 2019"`) | 640 | Stripped, parsed to ISO `YYYY-MM-DD` | Text dates can't be sorted or compared |
| Non-breaking spaces / double spaces in `title`, `cast`, `description` | 18 | Normalised to single spaces | `"Consequences\xa0"` would never match a search for "Consequences" |
| Trailing commas in `country` (`"Poland,"`) | 3 | Dropped the empty list item | Otherwise a blank country is created |
| Same title twice with different `show_id` (*Sarkar*) | 1 | Dropped the second | Every other column is identical |
| Missing `director` / `cast` / `country` | 1,969 / 570 / 476 | Kept the title; no child rows | A title with no director is still a valid title |
| Missing `date_added` / `rating` | 11 / 10 | Stored as NULL | Guessing would be inventing data |
| `UR` vs `NR` rating | 7 | Merged into `NR` | Both mean "unrated" |
| `duration` mixes `"90 min"` and `"2 Seasons"` | all | Split into `duration_value` + `duration_unit` | Lets you filter "under 100 minutes" |
| `date_added` earlier than `release_year` | 9 | **Left as is**, flagged in the report | I can't tell which field is wrong. Several (*Arrested Development* 2019, added 2018) suggest TV `release_year` is the *latest season's* year |
| Same title, different language versions (*Petta (Telugu Version)*) or seasons (*Kakegurui*) | several | **Kept** | They are separate Netflix entries |
| Historical countries (`West Germany`, `Soviet Union`) | few | **Kept** | Mapping them to modern countries changes the meaning |

`ingest.py` also drops rows with no `show_id`, no title, an unknown `type`, or an impossible
`release_year`. None of these appear in this file, but the tests feed it rows like that.

## 2. Schema decisions

A `titles` table (one row per title, scalar columns) and four child tables:
`title_countries`, `title_genres`, `title_cast`, `title_directors`, each
`(show_id, value, position)`, with indexes on `show_id` and on `country`.

- **Why not keep the comma-separated strings?** Filtering by `country LIKE '%Niger%'`
  also matches *Nigeria*, and counting titles per country would need string splitting in
  Python. With a child table, `/stats` is one `GROUP BY` and the filter is an exact match
  (there's a test for the Niger/Nigeria case).
- **Why not JSON columns?** SQLite can query JSON, but you can't index inside it easily,
  and the child tables are simple and fast.
- **Why not separate `countries` / `people` lookup tables with ids?** That is "proper" 3NF,
  but at this size it adds joins without adding value. Names are stored directly.
- `position` keeps the original order, so cast lists stay in billing order.
- The API opens the DB **read-only**, so a bug in the API can't change data.

## 3. RAG choices

**One document per title, no chunking.** Descriptions are 82-248 characters; splitting
them would only lose context. The embedded text is:
`Title (movie, 2019). Genres: ... Country: ... Director: ... Cast: <top 5>. <description>`.
Genres and country are included because people ask "Indian comedy"; top-5 cast so
actor questions have something to match; rating, duration and date are left out because
they are better as exact filters.

**Model:** `sentence-transformers/all-MiniLM-L6-v2` (384 dims). It's free, runs on a CPU,
and embeds the whole catalogue in ~30 s. **Store:** a numpy matrix (6,233 × 384 float32,
9.5 MB) and cosine similarity by dot product: ~1 ms per query, so a vector DB is not needed.

**The important lesson: pure vector search wasn't good enough.** My first test queries
showed it ranked on surface words: "movies starring Shah Rukh Khan" put a film called
*Rukh* first, and "Korean thriller about revenge" put *A Korean Odyssey* (a romance) first.
So `/ask` is a hybrid:
1. A rule-based parser finds hard constraints: country (also "Indian", "Korean"),
   movie vs show, genre keywords, and cast/director names (2-4 word n-grams looked up in
   the catalogue; single-word names like *Common* are skipped because they collide with
   ordinary words).
2. Those become a SQL pre-filter. If it leaves fewer than 3 titles, the genre filter is
   dropped first, then all filters.
3. Words already handled by a filter ("Korean", the actor's name) are removed from the
   query before embedding, then the top 8 titles are retrieved.
4. The LLM (`openai/gpt-oss-20b` on Groq, temperature 0.1) gets those 8 titles, each
   tagged with `[show_id]`, and must cite an id for every title it mentions.
5. **Citations are verified in code.** Any id the LLM cites that wasn't retrieved is
   replaced with a visible "unverified" marker and left out of `sources`. If no valid
   citation remains, the API answers "I couldn't find a title..." with empty sources.
   So `sources` can never contain a title that isn't in the catalogue.

## 4. What breaks at 100,000 titles

- **Index build:** ~8 minutes on CPU instead of 30 s, and it re-embeds everything on every
  run. I'd embed only new or changed titles (store a hash of each document).
- **Search:** a 100k × 384 matrix is ~150 MB in RAM and ~20 ms per query. Still workable,
  but past ~1M I'd use FAISS (HNSW) or pgvector.
- **Pre-filter:** `allowed_ids` is built as a Python set and the matrix rows are gathered
  for each query. With 60k "United States" titles that copy becomes the slow part. A
  vector DB with metadata filtering does it inside the index.
- **Name lookup:** the people dictionary (~27k names now, ~400k then) is loaded into
  memory. Fine for memory, but more names means more false matches; I'd need a proper
  entity matcher.
- **`/titles` pagination:** `OFFSET 90000` makes SQLite scan and discard 90k rows. Keyset
  pagination (`WHERE (release_year, title, show_id) < (...)`) fixes it. `COUNT(*)` on every
  request also gets slower.
- **SQLite writes:** fine for one reader-heavy API; with concurrent writers I'd move to
  Postgres.
- **Retrieval quality:** more near-duplicate titles means top-8 gets crowded. I'd add
  a re-ranker (cross-encoder) and remove near-duplicates before sending them to the LLM.

## 5. AI usage

### AI Usage

I used Claude (Anthropic) as my primary coding assistant for this project. I shared the assignment README and STANDARDS.md with it and used it to help build the initial versions of the ingestion script, database schema, FastAPI application, RAG pipeline and tests.

Along with the code, I maintained a `JOURNAL.md` file throughout development to document implementation decisions, problems encountered, changes made and the reasoning behind them.

During development, a few things needed improvement:

- **Retrieval quality:** Pure vector search was returning some irrelevant results, so I added metadata-based pre-filtering, filter relaxation and query-term stripping.
- **Comedy search:** The initial implementation included too many stand-up specials, so I narrowed the matching logic.
- **Citation handling:** Initially, unsupported citations were removed from the sources list but could still appear in the generated answer. I added a mechanism to flag these unsupported citations in the answer.

The dashboard under `api/static/` and the Makefile were also generated by Claude at my request.

I did not write every part of the initial implementation myself. Some concepts, such as NumPy's `argpartition`, FastAPI's lifespan handler and SQLite's `check_same_thread=False`, took additional reading for me to understand properly.

I used AI to speed up development while keeping track of the decisions and issues throughout the process. I am continuing to study the implementation so I can explain and modify it independently.

## 6. With another 4 hours

1. **An evaluation set:** 30 questions with expected titles, and a script measuring
   recall@8 so retrieval changes are measured instead of eyeballed.
2. **Try `BAAI/bge-small-en-v1.5`** and a document layout without the title first, and
   compare on that set.
3. **LLM-based query parsing** (structured output) as an option, to handle misspellings
   and negations, and compare to the rules.
4. A similarity threshold so off-topic questions are refused before calling the LLM.
5. Keyset pagination and a `genre` filter on `/titles`.
