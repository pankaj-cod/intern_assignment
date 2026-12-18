# Build journal

A chronological log of how this project was built: each stage, the problems hit, what
was tried, and why the final design looks the way it does. NOTES.md is the short,
polished answer to the assignment questions; this file is the long version.

---

## Stage 0: Reading the brief

**Requirements pulled from README.md and STANDARDS.md:**
- `ingest.py` → `data/netflix.db`, with a printed summary report.
- FastAPI: `GET /titles` (filters + pagination), `GET /titles/{show_id}`, `GET /stats`.
- `POST /ask`: RAG answer + the `show_id`s it is based on. *Hallucinated answers without
  sources are penalised heavily*, so citation checking became a core requirement.
- STANDARDS: type hints on every function, docstrings, `logging` not `print` (except the
  ingest summary), ruff, sorted imports, functions under ~50 lines, named constants,
  config from env vars, no swallowed exceptions, **400 for bad input** (FastAPI returns
  422 by default, so this needs a custom handler), at least 5 real tests, pinned
  `requirements.txt` that works on a clean Python 3.10+.

**Decision: target Python 3.10.** The standard says "3.10+", so everything was tested in
a 3.10 virtualenv. That ruled out pandas 3.x (needs 3.11+), so pandas is pinned to 2.3.3.

---

## Stage 1: Exploring the data

Before writing any cleaning code, I profiled the CSV with pandas, reading every column as
a string (`dtype=str, keep_default_na=False`) so pandas couldn't hide problems by
converting things to `NaN` or floats.

Findings:
- 6,234 rows, 12 columns. No duplicate `show_id`.
- **640 `date_added` values start with a space** (`" January 1, 2019"`). Easy to miss: they
  look fine when printed.
- **2 titles and 3 descriptions contain non-breaking spaces (`\xa0`)**, e.g.
  `"Consequences\xa0"`. `str.strip()` in Python does strip `\xa0`, but SQL `=` won't
  match it, so normalise on the way in.
- **3 countries end with a trailing comma** (`"Poland,"`), which would create an
  empty country if split naively.
- **Exact duplicate:** *Sarkar* appears twice with different `show_id`s, all other columns
  identical.
- **Near-duplicates that are NOT errors:** language versions (*Petta* / *Petta (Telugu
  Version)*), seasons with the same title (*Kakegurui* ×2, different descriptions).
- **9 titles were "added" before their release year.** Looking at them (*Arrested
  Development* 2019, added 2018; *Sense8* 2018, added 2016) the pattern suggests that for
  TV shows `release_year` is the year of the **latest season**. Not fixable without
  outside data, so flagged, not changed.
- Missing values: director 1,969, cast 570, country 476, date_added 11, rating 10.
- `UR` (7) and `NR` (218) both mean unrated.
- `duration` is `"N min"` for every movie and `"N Season(s)"` for every TV show; no
  mismatches.
- Historical countries: *West Germany*, *East Germany*, *Soviet Union*.
- Cast has single-word names such as *Common*, *Helen*, *Rekha* (this mattered later).

---

## Stage 2: Ingestion (`ingest.py`)

**Design:** a pipeline of small functions, each taking a DataFrame and an `IngestReport`,
each doing one thing: `load_csv → normalise_whitespace → drop_invalid_rows →
drop_content_duplicates → parse_date_added → parse_duration → normalise_ratings →
flag_anomalies → build_tables → write_database → print_report`. That keeps each function
short (STANDARDS: one responsibility) and testable on a tiny CSV.

**Decisions:**
- **Drop vs fix vs flag.** Drop only rows that are unusable (no id, no title, unknown
  type, impossible year, exact duplicate). Fix things with an unambiguous right answer
  (whitespace, date format, trailing commas, UR→NR). Flag anything where I'd be guessing
  (added-before-release).
- **Missing values become `NULL`, not `""` or `"Unknown"`.** `NULL` means "we don't know"
  in SQL; `"Unknown"` would show up as a country in `/stats`.
- **Drop rule counting:** a row failing several rules is counted once, under its first
  failing rule, so the report's numbers add up.
- **Schema written by hand** (`SCHEMA_SQL`) with `CHECK` constraints and indexes, then
  pandas `to_sql(if_exists="append")` inserts into it. If pandas created the tables
  itself, you'd lose types, constraints and indexes.
- **Re-runnable:** the schema starts with `DROP TABLE IF EXISTS`, so running ingest twice
  gives the same DB.

**Problem:** I first wrote a no-op line in `parse_duration`
(`replace({"season": "season", "min": "min"})`). I spotted it on review and removed it.
**Problem:** ruff's `B905` flagged `zip()` without `strict=`. Using `strict=True` makes it
raise if the two columns ever had different lengths instead of silently truncating.

Result: 6,234 read, 6,233 written, 1 dropped (Sarkar), 44,304 cast rows, 13,667 genre
rows, 7,178 country rows, 4,850 director rows.

---

## Stage 3: The API (`api/`, `storage.py`)

**Layering:**
- `storage.py`: every SQL query, as plain functions taking a `sqlite3.Connection`.
  Shared by the API and the RAG code, so no SQL lives in route handlers.
- `api/schemas.py`: pydantic models = the API contract + input validation.
- `api/main.py`: the app factory (`create_app`) and routes.

**Decisions:**
- **App factory.** `create_app(db_path, pipeline)` lets tests build an app pointing at a
  temporary DB with a fake RAG pipeline. The module-level `app` is the real one for uvicorn.
- **One read-only connection per request** via a FastAPI dependency with `yield`, closed
  in `finally`. `mode=ro` in the SQLite URI means the API physically cannot write.
- **`check_same_thread=False`:** FastAPI runs sync dependencies and sync endpoints in a
  thread pool, and they may not be on the same thread. Safe here because each connection
  is used by one request only.
- **400 instead of 422:** a `RequestValidationError` handler converts FastAPI's 422 into
  400 as STANDARDS asks.
- **No N+1 queries:** a page of 20 titles loads its countries/cast/etc. with one
  `WHERE show_id IN (...)` query per child table (4 queries), not 80.
- **Stable pagination:** `ORDER BY release_year DESC, title, show_id`. `show_id` is the
  tie-breaker; without a unique last key, rows with equal values can swap between pages.
- **`type` is a Python builtin**, so the query parameter is named `title_type` in code
  and exposed as `type` via `Query(alias="type")`.
- **Parameterised SQL everywhere.** The only f-string SQL inserts table/column names that
  come from our own constants, never from the user.
- Country and rating filters are case-insensitive (`COLLATE NOCASE`).

---

## Stage 4: RAG, first version

- **What to embed:** one document per title, since descriptions are ~145 characters and
  there's nothing to chunk. Text = title, type, year, genres, country, director, top 5
  cast, description.
- **Embedding model:** `all-MiniLM-L6-v2`: small (90 MB), CPU-friendly, standard baseline.
- **Vector store:** numpy matrix + dot product (vectors are L2-normalised, so dot product
  = cosine similarity). `np.argpartition` gets the top k in O(n) instead of sorting all
  6k scores.
- **Index saved as** `vectors.npy` + `meta.json` (ids + model name). On load, the pipeline
  refuses to start if the index was built with a different model than the embedder:
  vectors from two models are not comparable, and the failure would otherwise be silent
  (just bad results).
- **LLM:** Groq through its OpenAI-compatible API, called with plain `httpx` (no SDK) so
  every request field is visible. Model `openai/gpt-oss-20b`. **Problem found:**
  `llama-3.3-70b-versatile`, the model most tutorials use, was retired by Groq in August
  2026, so I checked Groq's current model list instead of trusting memory.
- **Prompt:** each retrieved title in the context is tagged `[show_id]`; the system prompt
  says to use only those entries, cite `[show_id]` after every title, and reply `NO_MATCH`
  if nothing fits. Temperature 0.1.
- **Citation verification in code:** parse `[digits]` from the answer, keep only ids that
  were actually retrieved. The prompt *asks* for grounding; the code *enforces* it.

**Environment problem:** the sandbox's network blocked `huggingface.co` and its CDN, so
the model couldn't download at first. All tests were written to use a fake embedder (bag
of hashed words) and a fake LLM, so the test suite never needs a network or a model. That
also makes the tests run in ~1 s.

---

## Stage 5: RAG, testing retrieval and finding out pure vector search isn't enough

With the real model, I printed the top 6 hits for a set of probe questions. Problems:

| Question | Top hit | Problem |
|---|---|---|
| movies starring Shah Rukh Khan | *Rukh* | matched the word in the title, not the cast |
| korean thriller series about revenge | *Revenge* (not Korean), then *A Korean Odyssey* (a romance) | surface words beat meaning |
| comedy movie from India with a strong female lead | *Queens of Comedy* (a TV show, no country) | ignored "movie" and "India" |
| What's the capital of France? | *Paris Is Us* (score 0.40) | off-topic questions still return results |

**Lesson:** embeddings capture topic and "vibe" but are weak on hard facts like country,
type and names, and a small model leans heavily on literal word overlap.

**Fix 1: rule-based pre-filter (`rag/query_parser.py`).** Detect:
- countries by name and by demonym (`indian → India`, `korean → South Korea`). Left out on
  purpose: `us` ("suggest us a film") and `english` (a language, not a country).
- movie vs TV show (only if exactly one is mentioned).
- genre keywords mapped to catalogue genres (`comedy → Comedies, TV Comedies`). Several
  keywords must all match ("romantic comedy" = romance AND comedy).
- cast/director names by looking up 2-4 word n-grams of the question in a dictionary of
  all ~27k names. **Single-word names are skipped**: *Common* is a cast member, and
  "common" is an ordinary word.

These become sets of allowed `show_id`s, intersected, then passed to the vector search.

**Fix 2: filter relaxation.** "scary movie for kids" means horror AND kids, which matches
almost nothing. If the filters leave fewer than 3 titles, drop genre first (the fuzziest
rule), then everything. `filters_applied` in the response shows what was actually used,
which helps a lot when debugging.

**Fix 3: strip filtered words before embedding.** Even with the Korean filter on, "Korean"
in the query made *A Korean Odyssey* win on the word alone. Since the filter already
enforces the country, the word is removed from the text that gets embedded. Before/after
for "korean thriller series about revenge":
- before: A Korean Odyssey, The K2, Arthdal Chronicles, Immortal Classic, ...
- after: Possessed, Secret Affair, Bad Guys, Prison Playbook, ..., Stranger (crime/thriller shows)

**Problem:** "comedy" initially also mapped to Stand-Up Comedy, so "comedy movie with a
strong female lead" returned only stand-up specials. Narrowed "comedy" to
Comedies/TV Comedies; "stand-up" has its own keyword.

**Problem:** the system-prompt example citation was a real film (*Dangal*) with a made-up
id. Replaced with "Some Title [12345678]", because a model could copy a real title from an
example.

---

## Stage 6: End-to-end check

No Groq key was available in the build environment, so I ran a tiny local fake
OpenAI-compatible server that answers by citing the first two titles in the prompt **plus
one invented title** (`Sholay [11111111]`). Running the real API against it checked the
whole path: HTTP client, JSON parsing, citation verification.

**Problem found:** the invented id was correctly left out of `sources`, but the text
"Sholay [11111111]" was still in the answer, so a user would read a hallucinated
recommendation with an id that looks real. **Fix:** hallucinated ids in the answer are
replaced with `[not in catalogue - unverified]`, and there is a test for it.

Checked by hand: `/titles` filters and pagination, `limit=500` → 400 with a clear message,
`/stats`, `/titles/{id}`, `/ask` (503 when no key is set).

Measured: index build ~32 s on 4 CPU cores; vector search ~1.3 ms unfiltered, ~0.3 ms
with a filter; index size 9.5 MB.

---

## Stage 7: Tests and checking they test something

16 tests in `tests/`, all offline:
- ingest: drops no-title rows and exact duplicates; splits multi-value fields and removes
  trailing-comma blanks; normalises dates, durations, ratings; missing stays NULL.
- API: country filter is exact and case-insensitive (Niger ≠ Nigeria); filters combine;
  pagination has no overlaps or gaps; bad params give 400; 404 for unknown id; stats.
- RAG: every source was in the prompt; hallucinated ids are dropped and marked; country
  and type in the question filter retrieval; filter relaxation; blank question gives
  400; parser extracts constraints and skips one-word names.

**Mutation check:** I deliberately broke the code (country filter changed to `LIKE`,
citation check removed) and confirmed the matching tests fail. A test that still passes
on broken code is testing nothing.

Final: `pytest` 16 passed, `ruff check` and `ruff format --check` clean; a fresh copy of
the files in a new Python 3.10 venv with `pip install -r requirements.txt` runs ingest
and tests successfully.

---

## Stage 8: Makefile

Added a `Makefile` so the project runs with one command (`make setup`, then `make run`)
instead of remembering four. Decisions:
- **Everything runs from `.venv/bin/...`**, so make never uses system Python by accident,
  and nobody has to remember to activate the venv.
- **A stamp file (`.venv/.installed`)** depends on `requirements.txt`, so `pip install`
  only reruns when the pinned versions change.
- **The DB and the index are real file targets.** `data/netflix.db` depends on the CSV and
  `ingest.py`; `data/index/vectors.npy` depends on the DB and `rag/documents.py`. So
  `make run` rebuilds them only when they're missing or out of date. Running `make setup`
  twice does nothing the second time. `make ingest` / `make index` force a rebuild.
- **`make env` never overwrites an existing `.env`**, because that would wipe your API key.
- `make clean` removes generated files but keeps `.venv` and `.env`; `make clean-all`
  also removes `.venv`.
- `make help` reads the `## comments` after each target, so the help text can't drift
  away from the targets.

Tested: `make help`, `make lint`, `make test`, `make setup` (full ingest + index build),
`make setup` again (no rebuild), `make -n run`, `make clean`.

---

## Stage 9: Dashboard and the first real LLM run

**What:** a single page served by the API at `/` (`api/static/index.html`, `dashboard.css`,
`dashboard.js`) with three parts: an overview (stat tiles + charts), an "Ask the
catalogue" box, and a title browser with the same filters as `GET /titles`.

**Decisions:**
- **Served by FastAPI itself** (`StaticFiles` mounted at `/static`, `GET /` returns
  `index.html`), so `make run` gives you the dashboard with no second server, no CORS
  setup, and no Node build step.
- **Plain HTML/CSS/JS, no framework and no chart library.** The charts are just `<div>`s
  whose width/height is a percentage of the largest value. Every line is explainable, and
  there's nothing to install.
- **The page is only a client of the public API.** It uses exactly the endpoints a user
  of the API would, so it also works as a manual test of the API.
- **Two API additions for it:** `/stats` gained `count_by_rating`, `top_genres` and
  `titles_added_by_year` (the brief's fields are unchanged), and a new `GET /health`
  tells the page whether Q&A is configured. Both have tests (17 tests now).
- **Security:** everything from the API, including the LLM's answer, is put on the page
  with `textContent`, never `innerHTML`. An answer or title containing `<script>` is shown
  as text, not run. Citations are turned into buttons by splitting the answer on the
  `[digits]` pattern, and only ids that are in `sources` become clickable.
- **Charts:** one colour (single series, so no legend needed), thin bars with rounded
  ends, a value at the end of each ranked bar, only the peak labelled on the per-year
  chart (hover shows the rest), and a "Show as table" view under every chart for exact
  numbers and screen readers. Dark mode follows the OS setting via CSS variables.

**Checked with a headless Chrome script:** the page loads with no JS errors, the example
question renders the answer, citations open the details dialog, filters + "Next" give
"21–40 of 782" for Indian movies, the browser blocks a release year of 1800 before
sending it, and dark mode renders correctly.

**First run against the real LLM (Groq, `openai/gpt-oss-20b`):**
- "comedy movie from India with a strong female lead" → *Tere Naal Love Ho Gaya*,
  *Mumbai Delhi Mumbai*, *One by Two*, each with a correct citation.
- "movies starring Shah Rukh Khan" → *Don*, *Chennai Express*, *Swades*, *Billu*,
  *Chalte Chalte*: all really his films, thanks to the people filter.
- "What's the capital of France?" → correctly refused.

**Problems found and fixed:**
1. **Too strict:** "Korean thriller series about revenge" got `NO_MATCH` even though
   the retrieved titles were Korean crime thrillers (none mention revenge). I changed the
   prompt to recommend the closest titles and say what doesn't match.
2. **Then it made things up:** with that change it said *Bad Guys* is "often driven by
   personal vendettas", which isn't in the description. I added a rule: "Describe a title
   only with facts from its entry." After that it went back to `NO_MATCH` for the revenge
   question. **Trade-off:** I chose faithful over helpful. A refusal is better than an
   invented plot detail in a grounded Q&A system.
3. **Markdown in answers:** the model returned `**bold**` text, which the page shows as
   literal asterisks. The prompt now asks for plain text, one title per line.
4. **Rate limits:** a few questions in quick succession got HTTP 429 from Groq's free tier.
   `rag/llm.py` now turns a 429 into "LLM rate limit reached, try again in a minute"
   (still a 502 from `/ask`) instead of a bare status code.

---

## Things to learn before the interview

The live round will pick random lines and ask "why is this here, what breaks if I delete
it". For each item, make sure you can explain it **without notes**.

### Python and pandas
- `dtype=str, keep_default_na=False` in `read_csv`: what pandas does without them (empty
  strings become NaN, `show_id` becomes an int).
- `Series.str` methods, `.where()`, `.isin()`, boolean masks, `&` / `|` / `~` on masks.
- `df.duplicated(subset=..., keep="first")`.
- `pd.to_datetime(format=..., errors="coerce")`: what `coerce` does.
- `@dataclass`, `field(default_factory=Counter)` and **why a mutable default can't be
  `= Counter()`** (shared between instances).
- `typing.Protocol`: structural typing. Why `FakeEmbedder` works without inheriting anything.
- `functools.reduce(set.intersection, ...)`, set operators `|` and `&`.
- `zip(..., strict=True)`.
- `contextlib.closing` and **why `with sqlite3.connect() as conn` does not close the
  connection** (it only commits or rolls back).

### SQL and SQLite
- Normalisation and junction tables: why `title_countries` instead of a comma string.
- `EXISTS (subquery)` vs `JOIN` for filtering (EXISTS doesn't duplicate rows when a title
  has several countries).
- Indexes: what `idx_countries_country` speeds up. Use `EXPLAIN QUERY PLAN`.
- `COLLATE NOCASE`. Parameterised queries (`?`) and SQL injection.
- `LIMIT/OFFSET` pagination vs keyset pagination; why the ORDER BY needs a unique tie-breaker.
- Read-only URI `file:...?mode=ro`, `check_same_thread`.

### FastAPI
- Dependency injection with `Depends`, and `yield` dependencies (`get_db`).
- `Annotated[int, Query(ge=1, le=100)]`; `Query(alias="type")`.
- pydantic models, `response_model`, `field_validator`.
- Exception handlers (`RequestValidationError` → 400). `HTTPException`.
- `lifespan` startup/shutdown; `app.state`.
- Sync (`def`) vs async (`async def`) endpoints: which one runs in a thread pool and why
  that matters for blocking work (SQLite, an HTTP call to the LLM).
- `TestClient`, and why the tests use `with TestClient(app)` (it runs the lifespan).

### RAG and embeddings
- What an embedding is; cosine similarity; **why normalised vectors make dot product =
  cosine**.
- Why the same model must embed documents and queries.
- `np.argpartition` vs `np.argsort`.
- Chunking: when you need it (long documents) and why we don't here.
- Bi-encoder (what we use) vs cross-encoder re-ranker.
- Hybrid search: metadata pre-filtering vs post-filtering; BM25/keyword search vs dense.
- Hallucination and grounding: prompt instructions vs enforcing citations in code.
- Temperature; system vs user message; why context goes before the question.
- Evaluation: recall@k, precision@k, and how you'd build a small labelled eval set.
- What breaks at scale: ANN indexes (HNSW, IVF), FAISS, pgvector, metadata filtering.

### HTTP and errors
- Status codes used here: 200, 400, 404, 502 (upstream LLM failed), 503 (feature not
  configured), and why 502 vs 503.
- `raise ... from exc` (exception chaining). Why `except Exception: pass` is banned.
- Timeouts on outbound HTTP calls.

### Testing
- pytest fixtures, `tmp_path`, `conftest.py`, fixtures depending on fixtures.
- Fakes vs mocks; why dependency injection makes the RAG pipeline testable.
- Mutation testing idea: break the code, make sure a test fails.

### Make
- Targets, prerequisites, and how make decides something is out of date (file timestamps).
- `.PHONY` targets: what goes wrong without it if a file called `test` exists.
- Recipes must be indented with a **tab**, not spaces.
- `$@` (the target name), `$$` (a literal `$` for the shell), `?=` (default you can
  override: `make run PORT=9000`).
- Each recipe line runs in its own shell, so `cd` or `source .venv/bin/activate` on one
  line doesn't carry to the next. That's why the Makefile calls `.venv/bin/python` directly.

### The dashboard (front end basics)
- `fetch()` with `async`/`await`; checking `response.ok`; sending JSON with
  `method: "POST"` and a `Content-Type` header.
- **`textContent` vs `innerHTML`** and why it matters for XSS, especially with LLM output.
- DOM building: `createElement`, `append`, `replaceChildren`, `addEventListener`.
- `URLSearchParams` and `FormData` (how the filter form becomes a query string).
- `<dialog>` and `showModal()`. `<details>`/`<summary>`.
- CSS variables and `@media (prefers-color-scheme: dark)`; CSS grid and flexbox.
- FastAPI `StaticFiles` and `FileResponse`; why serving the page from the same origin
  avoids CORS.

### Practice for the live round
- Add a `genre` filter to `/titles` in 15 minutes (hint: `title_genres` +
  `EXISTS`, same as country).
- Add a `min_duration`/`max_duration` filter for movies.
- Return 404 vs empty list: when each is right.
- Explain every line of `rag/pipeline.py::_candidate_ids` and `rag/index.py::search`.
- Debugging drill: read a traceback bottom-up, reproduce with the smallest input, check
  assumptions with a `print`/debugger, fix, add a test.
