# Build Journal

This journal records how the project was developed, the problems encountered, the approaches tried, and the reasons behind important decisions.

`NOTES.md` contains the shorter answers to the assignment questions. This file provides a more detailed record of the development process.

---

## Stage 0: Understanding the assignment

I started by going through `README.md` and `STANDARDS.md` to understand the requirements.

The main requirements were:

- Build an ingestion script (`ingest.py`) that processes the Netflix CSV and creates `data/netflix.db`.
- Create FastAPI endpoints for listing titles, viewing individual titles and retrieving statistics.
- Build a `/ask` endpoint that answers natural-language questions using RAG and provides the IDs of the titles used.
- Follow the coding standards, including type hints, docstrings, logging, input validation, error handling and at least five meaningful tests.
- Make sure the project works with Python 3.10 or later.

**Decision: Python 3.10**

I chose Python 3.10 as the target version because it was the minimum version required by the assignment. This also affected the pandas version, so I pinned pandas to 2.3.3.

---

## Stage 1: Understanding the dataset

Before writing the ingestion code, I explored the CSV using pandas. I read every column as a string to avoid unwanted automatic conversions.

Some important findings:

- The dataset contained 6,234 rows and 12 columns.
- There were no duplicate `show_id` values.
- 640 `date_added` values had extra spaces at the beginning.
- Some titles and descriptions contained non-breaking spaces, which needed cleaning.
- Three country values had trailing commas.
- *Sarkar* appeared twice with different IDs but identical information.
- Some similar-looking entries were actually different versions or seasons, so they were not removed.
- Nine titles had a release year later than their added date. This appeared to be related to how Netflix records the latest season of a TV show. I flagged these rather than changing the data without evidence.
- Several columns had missing values, especially director, cast and country.
- `UR` and `NR` both represented unrated content.
- Movie durations were stored in minutes, while TV show durations were stored in seasons.

I also noticed historical country names such as West Germany and the Soviet Union.

**Main takeaway:** It was important to understand the dataset before cleaning it. Some unusual values were actual data issues, while others were valid entries.

---

## Stage 2: Data ingestion (`ingest.py`)

I organised the ingestion process into smaller functions. Each function handles one task, making the code easier to test and maintain.

The pipeline covers:

1. Loading the CSV.
2. Cleaning whitespace.
3. Removing invalid rows.
4. Removing exact duplicates.
5. Processing dates and durations.
6. Standardising ratings.
7. Identifying unusual records.
8. Creating database tables.
9. Writing the cleaned data to SQLite.
10. Printing a summary report.

**Important decisions:**

- **Removing or correcting data:** I removed records that could not be used, such as rows without IDs or titles. I corrected values when the intended value was clear, such as extra spaces and trailing commas. Uncertain cases were flagged instead of being changed.
- **Handling missing values:** Missing values were stored as SQL `NULL` rather than empty strings or `"Unknown"`. This prevents missing values from appearing as actual categories in statistics.
- **Duplicate counting:** If a row failed multiple checks, it was counted only once under the first rule it failed.
- **Database schema:** I defined the SQLite schema manually using SQL so that I could add proper data types, constraints and indexes. Pandas was then used to insert the data.
- **Repeatable ingestion:** The script recreates the tables when run again, so repeated runs produce a consistent database.

**Problems encountered:**

- I initially had an unnecessary replacement operation in `parse_duration`. I removed it after reviewing the function.
- Ruff flagged a `zip()` operation that did not specify `strict`. I added `strict=True` so that mismatched input lengths would raise an error rather than silently ignoring extra values.

**Final result:**

- 6,234 rows read.
- 6,233 rows inserted.
- 1 duplicate removed.
- 44,304 cast records.
- 13,667 genre records.
- 7,178 country records.
- 4,850 director records.

---

## Stage 3: Building the API (`api/`, `storage.py`)

I separated the API into different layers to keep database operations, validation and HTTP routes organised.

- `storage.py`: Contains the SQL queries and database operations.
- `api/schemas.py`: Defines Pydantic models and validates API inputs and outputs.
- `api/main.py`: Contains the FastAPI application and its endpoints.

**Important decisions:**

- **App factory:** I used `create_app()` so that tests can create an application with a temporary database and a fake RAG pipeline. The main application uses the actual database and pipeline.
- **Database connections:** Each request gets its own read-only SQLite connection, which is closed after the request finishes.
- **Thread handling:** I used `check_same_thread=False` because FastAPI may execute synchronous functions in different worker threads. Each connection is used by one request at a time.
- **Validation errors:** FastAPI normally returns status code 422 for invalid input. The assignment required 400, so I added a custom exception handler.
- **Avoiding unnecessary queries:** Instead of fetching related information separately for every title, I used batch queries to retrieve cast, countries and other details for an entire page.
- **Pagination:** Results are sorted by release year, title and show ID. The show ID provides a consistent final sorting condition, preventing records from randomly changing positions between pages.
- **SQL safety:** User inputs are passed through parameterised SQL queries to reduce SQL injection risks.
- **Filtering:** Country and rating filters support case-insensitive matching.

---

## Stage 4: Building the first RAG version

The first version focused on creating embeddings, searching for relevant titles and generating answers using an LLM.

**Embedding approach:**

I created one document for each title because the descriptions were relatively short and did not need to be divided into smaller chunks.

Each document included:

- Title and content type.
- Release year.
- Genres and country.
- Director and selected cast members.
- Description.

I used `all-MiniLM-L6-v2` as the embedding model because it is relatively small and can run on a CPU.

**Vector search:**

I used a NumPy matrix to store embeddings and calculate similarity scores. The vectors are normalised, so their dot product gives cosine similarity.

I used `np.argpartition` to find the top results without sorting every score.

The generated index is saved as `vectors.npy`, with supporting information stored in `meta.json`.

I also added a check to make sure the index and the embedding model use the same model. Otherwise, the similarity results would not be reliable.

**LLM integration:**

I connected Groq through its OpenAI-compatible API using `httpx`, without adding another SDK dependency.

The model used was `openai/gpt-oss-20b`.

I initially considered using `llama-3.3-70b-versatile`, but found that it had been retired by Groq. I checked the available models and selected an alternative.

**Prompt and citations:**

Each retrieved title is provided to the LLM with its `show_id`.

The prompt instructs the model to:

- Use only the provided catalogue information.
- Include the relevant show IDs in its answers.
- Return `NO_MATCH` when no suitable result is available.

I also added citation verification in the code. The system checks whether the IDs mentioned in the answer were actually retrieved. This is important because prompt instructions alone cannot guarantee that an LLM will always produce valid citations.

**Testing without internet access:**

The development environment initially could not download the embedding model from Hugging Face.

To avoid depending on external services during testing, I created fake embedding and LLM implementations. This allowed the tests to run offline and complete in approximately one second.

---

## Stage 5: Improving retrieval quality

After building the first version, I tested it with different questions and examined the top six retrieved results.

I noticed that pure vector search was not giving sufficiently relevant results.

Some examples:

| Question | Problem observed |
|---|---|
| Movies starring Shah Rukh Khan | Returned *Rukh* because of a word match in the title. |
| Korean thriller series about revenge | Returned unrelated Korean titles and titles that did not match the requested genre. |
| Indian comedy movie with a strong female lead | Returned a TV show instead of a movie. |
| What's the capital of France? | Returned *Paris Is Us* even though the question was unrelated to the catalogue. |

**What I learned:**

Vector search is useful for finding similar content, but it does not always handle specific requirements such as country, content type, genre or people correctly.

I made three main changes.

### 1. Added rule-based filtering

I added a query parser in `rag/query_parser.py` to identify specific requirements from the user's question.

It looks for:

- Countries and common demonyms, such as Indian → India and Korean → South Korea.
- Whether the user wants a movie or a TV show.
- Genre keywords, such as comedy and romance.
- Cast and director names by matching phrases against the catalogue's names.

I avoided matching single-word names because words such as "Common" could be mistaken for ordinary words in a question.

The parser converts these requirements into allowed `show_id` values. These are then combined and passed to the vector search.

### 2. Added filter relaxation

Sometimes applying every filter together produces very few results.

For example, a request for a scary movie for kids may be too restrictive.

To handle this, I added filter relaxation. If fewer than three titles remain, the system first removes the genre filter and then relaxes other filters if necessary.

The response also includes `filters_applied`, making it easier to understand which filters were actually used.

### 3. Removed filtered terms before embedding

I noticed that even after applying a country filter, words such as "Korean" could still influence vector similarity.

For example, *A Korean Odyssey* could rank highly simply because the word Korean appeared in its title.

Since the country filter already handled that requirement, I removed the filtered country term before generating the query embedding.

This improved the results for questions such as Korean thriller series about revenge.

**Another issue: Comedy searches**

Initially, the word comedy also matched stand-up specials. This caused some comedy movie searches to return stand-up content.

I narrowed the mapping so that "comedy" matches Comedies and TV Comedies, while "stand-up" has its own keyword.

**Prompt improvement:**

I also noticed that the example citation in the original prompt used a real movie title with a made-up ID. I replaced it with a generic example to reduce the chance of the model copying an incorrect title and ID.

---

## Stage 6: End-to-end testing

I did not have a Groq API key available in the development environment, so I created a small local server that behaved like an OpenAI-compatible LLM endpoint.

It returned some valid titles along with one deliberately invented title: `Sholay [11111111]`.

This helped test the complete API flow, including HTTP requests, response parsing and citation checking.

**Problem discovered:**

The system correctly removed the invented ID from the sources list, but the text of the answer still contained the invented recommendation.

This meant users could still see an unsupported title.

**Fix:**

I added a check that replaces unsupported IDs in the answer with `[not in catalogue - unverified]`.

I also added a test to make sure this behaviour works.

I manually checked:

- `/titles` filters and pagination.
- Invalid pagination limits returning 400.
- `/stats`.
- `/titles/{id}`.
- `/ask` returning 503 when no API key is configured.

**Performance measurements:**

- Index creation: approximately 32 seconds on 4 CPU cores.
- Vector search without filters: approximately 1.3 ms.
- Vector search with a filter: approximately 0.3 ms.
- Index size: approximately 9.5 MB.

---

## Stage 7: Tests and code quality

I created 16 offline tests covering the ingestion process, API and RAG pipeline.

**Ingestion tests:**

- Removing rows without titles and exact duplicates.
- Splitting multiple values into separate records.
- Removing empty values caused by trailing commas.
- Normalising dates, durations and ratings.
- Keeping missing values as `NULL`.

**API tests:**

- Exact and case-insensitive country filtering.
- Combining multiple filters.
- Pagination without overlapping or missing results.
- Invalid parameters returning 400.
- Unknown IDs returning 404.
- Correct statistics.

**RAG tests:**

- Making sure sources were included in the prompt.
- Removing and marking unsupported citations.
- Filtering by country and content type.
- Filter relaxation.
- Handling blank questions.
- Extracting query requirements and avoiding single-word name matches.

**Checking whether the tests were meaningful:**

I deliberately changed some code to introduce bugs, such as replacing exact country filtering with `LIKE` and removing citation verification.

I then ran the tests to confirm that they failed.

This helped verify that the tests were actually checking the expected behaviour.

**Final checks:**

- All 16 tests passed.
- `ruff check` passed.
- `ruff format --check` passed.
- A fresh Python 3.10 virtual environment successfully installed the pinned dependencies, ran ingestion and passed the tests.

---

## Stage 8: Adding the Makefile

I added a Makefile to make common project commands easier to run.

The main commands include:

- `make setup`
- `make run`
- `make ingest`
- `make index`
- `make test`
- `make lint`
- `make clean`

**Important decisions:**

- All commands use the Python installation inside `.venv`, avoiding accidental use of system Python.
- A stamp file tracks whether dependencies have already been installed.
- The database and vector index are treated as build targets, so they are only rebuilt when their source files change.
- Running `make setup` again does not unnecessarily rebuild everything.
- `make env` does not overwrite an existing `.env` file, protecting API keys.
- `make clean` removes generated files but keeps the virtual environment and `.env`.
- `make help` reads descriptions from the Makefile itself.

I tested the main commands, including setup, linting, testing, cleaning and checking that repeated setup did not trigger unnecessary rebuilds.

---

## Stage 9: Dashboard and real LLM testing

I added a dashboard under `api/static/` to make the application easier to explore.

It contains three main sections:

1. **Overview:** Statistics and charts about the Netflix catalogue.
2. **Ask the Catalogue:** A natural-language question interface.
3. **Title Browser:** A searchable catalogue with filters.

**Dashboard implementation:**

I chose plain HTML, CSS and JavaScript instead of adding a separate frontend framework.

The dashboard is served directly through FastAPI. This means the application can run from one server without a separate frontend deployment or additional CORS configuration.

The dashboard uses the same public API endpoints as other clients, which also makes it useful for manually testing the API.

**API changes:**

I extended `/stats` with additional information:

- Number of titles by rating.
- Top genres.
- Titles added by year.

I also added a `/health` endpoint to show whether the Q&A feature is configured.

These changes were covered by additional tests, bringing the total to 17.

**Security considerations:**

I used `textContent` instead of `innerHTML` when displaying API responses and LLM answers.

This ensures that content returned by the API is displayed as text rather than being interpreted as HTML or JavaScript.

Citations are displayed as clickable buttons only when their IDs exist in the verified sources list.

**Dashboard testing:**

I used a headless Chrome script to check that:

- The page loads without JavaScript errors.
- Example questions display answers correctly.
- Citation buttons open the details dialog.
- Filters and pagination work.
- Invalid release years are blocked before sending requests.
- Dark mode works correctly.

### Testing with the real LLM

I also tested the application using the real Groq model.

Some example results:

- An Indian comedy movie with a strong female lead returned relevant titles with citations.
- A Shah Rukh Khan movie search returned titles that actually featured him.
- An unrelated question about the capital of France was correctly refused.

**Problems found during testing:**

1. **Overly strict answers:** The model returned `NO_MATCH` for a Korean thriller series about revenge, even though relevant Korean crime thrillers existed. I adjusted the prompt to allow the closest matching titles while explaining what did not match.
2. **Unsupported descriptions:** After this change, the model started adding plot details that were not present in the dataset. I added a rule requiring descriptions to use only facts from the catalogue. The system then returned `NO_MATCH` again for the revenge question. I kept this behaviour because avoiding invented information was more important than always producing an answer.
3. **Markdown formatting:** The model sometimes returned bold Markdown text, which appeared as literal asterisks in the dashboard. I changed the prompt to request plain text with one title per line.
4. **Rate limits:** Groq's free tier returned HTTP 429 when several questions were asked quickly. I added error handling to return a clearer rate-limit message instead of exposing the raw error.

---

## Things to understand before the interview

The live interview may involve questions about specific lines of code and why they are needed.

These are the areas I want to be comfortable explaining without relying on notes.

### 1. Python and pandas

- `dtype=str` and `keep_default_na=False` in `read_csv`.
- Pandas string operations such as `.str`, `.where()` and `.isin()`.
- Boolean masks and operators such as `&`, `|` and `~`.
- `df.duplicated()` and how duplicate detection works.
- `pd.to_datetime()` and `errors="coerce"`.
- `@dataclass` and `field(default_factory=Counter)`.
- Why mutable default values should be avoided.
- `typing.Protocol` and structural typing.
- `functools.reduce()` and set operations.
- `zip(strict=True)`.
- `contextlib.closing` and SQLite connection management.

### 2. SQL and SQLite

- Database normalisation and why separate tables are used for countries and genres.
- Junction tables and relationships between tables.
- `EXISTS` versus `JOIN` when filtering titles.
- Database indexes and how they improve query performance.
- `EXPLAIN QUERY PLAN`.
- `COLLATE NOCASE`.
- Parameterised SQL and SQL injection prevention.
- `LIMIT` and `OFFSET` pagination.
- Read-only SQLite connections.
- `check_same_thread=False` and thread safety.

### 3. FastAPI

- Dependency injection using `Depends`.
- Dependencies that use `yield`.
- `Annotated` and `Query`.
- Pydantic models and input validation.
- Response models and field validators.
- Custom exception handlers.
- HTTP status codes and `HTTPException`.
- FastAPI's lifespan handler and application state.
- Difference between synchronous and asynchronous endpoints.
- How `TestClient` works and why tests use it as a context manager.

### 4. RAG and embeddings

- What embeddings are and how they represent text.
- Cosine similarity and why normalised vectors allow dot product to be used.
- Why the same embedding model must be used for documents and queries.
- `np.argpartition` versus `np.argsort`.
- When document chunking is needed.
- Bi-encoders versus cross-encoders.
- Keyword search versus vector search.
- Metadata filtering and hybrid retrieval.
- Hallucinations and grounding.
- Why prompt instructions alone cannot guarantee correct citations.
- Temperature and system/user messages.
- Recall@k and precision@k.
- How the system could scale using FAISS, HNSW, IVF or pgvector.

### 5. HTTP and error handling

- HTTP status codes used in the project: 200, 400, 404, 502 and 503.
- Difference between 502 and 503.
- Exception chaining using `raise ... from exc`.
- Why exceptions should not be silently ignored.
- Why outbound HTTP requests need timeouts.

### 6. Testing

- Pytest fixtures and `tmp_path`.
- The purpose of `conftest.py`.
- Difference between fakes and mocks.
- How dependency injection makes testing easier.
- Why tests should fail when the code is deliberately broken.

### 7. Makefile

- Targets and prerequisites.
- How Make decides whether a target needs rebuilding.
- `.PHONY` targets.
- Why Make recipes require tabs.
- Variables such as `$@`, `$$` and `?=`.
- Why each recipe line runs in a separate shell.
- Why the project uses `.venv/bin/python` directly.

### 8. Dashboard basics

- `fetch()` and `async/await`.
- Checking API responses using `response.ok`.
- Sending POST requests with JSON.
- Difference between `textContent` and `innerHTML`.
- Preventing XSS when displaying LLM output.
- DOM manipulation and event listeners.
- `URLSearchParams` and `FormData`.
- HTML dialogs and CSS variables.
- Dark mode using `prefers-color-scheme`.
- FastAPI `StaticFiles` and `FileResponse`.
- Why serving the frontend and backend from the same origin avoids CORS issues.

### 9. Practice for the live interview

I want to practise making small changes without relying on an AI coding assistant.

Some useful exercises:

- Add a genre filter to `/titles` using the existing database structure.
- Add minimum and maximum duration filters for movies.
- Explain when an endpoint should return 404 versus an empty list.
- Explain the candidate filtering logic in `rag/pipeline.py`.
- Explain how vector search works in `rag/index.py`.
- Debug a failing test by reading the traceback, reproducing the issue with a small input, fixing the problem and adding a regression test.

---

## Final note

The main goal of this project was to build a working Netflix catalogue search and Q&A system while following the assignment's engineering standards.

During development, I used AI assistance to speed up implementation, but I also tested different approaches, identified problems and refined the system based on the results.

This journal records that process, including the decisions, trade-offs and areas I still need to understand better.
