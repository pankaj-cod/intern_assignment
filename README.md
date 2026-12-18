# Netflix Catalogue Q&A

Structured search and grounded natural-language Q&A over the 2019 Netflix catalogue.
`ingest.py` cleans the CSV into SQLite, a FastAPI app serves `/titles`, `/stats` and
`/ask`, and `/ask` uses a small RAG pipeline (rule-based filters + local embeddings +
an LLM) that only returns titles it can cite from the catalogue.

Design decisions and trade-offs are in [NOTES.md](NOTES.md). The build log is in
[JOURNAL.md](JOURNAL.md).

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then put your Groq API key in LLM_API_KEY
```

A free Groq key comes from https://console.groq.com/keys. Any OpenAI-compatible
endpoint works instead (OpenAI, or Ollama at `http://localhost:11434/v1`): set
`LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` in `.env`.

## How to run

### With make (macOS / Linux)

```bash
make setup     # creates .venv, installs deps, creates .env, runs ingest + builds the index
               # then put your key in .env (LLM_API_KEY=...)
make run       # starts the API + dashboard on http://127.0.0.1:8000
make open      # (in a second terminal) opens the dashboard in your browser
make check     # ruff + pytest
make help      # every command
```

`make run` rebuilds the database or index only if they're missing or older than the
CSV / code that produces them. `make clean` deletes generated files.

### By hand

```bash
python ingest.py                   # CSV -> data/netflix.db, prints a cleaning report
python -m rag.build_index          # embeds every title -> data/index/ (~30 s on CPU, first run downloads ~90 MB model)
uvicorn api.main:app --reload      # dashboard at http://127.0.0.1:8000, API docs at /docs
```

### Dashboard

Open http://127.0.0.1:8000 once the server is running. It is a single static page
(`api/static/`, plain HTML/CSS/JS, no build step) that only uses the public endpoints:

- **Overview:** totals, top 10 countries, top 10 genres, titles added per year
  (`GET /stats`). Each chart has a "Show as table" view.
- **Ask the catalogue:** `POST /ask`. Shows the answer with clickable `[show_id]`
  citations, the source titles, and which filters the question triggered.
- **Browse titles:** `GET /titles` with the same filters and pagination as the API.
  Click any row or source to see the full title (`GET /titles/{show_id}`).

The header shows whether Q&A is configured (`GET /health`).

Example requests:

```bash
curl "http://127.0.0.1:8000/titles?country=India&type=Movie&limit=5"
curl "http://127.0.0.1:8000/titles/81145628"
curl "http://127.0.0.1:8000/stats"
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Suggest me a comedy movie from India with a strong female lead"}'
```

`/titles` filters: `country`, `release_year`, `type` (`Movie` or `TV Show`), `rating`;
pagination with `limit` (1-100, default 20) and `offset`. Bad input returns 400.

`/ask` returns `answer`, `sources` (the `show_id` and title of every title the answer
cites) and `filters_applied` (the constraints detected in the question). If Q&A
isn't configured (no API key or no index) it returns 503; if the LLM
provider fails it returns 502.

## How to test

```bash
make check                         # or, by hand:
pytest                             # 17 tests, offline, ~1 s (fake embedder + fake LLM)
ruff check . && ruff format --check .
```

## Known limitations

- **Groq's free tier rate-limits quickly.** A burst of questions gets HTTP 429; `/ask`
  then returns 502 with "LLM rate limit reached, try again in a minute".
- **The LLM sometimes refuses close matches.** "Korean thriller series about revenge"
  can return "no match" because no description mentions revenge. The prompt asks it to
  stick to facts in the entries, and that trade-off is deliberate.

- **Query understanding is rule-based.** Countries, movie/show, a fixed list of genre
  keywords and 2-4 word cast/director names are detected with regex and lookups.
  Misspellings ("Shahrukh Khan"), unlisted demonyms, and negations ("not a horror")
  are not understood.
- **`all-MiniLM-L6-v2` is a small model.** It still matches on surface words in titles
  (a query containing "stranger" pulls in titles named "Stranger"). The parser removes
  the country and people words before embedding to reduce this.
- **No relevance threshold.** Off-topic questions still retrieve 8 titles; we rely on
  the LLM replying `NO_MATCH` and on citation checking to refuse.
- **No conversation memory**: every `/ask` is independent.
- **Answer quality depends on the LLM.** It was checked by hand with `openai/gpt-oss-20b` on
  Groq on a handful of questions, not with a proper evaluation set.
- `release_year` for TV shows looks like the year of the latest season, not the first
  (e.g. *Arrested Development* is listed as 2019). It is stored as given.
- The index must be rebuilt (`python -m rag.build_index`) every time `ingest.py` runs.
