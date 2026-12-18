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
make run       # starts the API on http://127.0.0.1:8000
make check     # ruff + pytest
make help      # every command
```

`make run` rebuilds the database or index only if they're missing or older than the
CSV / code that produces them. `make clean` deletes generated files.

### By hand

```bash
python ingest.py                   # CSV -> data/netflix.db, prints a cleaning report
python -m rag.build_index          # embeds every title -> data/index/ (~30 s on CPU, first run downloads ~90 MB model)
uvicorn api.main:app --reload      # API on http://127.0.0.1:8000, docs at /docs
```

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
pytest                             # 16 tests, offline, ~1 s (fake embedder + fake LLM)
ruff check . && ruff format --check .
```

## Known limitations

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
- **The LLM was only tested end to end against a local stand-in server**, plus unit tests
  with a fake. Answer quality depends on the model you configure.
- `release_year` for TV shows looks like the year of the latest season, not the first
  (e.g. *Arrested Development* is listed as 2019). It is stored as given.
- The index must be rebuilt (`python -m rag.build_index`) every time `ingest.py` runs.
