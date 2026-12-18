"""Central configuration, read from environment variables (and an optional .env file).

Every path, model name and key lives here so no other module hard-codes them.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent

CSV_PATH = Path(os.getenv("CSV_PATH", PROJECT_ROOT / "data" / "netflix_titles.csv"))
DB_PATH = Path(os.getenv("DB_PATH", PROJECT_ROOT / "data" / "netflix.db"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", PROJECT_ROOT / "data" / "index"))

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Any OpenAI-compatible chat endpoint works: Groq (default), OpenAI, or Ollama
# (http://localhost:11434/v1 with LLM_API_KEY set to any non-empty string).
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
