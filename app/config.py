from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
SEED_DIR = BASE_DIR / "seed_docs"
DB_PATH = DATA_DIR / "uniguide.db"
STATIC_DIR = BASE_DIR / "static"

for _d in (DATA_DIR, UPLOAD_DIR, SEED_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def get_gemini_api_key() -> str:
    return os.getenv("GEMINI_API_KEY", "").strip()


GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip()
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash").strip()
SECRET_KEY = os.getenv("UNIGUIDE_SECRET_KEY", "uniguide-dev-secret-change-in-production").strip()

RAG_CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "900"))
RAG_CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "6"))
RAG_MIN_SIMILARITY = float(os.getenv("RAG_MIN_SIMILARITY", "0.42"))
