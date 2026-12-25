"""Ingest job: chunk resume.md and upsert into Postgres (or Azure Search / FAISS).

This is separate from the chat API. Run it when the resume file changes.

Usage (from repo root, venv active):
    python -m scripts.ingest
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO)

from app.rag.ingest import build_vectorstore  # noqa: E402


def main() -> None:
    build_vectorstore()
    print("Ingest complete. Resume chunks were upserted from data/resume.md.")


if __name__ == "__main__":
    main()
