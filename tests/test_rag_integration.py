"""End-to-end smoke tests against the real local stack (Ollama + Chroma).

These are skipped automatically if the index hasn't been built yet, so the
rest of the suite still runs cleanly on a fresh checkout before setup.
"""
import chromadb
import pytest

from src.config import CHROMA_DIR, COLLECTION_NAME
from src.rag import answer_question


def _index_available():
    if not CHROMA_DIR.exists():
        return False
    try:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        return COLLECTION_NAME in [c.name for c in client.list_collections()]
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _index_available(),
    reason="Chroma index not built yet - run scripts/download_data.py, then "
    "python -m src.ingest && python -m src.embed_index",
)


def test_answer_question_returns_grounded_answer_with_sources():
    result = answer_question("What are the symptoms of kidney stones?")
    assert result["answer"]
    assert len(result["sources"]) > 0
    assert all("url" in s for s in result["sources"])


def test_answer_question_refuses_out_of_domain_question():
    result = answer_question("What is the best programming language for web development?")
    lowered = result["answer"].lower()
    assert "don't have enough" in lowered or "do not have enough" in lowered
