import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
CHROMA_DIR = ROOT_DIR / "data" / "chroma"
CHUNKS_FILE = DATA_PROCESSED_DIR / "chunks.jsonl"

MEDQUAD_DIR = DATA_RAW_DIR / "MedQuAD"
MEDQUAD_COLLECTIONS = [
    "1_CancerGov_QA",
    "5_NIDDK_QA",
    "6_NINDS_QA",
    "7_SeniorHealth_QA",
    "9_CDC_QA",
]

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_LLM_MODEL = os.environ.get("OLLAMA_LLM_MODEL", "llama3.2")
OLLAMA_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")

COLLECTION_NAME = "medquad"
TOP_K = int(os.environ.get("TOP_K", "5"))

# Chunking (approx words, used as a proxy for tokens)
CHUNK_SIZE_WORDS = 280
CHUNK_OVERLAP_WORDS = 40
