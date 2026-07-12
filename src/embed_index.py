"""Embed chunked passages with a local Ollama embedding model and persist
them to a local Chroma collection.

nomic-embed-text is trained with asymmetric task prefixes ("search_document"
for indexed passages vs "search_query" for queries at retrieval time) -
using the wrong prefix measurably hurts retrieval quality, so both this
module and retrieve.py apply the matching prefix.
"""
import json
import time

import chromadb
import ollama

from src.config import CHROMA_DIR, CHUNKS_FILE, COLLECTION_NAME, OLLAMA_EMBED_MODEL

BATCH_SIZE = 64
DOCUMENT_PREFIX = "search_document: "


def load_chunks():
    with open(CHUNKS_FILE) as f:
        return [json.loads(line) for line in f]


def embed_batch(texts):
    prefixed = [DOCUMENT_PREFIX + t for t in texts]
    response = ollama.embed(model=OLLAMA_EMBED_MODEL, input=prefixed)
    return response.embeddings


def main():
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks from {CHUNKS_FILE}")

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    client.delete_collection(COLLECTION_NAME) if COLLECTION_NAME in [c.name for c in client.list_collections()] else None
    collection = client.create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    start = time.time()
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        embeddings = embed_batch([c["text"] for c in batch])
        collection.add(
            ids=[c["chunk_id"] for c in batch],
            embeddings=embeddings,
            documents=[c["text"] for c in batch],
            metadatas=[
                {
                    "doc_id": c["doc_id"],
                    "focus": c["focus"],
                    "source": c["source"],
                    "url": c["url"],
                    "question": c["question"],
                    "qtype": c["qtype"],
                }
                for c in batch
            ],
        )
        done = min(i + BATCH_SIZE, len(chunks))
        elapsed = time.time() - start
        print(f"  indexed {done}/{len(chunks)} ({elapsed:.0f}s)", end="\r")

    print(f"\nIndexed {collection.count()} chunks into Chroma at {CHROMA_DIR} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
