"""Query-time retrieval against the local Chroma index."""
import chromadb
import ollama

from src.config import CHROMA_DIR, COLLECTION_NAME, OLLAMA_EMBED_MODEL, TOP_K

QUERY_PREFIX = "search_query: "

_client = None
_collection = None


def get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = _client.get_collection(COLLECTION_NAME)
    return _collection


def embed_query(query: str):
    response = ollama.embed(model=OLLAMA_EMBED_MODEL, input=QUERY_PREFIX + query)
    return response.embeddings[0]


def retrieve(query: str, top_k: int = TOP_K):
    collection = get_collection()
    query_embedding = embed_query(query)
    result = collection.query(query_embeddings=[query_embedding], n_results=top_k)

    hits = []
    for i in range(len(result["ids"][0])):
        hits.append(
            {
                "chunk_id": result["ids"][0][i],
                "text": result["documents"][0][i],
                "distance": result["distances"][0][i],
                "metadata": result["metadatas"][0][i],
            }
        )
    return hits
