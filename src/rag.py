"""End-to-end RAG orchestration: retrieve -> generate."""
from src.config import TOP_K
from src.generate import generate_answer
from src.retrieve import retrieve


def answer_question(question: str, top_k: int = TOP_K):
    hits = retrieve(question, top_k=top_k)
    answer = generate_answer(question, hits)
    return {
        "question": question,
        "answer": answer,
        "hits": hits,
        "sources": [
            {
                "rank": i + 1,
                "focus": h["metadata"]["focus"],
                "url": h["metadata"]["url"],
                "similarity": round(1 - h["distance"], 3),
            }
            for i, h in enumerate(hits)
        ],
    }
