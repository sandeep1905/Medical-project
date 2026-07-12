"""Prompt construction and grounded answer generation via a local Ollama LLM."""
import ollama

from src.config import OLLAMA_LLM_MODEL

SYSTEM_PROMPT = (
    "You are a medical information assistant. Answer the user's question "
    "using ONLY the information in the provided context passages. "
    "Cite the passage number(s) you used in square brackets, e.g. [1]. "
    "If the context does not contain enough information to answer, say "
    "\"I don't have enough verified information to answer that\" instead "
    "of guessing. Do not use outside knowledge. Be concise."
)


def build_context_block(hits):
    lines = []
    for i, hit in enumerate(hits, start=1):
        focus = hit["metadata"].get("focus", "")
        lines.append(f"[{i}] ({focus}) {hit['text']}")
    return "\n\n".join(lines)


def build_prompt(question, hits):
    context = build_context_block(hits)
    return (
        f"Context passages:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer (with citations like [1]):"
    )


def generate_answer(question, hits, model=OLLAMA_LLM_MODEL):
    prompt = build_prompt(question, hits)
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        options={"temperature": 0.1},
    )
    return response["message"]["content"]
