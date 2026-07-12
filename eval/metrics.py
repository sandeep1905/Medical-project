"""Evaluation metrics.

Context precision/recall are computed deterministically since the eval set
is built from questions whose true source chunk is known (see
build_eval_set.py). Faithfulness uses the local LLM as a judge; answer
relevance uses embedding cosine similarity - both stay fully local.
"""
import re

import numpy as np
import ollama

from src.config import OLLAMA_EMBED_MODEL, OLLAMA_LLM_MODEL

REFUSAL_MARKERS = ("don't have enough", "do not have enough", "cannot answer", "i don't know")


def chunk_group_id(chunk_id: str) -> str:
    # inverse of the "-{i}" suffix added by ingest.split_into_chunks
    return chunk_id.rsplit("-", 1)[0]


def hit_at_k(hits, expected_group_id):
    if expected_group_id is None:
        return None
    return any(chunk_group_id(h["chunk_id"]) == expected_group_id for h in hits)


def mrr(hits, expected_group_id):
    if expected_group_id is None:
        return None
    for rank, h in enumerate(hits, start=1):
        if chunk_group_id(h["chunk_id"]) == expected_group_id:
            return 1.0 / rank
    return 0.0


def context_precision(hits, expected_group_id):
    if expected_group_id is None or not hits:
        return None
    relevant = sum(1 for h in hits if chunk_group_id(h["chunk_id"]) == expected_group_id)
    return relevant / len(hits)


def is_refusal(answer: str) -> bool:
    lowered = answer.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def embed(text: str):
    response = ollama.embed(model=OLLAMA_EMBED_MODEL, input=text)
    return np.array(response.embeddings[0])


def cosine_similarity(a, b) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def answer_relevance(question: str, answer: str) -> float:
    return cosine_similarity(embed(question), embed(answer))


def answer_similarity_to_reference(answer: str, reference):
    if reference is None:
        return None
    return cosine_similarity(embed(answer), embed(reference))


FAITHFULNESS_PROMPT = """You are grading whether an AI-generated answer is faithful to the given source context, i.e. every factual claim in the answer is supported by the context (no invented facts).

Context:
{context}

Answer to grade:
{answer}

Score the answer's faithfulness to the context on a scale from 1 (mostly unsupported or invented claims) to 5 (fully supported by the context). Respond with ONLY the integer score, nothing else."""


def faithfulness(answer: str, hits, model=OLLAMA_LLM_MODEL) -> float:
    context = "\n\n".join(h["text"] for h in hits)
    prompt = FAITHFULNESS_PROMPT.format(context=context, answer=answer)
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.0},
    )
    text = response["message"]["content"]
    match = re.search(r"[1-5]", text)
    score = int(match.group()) if match else 3
    return (score - 1) / 4
