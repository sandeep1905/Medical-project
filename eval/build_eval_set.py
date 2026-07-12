"""Build a held-out evaluation set: sampled in-domain questions (each with
a known correct source chunk group) plus a handful of out-of-domain
questions used to check that the assistant refuses instead of hallucinating.
"""
import json
import random

from src.config import CHUNKS_FILE, ROOT_DIR

EVAL_SET_FILE = ROOT_DIR / "eval" / "eval_set.jsonl"
N_IN_DOMAIN = 40
SEED = 42

OUT_OF_DOMAIN_QUESTIONS = [
    "What is the best programming language for web development?",
    "How do I change a flat tire on my car?",
    "What's a good recipe for chocolate chip cookies?",
    "Who won the last soccer World Cup?",
    "How do I file my income taxes?",
    "What is the capital of Australia?",
]


def load_chunks():
    with open(CHUNKS_FILE) as f:
        return [json.loads(line) for line in f]


def chunk_group_id(chunk_id: str) -> str:
    # chunk_id format is "{doc_id}-{qa_index}-{i}"; drop the trailing "-{i}"
    # to get the id shared by all chunks split from the same QA answer.
    return chunk_id.rsplit("-", 1)[0]


def main():
    chunks = load_chunks()

    # one representative chunk per QA pair: the first split ("-0")
    by_group = {chunk_group_id(c["chunk_id"]): c for c in chunks if c["chunk_id"].endswith("-0")}

    random.seed(SEED)
    sampled_keys = random.sample(list(by_group.keys()), N_IN_DOMAIN)

    records = []
    for key in sampled_keys:
        c = by_group[key]
        records.append(
            {
                "question": c["question"],
                "type": "in_domain",
                "expected_group_id": key,
                "expected_focus": c["focus"],
                "reference_answer": c["text"],
            }
        )

    for q in OUT_OF_DOMAIN_QUESTIONS:
        records.append(
            {
                "question": q,
                "type": "out_of_domain",
                "expected_group_id": None,
                "expected_focus": None,
                "reference_answer": None,
            }
        )

    with open(EVAL_SET_FILE, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    print(f"Wrote {len(records)} eval examples ({N_IN_DOMAIN} in-domain, {len(OUT_OF_DOMAIN_QUESTIONS)} out-of-domain) to {EVAL_SET_FILE}")


if __name__ == "__main__":
    main()
