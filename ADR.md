# Architecture Decision Record: Medical FAQ RAG Assistant

**Status**: Accepted
**Date**: 2026-07-12

## Context

Support hotlines and nurse lines field a large volume of repetitive medical
questions (symptoms, causes, treatment options, prevention). The goal is a
system that answers these questions using only verified medical content,
because the primary risk in this domain is not "the answer is unhelpful" but
"the answer is confidently wrong" - an LLM inventing a plausible-sounding
but false medical claim. This ADR documents the decisions made to build a
locally-runnable assistant that optimizes for **faithfulness** (answers
traceable to a real, citable source) over answer fluency or breadth.

---

## Decision 1: RAG-First over Agentic Workflow

**Decision**: Build a single-hop retrieval-augmented generation pipeline,
not a multi-step agent.

**Alternatives considered**: An agentic approach (plan -> retrieve -> maybe
call a second tool -> synthesize) would demonstrate more "agent" mechanics,
but this problem doesn't need multiple tools or multi-step planning - it's
fundamentally one lookup-and-answer operation. Reaching for an agent
framework here would be solving a problem the task doesn't have.

**Consequences**: Simpler system, easier to evaluate with standard RAG
metrics (faithfulness, context precision/recall), and a better fit for a
small time budget. Trade-off: doesn't demonstrate multi-step tool-use or
planning, which would matter for a more complex, multi-source task.

---

## Decision 2: Local models via Ollama (LLM + embeddings), not a commercial API

**Decision**: `llama3.2` (3B) for generation, `nomic-embed-text` for
embeddings, both served locally through Ollama.

**Alternatives considered**:
- **Commercial API (OpenAI/Anthropic)**: explicitly allowed per the
  assignment FAQ, and would likely give higher answer quality and more
  reliable faithfulness-judge scoring. Rejected for this submission because
  the "runs locally on a standard laptop" constraint is easiest to satisfy
  fully offline, with zero per-query cost and no API key/billing setup
  required to run the demo.
- **sentence-transformers for embeddings**: a common default, but it pulls
  in `torch` as a dependency (multi-GB). Using Ollama for embeddings too
  meant the only two runtime dependencies are `chromadb` and `ollama`.

**Consequences**: Answer quality and reasoning depth are capped by a 3B
model - visible in the eval results (see below). This is a real, acknowledged
trade-off, not an oversight: the design bets that retrieval quality carries
most of the answer quality, and a small model is "good enough" for
templated grounded answering. If this were headed to production, swapping
in a commercial API is a one-line config change (`OLLAMA_LLM_MODEL` env
var), not a redesign.

---

## Decision 3: Chroma for the vector store

**Decision**: Chroma, embedded and persisted to local disk.

**Alternatives considered**:
- **FAISS**: faster for very large corpora, but has no built-in metadata
  storage/filtering - you manage IDs and metadata yourself in a side
  structure. Overkill machinery for ~6,600 vectors.
- **A hosted vector DB (Pinecone, Weaviate Cloud, etc.)**: adds network
  dependency and an account/API key, working against the "standard
  laptop, fully local" goal.

**Consequences**: Chroma requires zero server setup and stores metadata
(source URL, focus/topic, question) alongside each vector, which the
generation step needs for citations. At this corpus size (~6,600 chunks),
Chroma's default HNSW index has no measurable performance downside. This
would need to be revisited if the corpus grew to millions of chunks.

---

## Decision 4: Chunking strategy - word-count sliding window with overlap

**Decision**: Most MedQuAD answers stay as a single chunk (they're already
short, focused paragraphs by construction). Longer answers are split with a
280-word window and 40-word overlap.

**Reasoning**: This decision came from actually looking at the data, not a
default. MedQuAD answers range from one sentence to several paragraphs.
Fixed-size chunking without checking the source data risks either
fragmenting short answers unnecessarily (hurting retrieval precision by
diluting a coherent answer across chunks) or leaving long answers as one
oversized chunk (hurting retrieval precision by burying the specific
relevant sentence in a large, topically-diluted block). The word-count
window bounds worst-case chunk size while the overlap prevents a sentence
from being cut in half across the chunk boundary, which would otherwise
lose context on either side of the cut.

**Alternatives considered**: Semantic/embedding-based chunking (splitting
on topic-shift boundaries detected by a model) is more sophisticated but
adds a dependency and a non-trivial tuning surface for a dataset where
most answers don't need splitting at all. Rejected as over-engineering for
this corpus.

---

## Decision 5: Custom Python pipeline, not LangChain/LlamaIndex

**Decision**: Hand-written retrieval + prompt-construction + generation
code (`src/retrieve.py`, `src/generate.py`, `src/rag.py`), no RAG
framework.

**Alternatives considered**: LangChain or LlamaIndex would reduce
boilerplate (a retriever + chain in a few lines) and are explicitly listed
as acceptable in the assignment.

**Why custom instead**: The actual pipeline is four steps - embed the
query, similarity-search Chroma, build a prompt, call the LLM. That's
small enough to write directly, and doing so keeps every step inspectable
and directly testable (see `tests/test_generate_prompt.py`, which asserts
on the literal prompt string a framework's abstraction would hide behind
an object). For a pipeline this size, a framework adds an abstraction
layer without saving meaningful code, and makes debugging (e.g. "why did
this citation format break") a matter of reading framework internals
instead of my own four functions. This is a deliberate reversal of my
default position - frameworks are usually worth it once retrieval gets
more complex (multi-source, query rewriting, reranking); this project
isn't there yet.

---

## Decision 6: Streamlit UI, kept intentionally minimal

**Decision**: One page, one text input, one button, answer + sources
below. `streamlit_app.py` is a thin wrapper that imports and calls
`src/rag.py:answer_question()` - it contains no RAG logic itself.

**Reasoning**: The assignment explicitly deprioritizes frontend work. A
UI was still useful to demo the system interactively, so Streamlit is the
lowest-effort way to get a usable interface without spending review-worthy
time on it.

---

## Evaluation results and what they show

Running `python -m eval.evaluate --quick` (5 in-domain + 2 out-of-domain
held-out questions) produced:

| Metric | Value | What it means here |
|---|---|---|
| hit@k (retrieval) | 0.4 | The exact source chunk was in the top-5 for 2/5 questions |
| context precision | 0.08 | Of the 5 retrieved chunks, a small fraction match the exact expected chunk group |
| faithfulness (LLM-judge) | 0.7 | Generated answers were mostly, not fully, supported by retrieved context |
| answer relevance | 0.79 | Cosine similarity between question and generated answer |
| answer similarity to reference | 0.82 | Cosine similarity between generated and reference answer |
| correct refusal rate (out-of-domain) | 1.0 | Both out-of-domain questions were correctly refused, not hallucinated |
| incorrect refusal rate (in-domain) | 0.0 | No in-domain question was wrongly refused |

**An honest note on hit@k**: on manual inspection, several "misses" weren't
retrieval failures in the way the number suggests - the system retrieved
the *correct document/topic* (e.g. the right disease's page) but a
*different question's chunk* within that same document (e.g. "what are
the risk factors" instead of "what is the outlook"). The metric is
intentionally strict (exact source-chunk match) because it's cheap and
deterministic, but it means the raw number understates real-world
usefulness for topically-adjacent questions. This is exactly the kind of
result an eval suite is supposed to surface - a number worth investigating,
not just reporting.

The refusal behavior (rows 6-7) is the result I'd weight most heavily for
this specific business problem: it directly measures whether the system
avoids the worst-case failure (confidently answering something it has no
grounding for).

---

## What I'd add next

- A cross-encoder reranking stage after the initial top-k retrieval, to
  improve precision without re-architecting retrieval (see context
  precision result above).
- Expand past the 5-collection subset to the full MedQuAD set now that the
  pipeline and eval harness are proven out.
- Swap the faithfulness judge to a stronger model (or a commercial API) to
  reduce judge noise - a 3B model judging a 3B model's output is a real
  limitation of the current eval.
- Multi-turn conversation support (currently every question is answered
  independently, with no memory of prior turns).

### Caching

For an FAQ-style assistant, the same handful of questions ("what are the
symptoms of X", "how is Y diagnosed") get asked repeatedly, and both
expensive calls in the pipeline - `embed_query()` in `src/retrieve.py` and
`generate_answer()` in `src/generate.py` - are pure functions of their
input text. Wrapping both in a simple cache (keyed on the normalized
question string, backed by something as lightweight as a local sqlite
table or `diskcache`) would cut repeat-question latency to near zero
without touching the retrieval or generation logic itself. This is safe
here specifically because the knowledge base is static within a run - if
the underlying MedQuAD index were updated on a schedule, the cache would
need an invalidation strategy tied to index version, not just question
text.

### Self-RAG

Self-RAG (Asai et al., 2023) makes retrieval a self-critiquing loop
instead of a fixed one-shot step: the model emits reflection judgments at
each stage - "is this retrieved passage actually relevant to the
question?", "does my draft claim actually get supported by the passage I
cited?", "should I retrieve again because what I have isn't enough?" -
instead of just generating from whatever the retriever handed it.

This would target a failure mode the eval suite already surfaced: several
"misses" in `eval/report_quick.md` (e.g. the Laryngeal Cancer and
Non-Hodgkin Lymphoma questions) were cases where retrieval found the right
*document* but the wrong *sub-chunk* within it, and context precision was
low (0.08) even on hits - meaning several of the top-k chunks returned
alongside the correct one weren't actually relevant. A relevance-filtering
step before generation (discard retrieved chunks the model judges
irrelevant) or a support-checking step after generation (does each claim
trace back to a specific retrieved sentence, and if not, re-retrieve or
refuse) would directly address that.

What's in this submission today is a much cruder proxy for that idea: the
system prompt asks the model to refuse when the retrieved context is
insufficient, which is a single free-text instruction rather than a
separate, checkable reflection step with its own pass/fail signal. A real
implementation needs either a model fine-tuned with explicit reflection
tokens (the original paper's approach) or a second LLM call acting as a
dedicated relevance/support classifier plus a conditional re-retrieval
loop - a meaningfully bigger scope than a prompt tweak, which is why it's
future work rather than something built into this submission.
