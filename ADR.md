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

- Expand past the 5-collection subset to the full MedQuAD set now that the
  pipeline and eval harness are proven out.
- Swap the faithfulness judge to a stronger model (or a commercial API) to
  reduce judge noise - a 3B model judging a 3B model's output is a real
  limitation of the current eval.
- Multi-turn conversation support (currently every question is answered
  independently, with no memory of prior turns).

### Reranking

Right now, retrieval works in one single step: turn the question into
numbers, and grab the 5 chunks whose numbers are mathematically closest.
That's fast, but "closest in number-space" isn't always the same as
"actually the best match" - two chunks about the same disease can have
very similar numbers even if only one of them actually answers the
question asked.

Reranking adds a second, more careful step. First, cast a wider net -
grab a larger batch (say, top 20) using the same fast number-comparison
as today. Then, run a slower but smarter model (a cross-encoder) that
looks at the actual question text *and* each candidate passage's text
together, side-by-side, and re-scores how well each one really answers
the question. Only the best few after this re-scoring get sent to the AI
model to write the answer. It's slower per question, but only slightly -
it's re-checking 20 candidates, not searching the whole database again.

**Example**: "How to diagnose Adult Non-Hodgkin Lymphoma?" is a real
question from the eval set where retrieval found the right disease but
missed the exact "how is it diagnosed" chunk in the top 5 (`hit_at_k:
False` in `eval/report_quick.md`) - some other chunk about the same
disease ranked higher by pure number-similarity, even though it wasn't
the chunk that actually answers the question. If retrieval first grabbed
a wider top-20 net instead of stopping at 5, the correct "diagnosis"
chunk would likely be in there somewhere - just not near the top. A
reranker reading the real question text against all 20 candidates is much
better at spotting "this one specifically talks about diagnosis" than
plain number-similarity is, and would be likely to push the right chunk
back up into the final top 5.

### Caching

The same handful of questions get asked over and over in an FAQ tool
("what are the symptoms of X", "how is Y diagnosed"). Right now, every
question - even a repeat one - redoes the same two slow steps: turning the
question into numbers (embedding) and asking the AI model to write a full
answer. A cache just means: remember the result the first time, and reuse
it instead of redoing the work if the same question comes in again.

Turning a question into numbers always gives the exact same result, so
that part is completely safe to cache. Generating the answer is *almost*
the same every time but not 100% identical, since the model has a small
amount of randomness built in (`temperature=0.1` in `src/generate.py`). So
caching the final answer trades a little bit of "the answer is worded
slightly differently each time" for a lot of speed - a fine trade for a
repeat-FAQ tool, where instant answers matter more than tiny wording
variety. A simple approach: store answers in a small local file (like
sqlite), keyed by the question text.

One catch: this only works while the underlying medical data stays the
same. If that data ever got updated, old cached answers would need to be
cleared out first, or the tool could keep serving outdated information.

**Example**: In the live demo, asking "What are the symptoms of kidney
stones?" took about 20-30 seconds - embedding the question, searching
Chroma, then waiting for `llama3.2` to write the full answer. That's a
very common question a real hotline would get asked constantly. With a
cache: the *first* person to ask it still waits ~20-30 seconds, but every
person after that gets the stored answer back in a fraction of a second,
instead of making the AI model redo the exact same work it already did.

### Self-RAG

Right now, the system grabs the top 5 matching pieces of text and hands
all 5 to the AI model, with no check on whether each piece is actually
useful. Self-RAG (Asai et al., 2023) is the idea of making the model check
its own work at each step instead: "is this piece of text actually
relevant to the question?", "does my answer actually match what the text
says?", "should I search again because what I found isn't good enough?" -
rather than just answering from whatever got retrieved, good or bad.

Here's why this matters for this specific project: in the eval results,
some questions retrieved the right *topic* but not the exact right
paragraph within it. And on questions where it *did* find the exact right
paragraph, only 1 of the 5 retrieved pieces was actually the correct one -
the other 4 were just extra noise handed to the model anyway. That's the
real gap: **the system has no way to tell which of the 5 pieces is
actually good before it starts writing the answer.** Self-RAG's checking
step would fix exactly that - look at each piece first, throw out the
useless ones, then answer using only what's left.

What's built today is a much simpler stand-in for this idea: I just told
the model, in its instructions, to say "I don't know" if the text isn't
good enough. That's a hopeful instruction, not an actual check - the model
isn't scoring anything, it's just following a rule. A real Self-RAG setup
needs either a specially trained model, or an extra AI call that scores
each piece of text before it's used to answer - real added work, which is
why it's future work and not part of this submission.

**Example 1 (a real question from the eval set)**: "What is the outlook
for Leigh's Disease?" retrieved 5 chunks, all correctly about Leigh's
Disease, but only 1 of them (rank 1) was actually about the *prognosis* -
the other 4 were likely about causes, symptoms, or treatment for the same
disease. Right now, all 5 get handed to the model together, and it has to
figure out on its own which parts are actually relevant to "outlook."
With Self-RAG, a checking step would look at each of the 5 chunks first,
keep only the 1 that actually discusses prognosis, and generate the
answer from just that - lowering the chance the model blends in
unrelated details from the other 4 chunks.

**Example 2 (an out-of-domain question)**: for "How do I change a flat
tire on my car?", the system still retrieves 5 chunks (about diabetes,
bladder control, etc., since it must return *something*), and it only
avoids a wrong answer because the model's instructions tell it to notice
none of them fit and refuse. With Self-RAG, the checking step would score
all 5 chunks as "not relevant" *before* generation even starts - meaning
the system could refuse immediately based on that check, instead of
relying on the model to catch it on its own inside a free-text answer.
That's a more reliable safety net than a single instruction in the prompt.
