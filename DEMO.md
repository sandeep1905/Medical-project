# Demo

A few real runs of the app - these are actual outputs from the local
pipeline (`llama3.2` + `nomic-embed-text` + Chroma), not hand-written
examples.

## Running it

```bash
streamlit run streamlit_app.py
```

Then open the browser tab it starts, type a question, click Ask.

## Example 1: In-domain question, answered with citations

**Question**: "What are the symptoms of kidney stones?"

**Answer**:

> According to passages [1], [2], and [3], the symptoms of kidney stones include:
> - Pain while urinating
> - Seeing blood in the urine
> - Feeling a sharp pain in the back or lower abdomen
> - Nausea and vomiting with the pain (in some cases)
> - In children, small stones that pass easily through the urinary tract may not have symptoms at all.
>
> Note: Passage [4] also lists similar symptoms for UTIs and kidney stones, but these are not exclusive to kidney stones.

**Sources shown in the UI**:

| # | Source | Similarity | URL |
|---|---|---|---|
| 1 | Kidney Stones in Adults | 0.867 | niddk.nih.gov/.../kidney-stones-in-adults/facts.aspx |
| 2 | Kidney Stones in Children | 0.846 | niddk.nih.gov/.../kidney-stones-in-children/facts.aspx |
| 3 | What I need to know about Kidney Stones | 0.843 | niddk.nih.gov/.../kidney-stones-in-adults/ez.aspx |
| 4 | Medullary Sponge Kidney | 0.837 | niddk.nih.gov/.../medullary-sponge-kidney-msk |
| 5 | What I need to know about Kidney Stones | 0.822 | niddk.nih.gov/.../kidney-stones-in-adults/ez.aspx |

What's worth noticing here: the model didn't just parrot passage [1] - it
noticed passage [4] (about a different kidney condition) has overlapping
but not identical symptoms, and called that out instead of blending it in
as if it were kidney-stone-specific. That's the grounding instruction doing
its job, not something I scripted for this specific question.

## Example 2: In-domain, correctly ranked source (from the eval set)

**Question**: "What is the outlook for Leigh's Disease?"

**Answer** (truncated):

> According to passage [1], the prognosis for individuals with Leigh's disease is poor, especially those who lack mitochondrial complex IV activity or have pyruvate dehydrogenase deficiency. However, those with partial deficiencies may live to be 6 or 7 years of age, and some have survived to their mid-teenage years.

This one retrieved the exact source chunk at rank 1 (`hit_at_k: True`,
`mrr: 1.0` in `eval/report_quick.md`) and scored 0.75 on the faithfulness
judge - the answer sticks closely to what's actually in the source
passage rather than adding anything.

## Example 3: In-domain, right topic but a near-miss on the eval metric

**Question**: "How to diagnose Gastroparesis?"

**Answer** (truncated):

> To diagnose Gastroparesis, a physical exam, medical history, blood tests, tests to rule out blockage or structural problems in the GI tract, and gastric emptying tests are performed...

This one is worth including because it shows a real limitation surfaced by
the eval suite: the *topic* (Gastroparesis) was retrieved correctly, and
the answer itself is accurate and well-grounded - but on other questions
in the same eval run (e.g. the Laryngeal Cancer and Non-Hodgkin Lymphoma
questions), retrieval pulled the right *document* but a different
*sub-question's chunk* from within it, which the strict `hit_at_k` metric
counts as a miss even though the document-level retrieval was correct. See
`ADR.md` for the fuller discussion of what this means for the metric.

## Example 4: Out-of-domain question - correct refusal, not a hallucination

**Question**: "How do I change a flat tire on my car?"

**Answer**:

> I don't have enough verified information to answer that question. The provided context passages are related to type 2 diabetes prevention and management, bladder control, and general health tips, but they do not contain any information about changing a flat tire or automotive maintenance.

This is the behavior the whole "faithfulness-first" design is for: instead
of the retriever returning irrelevant chunks and the model politely
answering anyway, the system notices the retrieved context has nothing to
do with the question and says so - and even explains *what* the (wrong)
retrieved context was about, which is a nice transparency side effect of
the grounding prompt.

## Running the eval yourself

```bash
python -m eval.build_eval_set     # only needed once, or to resample
python -m eval.evaluate --quick   # 5 in-domain + 2 out-of-domain, a few minutes
python -m eval.evaluate           # full ~46-question set, longer
```

Output goes to `eval/report_quick.md` (or `eval/report.md` for the full
run) with per-question metrics plus the aggregate summary shown in
`ADR.md`.
