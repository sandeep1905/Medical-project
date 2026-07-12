"""Run the eval set through the RAG pipeline and produce a metrics report.

Usage:
    python -m eval.evaluate            # full ~46-question eval set
    python -m eval.evaluate --quick    # fast 5-question sample, for quick iteration
"""
import argparse
import json
import statistics as stats

from eval.metrics import (
    answer_relevance,
    answer_similarity_to_reference,
    context_precision,
    faithfulness,
    hit_at_k,
    is_refusal,
    mrr,
)
from src.config import ROOT_DIR, TOP_K
from src.generate import generate_answer
from src.retrieve import retrieve

EVAL_SET_FILE = ROOT_DIR / "eval" / "eval_set.jsonl"
REPORT_JSON = ROOT_DIR / "eval" / "report.json"
REPORT_MD = ROOT_DIR / "eval" / "report.md"
QUICK_REPORT_JSON = ROOT_DIR / "eval" / "report_quick.json"
QUICK_REPORT_MD = ROOT_DIR / "eval" / "report_quick.md"

QUICK_N_IN_DOMAIN = 5
QUICK_N_OUT_OF_DOMAIN = 2


def load_eval_set():
    with open(EVAL_SET_FILE) as f:
        return [json.loads(line) for line in f]


def select_quick_sample(records):
    in_domain = [r for r in records if r["type"] == "in_domain"][:QUICK_N_IN_DOMAIN]
    out_of_domain = [r for r in records if r["type"] == "out_of_domain"][:QUICK_N_OUT_OF_DOMAIN]
    return in_domain + out_of_domain


def evaluate_record(record):
    question = record["question"]
    hits = retrieve(question, top_k=TOP_K)
    answer = generate_answer(question, hits)

    result = {
        "question": question,
        "type": record["type"],
        "answer": answer,
        "top_source": hits[0]["metadata"]["focus"] if hits else None,
    }

    if record["type"] == "in_domain":
        expected = record["expected_group_id"]
        result["hit_at_k"] = hit_at_k(hits, expected)
        result["mrr"] = mrr(hits, expected)
        result["context_precision"] = context_precision(hits, expected)
        result["faithfulness"] = faithfulness(answer, hits)
        result["answer_relevance"] = answer_relevance(question, answer)
        result["answer_similarity_to_reference"] = answer_similarity_to_reference(
            answer, record["reference_answer"]
        )
        result["incorrect_refusal"] = is_refusal(answer)
    else:
        result["correctly_refused"] = is_refusal(answer)

    return result


def aggregate(results):
    in_domain = [r for r in results if r["type"] == "in_domain"]
    out_of_domain = [r for r in results if r["type"] == "out_of_domain"]

    def avg(key, records):
        values = [r[key] for r in records if r.get(key) is not None]
        return round(stats.mean(values), 3) if values else None

    return {
        "n_in_domain": len(in_domain),
        "n_out_of_domain": len(out_of_domain),
        "hit_at_k": avg("hit_at_k", in_domain),
        "mrr": avg("mrr", in_domain),
        "context_precision": avg("context_precision", in_domain),
        "faithfulness": avg("faithfulness", in_domain),
        "answer_relevance": avg("answer_relevance", in_domain),
        "answer_similarity_to_reference": avg("answer_similarity_to_reference", in_domain),
        "incorrect_refusal_rate": avg("incorrect_refusal", in_domain),
        "correct_refusal_rate": avg("correctly_refused", out_of_domain),
    }


def write_report(results, summary, report_json, report_md):
    with open(report_json, "w") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)

    lines = ["# Evaluation Report", "", "## Summary", ""]
    for k, v in summary.items():
        lines.append(f"- **{k}**: {v}")
    lines += ["", "## Per-question results", ""]
    for r in results:
        lines.append(f"### [{r['type']}] {r['question']}")
        lines.append(f"- answer: {r['answer'][:300]}")
        for k, v in r.items():
            if k in ("question", "type", "answer"):
                continue
            lines.append(f"- {k}: {v}")
        lines.append("")

    with open(report_md, "w") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick",
        action="store_true",
        help=f"Run a fast sample ({QUICK_N_IN_DOMAIN} in-domain + {QUICK_N_OUT_OF_DOMAIN} "
        "out-of-domain questions) instead of the full eval set",
    )
    args = parser.parse_args()

    records = load_eval_set()
    if args.quick:
        records = select_quick_sample(records)

    results = []
    for i, record in enumerate(records, start=1):
        print(f"[{i}/{len(records)}] {record['question'][:60]}")
        results.append(evaluate_record(record))

    summary = aggregate(results)
    report_json = QUICK_REPORT_JSON if args.quick else REPORT_JSON
    report_md = QUICK_REPORT_MD if args.quick else REPORT_MD
    write_report(results, summary, report_json, report_md)

    print("\nSummary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\nReport written to {report_md}")


if __name__ == "__main__":
    main()
