"""Evaluate retrieval (offline) and full answers (needs ANTHROPIC_API_KEY).

Retrieval: for each answerable question, is a chunk from the expected chapter in the top k?
Compared across bm25 / tfidf / hybrid, so retrieval changes are measured, not guessed.

Answers: must_contain facts (each group needs one match), citations point to retrieved chunks,
out-of-scope questions are refused, plus latency and token usage.

Usage:
    python eval/run_eval.py --retrieval-only
    python eval/run_eval.py                 # full run, writes eval/results.md
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from esa_agent.ingest import CHUNKS_PATH  # noqa: E402
from esa_agent.retrieval import Retriever  # noqa: E402

QUESTIONS = os.path.join(ROOT, "eval", "questions.jsonl")
RESULTS = os.path.join(ROOT, "eval", "results.md")
REFUSAL_MARKERS = ["only answer questions about ontario", "can't give legal advice", "couldn't find this"]


def load_questions(path=QUESTIONS):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def chapter_hit(chunks, expected):
    return any(expected in (c["chapter"] + " " + c["section"]).lower() for c in chunks)


def retrieval_eval(retriever, questions, k=5):
    rows = {}
    answerable = [q for q in questions if q["type"] == "answer"]
    for mode in ("bm25", "tfidf", "hybrid"):
        hits1 = sum(chapter_hit(retriever.search(q["question"], 1, mode), q["expected_chapter"]) for q in answerable)
        hitsk = sum(chapter_hit(retriever.search(q["question"], k, mode), q["expected_chapter"]) for q in answerable)
        rows[mode] = {"hit@1": hits1 / len(answerable), "hit@%d" % k: hitsk / len(answerable)}
    return rows


def contains_all(answer, groups):
    a = answer.lower()
    return all(any(opt.lower() in a for opt in group) for group in groups)


def answer_eval(agent, questions):
    results = []
    for q in questions:
        out = agent.ask(q["question"])
        refused = bool(out.get("refused")) or any(m in out["answer"].lower() for m in REFUSAL_MARKERS)
        if q["type"] == "refuse":
            correct = refused
        else:
            correct = (not refused) and contains_all(out["answer"], q["must_contain"])
        results.append({"id": q["id"], "type": q["type"], "correct": correct, "citations_ok": out["citations_ok"],
                        "latency_s": out["latency_s"], "tokens": sum(out.get("usage", {}).values()),
                        "answer": out["answer"]})
    return results


def summarize(results):
    ans = [r for r in results if r["type"] == "answer"]
    ref = [r for r in results if r["type"] == "refuse"]
    lat = sorted(r["latency_s"] for r in results)
    return {
        "answer_accuracy": sum(r["correct"] for r in ans) / len(ans),
        "citation_accuracy": sum(r["citations_ok"] for r in ans) / len(ans),
        "refusal_accuracy": sum(r["correct"] for r in ref) / len(ref) if ref else None,
        "median_latency_s": lat[len(lat) // 2],
        "avg_tokens": sum(r["tokens"] for r in results) / len(results),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--chunks", default=CHUNKS_PATH)
    args = ap.parse_args()

    questions = load_questions()
    retriever = Retriever.from_file(args.chunks)
    ret = retrieval_eval(retriever, questions)
    lines = ["# Eval results (%s)" % time.strftime("%Y-%m-%d"), "", "## Retrieval (%d answerable questions)" %
             sum(q["type"] == "answer" for q in questions), "", "| mode | hit@1 | hit@5 |", "|---|---|---|"]
    for mode, r in ret.items():
        lines.append("| %s | %.0f%% | %.0f%% |" % (mode, 100 * r["hit@1"], 100 * r["hit@5"]))
    print("\n".join(lines))

    if not args.retrieval_only:
        from dotenv import load_dotenv
        from esa_agent.agent import Agent
        from esa_agent.llm import AnthropicClient
        load_dotenv(os.path.join(ROOT, ".env"))
        results = answer_eval(Agent(retriever, AnthropicClient()), questions)
        s = summarize(results)
        lines += ["", "## Answers (%d questions)" % len(results), "",
                  "| metric | value |", "|---|---|",
                  "| answer accuracy | %.0f%% |" % (100 * s["answer_accuracy"]),
                  "| citation accuracy | %.0f%% |" % (100 * s["citation_accuracy"]),
                  "| refusal accuracy | %s |" % ("%.0f%%" % (100 * s["refusal_accuracy"]) if s["refusal_accuracy"] is not None else "n/a"),
                  "| median latency | %.1f s |" % s["median_latency_s"],
                  "| avg tokens / question | %.0f |" % s["avg_tokens"],
                  "", "### Misses", ""]
        lines += ["- %s: %s" % (r["id"], r["answer"][:200].replace("\n", " ")) for r in results if not r["correct"]] or ["- none"]
        print("\n".join(lines[-12:]))

    with open(RESULTS, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\nWrote", RESULTS)


if __name__ == "__main__":
    main()
