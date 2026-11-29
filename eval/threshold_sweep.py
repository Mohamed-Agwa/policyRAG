"""Choose MIN_RELEVANCE from data: sweep the out-of-corpus refusal threshold.

The pipeline refuses a question *without calling the LLM* when the best cosine
similarity between the question and any chunk is below MIN_RELEVANCE. This
script measures, for a range of thresholds, how many questions that should be
refused are caught by that pre-check, and how many answerable questions would
be wrongly refused.

It only embeds the questions and searches Chroma: no LLM calls and no Groq key
needed, so it is free to run. It needs the index (python -m rag.ingest).

Usage
-----
python -m eval.threshold_sweep
python -m eval.threshold_sweep --start 0.05 --stop 0.70 --step 0.05
"""

from __future__ import annotations

import argparse
import json

from rag.config import get_settings
from rag.pipeline import open_vectorstore

from .run_eval import EVAL_DIR, RESULTS_DIR, load_questions


def best_scores(vectorstore, questions: list[dict]) -> list[dict]:
    """Best cosine similarity of each question against the index (same score the pipeline uses)."""
    scored = []
    for q in questions:
        hits = vectorstore.similarity_search_with_relevance_scores(q["question"], k=1)
        best = float(hits[0][1]) if hits else 0.0
        top_doc = hits[0][0].metadata["doc_id"] if hits else None
        scored.append({"id": q["id"], "answerable": q["answerable"], "best_score": round(best, 4),
                       "top_doc": top_doc, "question": q["question"]})
    return scored


def sweep(scored: list[dict], thresholds: list[float]) -> list[dict]:
    """For each threshold: unanswerable questions caught, answerable questions wrongly refused."""
    n_unans = sum(not s["answerable"] for s in scored)
    n_ans = sum(s["answerable"] for s in scored)
    table = []
    for t in thresholds:
        caught = sum(not s["answerable"] and s["best_score"] < t for s in scored)
        false_refusals = sum(s["answerable"] and s["best_score"] < t for s in scored)
        table.append({
            "threshold": round(t, 2),
            "unanswerable_caught": caught,
            "n_unanswerable": n_unans,
            "answerable_wrongly_refused": false_refusals,
            "n_answerable": n_ans,
            "gate_accuracy_pct": round(100 * (caught + n_ans - false_refusals) / len(scored), 1),
        })
    return table


def recommend(table: list[dict]) -> dict | None:
    """Most unanswerable questions caught with zero answerable questions refused.

    Among ties, the lowest threshold wins: it leaves the widest safety margin
    for answerable questions that score lower than any in the test set.
    """
    safe = [row for row in table if row["answerable_wrongly_refused"] == 0]
    if not safe:
        return None
    best_catch = max(row["unanswerable_caught"] for row in safe)
    return min((row for row in safe if row["unanswerable_caught"] == best_catch),
               key=lambda row: row["threshold"])


def frange(start: float, stop: float, step: float) -> list[float]:
    n = int(round((stop - start) / step)) + 1
    return [round(start + i * step, 4) for i in range(n)]


def write_report(scored: list[dict], table: list[dict], rec: dict | None, current: float) -> str:
    ans = sorted(s["best_score"] for s in scored if s["answerable"])
    unans = sorted(s["best_score"] for s in scored if not s["answerable"])
    lines = [
        "# Refusal-threshold sweep (MIN_RELEVANCE)", "",
        f"Current setting: MIN_RELEVANCE = {current}. Lowest answerable score: {ans[0] if ans else None}; "
        f"unanswerable scores: {', '.join(str(x) for x in unans)}.", "",
        "| Threshold | Unanswerable caught by the pre-check | Answerable wrongly refused | Pre-check accuracy % |",
        "| --- | --- | --- | --- |",
    ]
    for row in table:
        mark = " (recommended)" if rec and row["threshold"] == rec["threshold"] else ""
        mark += " (current)" if abs(row["threshold"] - current) < 1e-9 else ""
        lines.append(f"| {row['threshold']}{mark} | {row['unanswerable_caught']}/{row['n_unanswerable']} | "
                     f"{row['answerable_wrongly_refused']}/{row['n_answerable']} | {row['gate_accuracy_pct']} |")
    lines += ["", "Unanswerable questions the pre-check doesn't catch are still refused by the prompt rule "
                  "(the LLM answers with the refusal sentence), so the pre-check only needs to be safe "
                  "for answerable questions.", "",
              "## Best score per question", "", "| Id | Answerable | Best score | Top document | Question |",
              "| --- | --- | --- | --- | --- |"]
    for s in sorted(scored, key=lambda s: s["best_score"]):
        lines.append(f"| {s['id']} | {s['answerable']} | {s['best_score']} | {s['top_doc']} | {s['question']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=float, default=0.10)
    parser.add_argument("--stop", type=float, default=0.60)
    parser.add_argument("--step", type=float, default=0.05)
    args = parser.parse_args(argv)

    settings = get_settings()
    questions = load_questions(EVAL_DIR / "questions.jsonl")
    scored = best_scores(open_vectorstore(settings), questions)
    table = sweep(scored, frange(args.start, args.stop, args.step))
    rec = recommend(table)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report = write_report(scored, table, rec, settings.min_relevance)
    (RESULTS_DIR / "threshold_sweep.md").write_text(report, encoding="utf-8")
    result = {"current": settings.min_relevance, "recommended": rec, "table": table, "scores": scored}
    (RESULTS_DIR / "threshold_sweep.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(report)
    print(f"Wrote {RESULTS_DIR / 'threshold_sweep.md'} and threshold_sweep.json")
    return result


if __name__ == "__main__":
    main()