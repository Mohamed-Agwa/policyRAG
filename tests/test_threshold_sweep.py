from eval.run_eval import EVAL_DIR, load_questions
from eval.threshold_sweep import best_scores, frange, recommend, sweep
from rag.pipeline import open_vectorstore

SCORED = [
    {"id": "a1", "answerable": True, "best_score": 0.55},
    {"id": "a2", "answerable": True, "best_score": 0.42},
    {"id": "u1", "answerable": False, "best_score": 0.12},
    {"id": "u2", "answerable": False, "best_score": 0.33},
]


def test_sweep_counts():
    table = {row["threshold"]: row for row in sweep(SCORED, [0.1, 0.2, 0.4, 0.5])}
    assert table[0.1]["unanswerable_caught"] == 0 and table[0.1]["answerable_wrongly_refused"] == 0
    assert table[0.2]["unanswerable_caught"] == 1
    assert table[0.4]["unanswerable_caught"] == 2 and table[0.4]["answerable_wrongly_refused"] == 0
    assert table[0.5]["answerable_wrongly_refused"] == 1


def test_recommend_catches_most_without_false_refusals():
    rec = recommend(sweep(SCORED, frange(0.1, 0.6, 0.05)))
    assert rec["unanswerable_caught"] == 2
    assert rec["answerable_wrongly_refused"] == 0
    assert rec["threshold"] == 0.35  # lowest threshold that catches both


def test_frange():
    assert frange(0.1, 0.3, 0.1) == [0.1, 0.2, 0.3]


def test_best_scores_on_real_question_set(settings, embeddings, built_index):
    questions = load_questions(EVAL_DIR / "questions.jsonl")
    scored = best_scores(open_vectorstore(settings, embeddings), questions)
    assert len(scored) == len(questions)
    assert all(0.0 <= s["best_score"] <= 1.0 for s in scored)