import json
from collections import Counter
from pathlib import Path

import pytest

from evaluation import metrics, run
from evaluation.make_docs import generate

DATASET = Path("evaluation/dataset/test.jsonl")


def test_error_rates():
    assert metrics.cer("abcd", "abxd") == 0.25
    assert metrics.wer("the cat sat", "the cat  sat down") == pytest.approx(1 / 3)
    assert metrics.edit_distance("kitten", "sitting") == 3


def test_cell_scores_need_the_right_position():
    truth = [["a", "b"], ["c", ""]]
    assert metrics.cell_prf(truth, truth) == (1, 1, 1)
    assert metrics.cell_prf(truth, [["a", "x"], ["", "c"]]) == pytest.approx((1 / 3, 1 / 3, 1 / 3))
    assert metrics.cell_prf(truth, []) == (0, 0, 0)


def test_ranking_metrics():
    gold, ranked = {"a", "b"}, ["x", "a", "y", "b"]
    assert metrics.recall_at_k([{"a"}, {"b"}], ranked, 3) == 0.5
    assert metrics.precision_at_k(gold, ranked, 4) == 0.5
    assert metrics.mrr(gold, ranked) == 0.5
    assert metrics.mrr(gold, ["x"]) == 0


@pytest.mark.parametrize("expected, answer, correct", [
    ({"answer": 4200, "unit": "million"}, "€4.2 billion", True), ({"answer": 4200, "unit": "million"}, "4,200", True),
    ({"answer": 4200, "unit": "million"}, "4,900 million", False), ({"answer": -7.7}, "fell 7.7%", True),
    ({"answer": 12, "tolerance": 0}, "13", False), ({"answer": 12}, "unknown", False),
    ({"answer": 12}, "13, or possibly 12", False),
    ({"answer": "Q3", "answer_type": "text"}, "In Q3.", True), ({"answer": "Q3", "answer_type": "text"}, "Q30", False),
    ({"answer": ["A & B", "A and B"], "answer_type": "text"}, "a and b", True),
    # A more precise answer is right when it rounds to a decimal reference. Whole numbers stay strict.
    ({"answer": -0.7, "tolerance": 0.02}, "-0.68%", True), ({"answer": -0.7, "tolerance": 0.02}, "-0.64%", False),
    ({"answer": 1060, "tolerance": 0}, "1,060.4", False),
])
def test_answer_correct(expected, answer, correct):
    assert metrics.answer_correct({"answer_type": "number"} | expected, answer) is correct


def test_citation_scores():
    assert metrics.citation_scores([{"a"}, {"b"}], {"a", "c"}) == (0.5, 0.5)
    assert metrics.citation_scores([{"a", "b"}], {"a"}) == (1, 1)
    assert metrics.citation_scores([{"a"}], set()) == (0, 0)


def test_alternative_pages_count_once_per_document():
    question = {"docs": ["x", "y"], "gold_pages": ["x:1", "x:2", "y:5"]}
    assert metrics.gold_groups(question) == [{"x:1"}, {"x:2"}, {"y:5"}]
    assert metrics.gold_groups(question | {"any_page": True}) == [{"x:1", "x:2"}, {"y:5"}]


def test_generation_is_repeatable_and_hides_chart_values(tmp_path):
    first, truth = generate("tuning", tmp_path)
    data = (tmp_path / "basalt-energy.pdf").read_bytes()
    second, _ = generate("tuning", tmp_path)
    assert first == second and data == (tmp_path / "basalt-energy.pdf").read_bytes()
    solar = next(q for q in first if "solar" in q["question"])
    page = solar["gold_pages"][0].split(":")[1]
    assert f"{solar['answer']}%" not in truth["basalt-energy"]["text"][page]


def test_dataset_size():
    questions = run.read_jsonl(DATASET)
    counts = Counter(q["category"] for q in questions)
    assert counts["text"] >= 30 and counts["table"] >= 30 and counts["chart"] >= 30 and counts["cross"] >= 10
    assert sum(q["source"] == "real" for q in questions) >= 20
    assert len({q["id"] for q in questions}) == len(questions)
    assert all(page.rsplit(":", 1)[0] in q["docs"] for q in questions for page in q["gold_pages"])


def test_interrupted_run_continues(tmp_path):
    asked = []

    def asker(name, question):
        if len(asked) == 3:
            asked.append(None)
            raise run.ModelUnavailable("limit")
        asked.append((name, question["id"]))
        return {"id": question["id"]}

    questions = [{"id": "1"}, {"id": "2"}]
    with pytest.raises(run.ModelUnavailable):
        run.answers(questions, asker, tmp_path)
    run.answers(questions, asker, tmp_path)
    assert [a for a in asked if a] == [("baseline", "1"), ("multimodal", "1"), ("baseline", "2"), ("multimodal", "2")]


def test_report_without_answers_says_so(tmp_path):
    (tmp_path / "retrieval.json").write_text(json.dumps({"baseline": {"mrr": {"all": 0.5}}}))
    text = run.report(tmp_path)
    assert "Independence" in text and "| baseline | 0.500 |" in text and "not been measured" in text
