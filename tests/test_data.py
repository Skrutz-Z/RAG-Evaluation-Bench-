from rag_eval_bench.data import parse_squad
from tests.conftest import TINY_SQUAD


def test_documents_join_paragraphs(tiny):
    docs, _ = tiny
    assert [d.title for d in docs] == ["Normans", "Photosynthesis"]
    assert "\n\n" in docs[0].text


def test_unanswerable_questions_dropped(tiny):
    _, queries = tiny
    assert [q.qid for q in queries] == ["q1", "q2", "q4", "q5"]


def test_answer_spans_point_at_answer_text(tiny):
    docs, queries = tiny
    text = {d.doc_id: d.text for d in docs}
    expected = {"q1": "France", "q2": "Rollo", "q4": "round arches", "q5": "blue and red light"}
    for q in queries:
        s, e = q.answer_spans[0]
        assert text[q.doc_id][s:e] == expected[q.qid]


def test_max_docs():
    docs, queries = parse_squad(TINY_SQUAD, max_docs=1)
    assert len(docs) == 1
    assert all(q.doc_id == docs[0].doc_id for q in queries)
