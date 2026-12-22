from types import SimpleNamespace
import unittest
from unittest.mock import patch
import evaluate_rag as e
import rag_assistant as r


def hit(doc, date):
    return SimpleNamespace(score=0.8, payload=dict(doc_id=doc, date=date, page=2, text="факт"))


class TestRag(unittest.TestCase):
    def test_conflict(self):
        a, b, c = hit("A-OLD", "2020"), hit("B", "2022"), hit("A", "2024")
        self.assertEqual(e.resolve_conflicts([a, b, c]), [b, c])
        self.assertIn("A, стр. 2", r.format_context([c]))

    def test_gate(self):
        with patch.object(r, "search", return_value=[]), patch.object(r, "ask_model") as model:
            self.assertEqual(r.answer(None, None, "?", "")["answer"], r.REFUSAL_TEXT)
            model.assert_not_called()

    def test_labels(self):
        for known, answer, docs, expected in [
            (False, "x", [], "hallucination"), (True, r.REFUSAL_TEXT, [], "over_refusal"),
            (True, "X", [], "retrieval_error"), (True, "y", ["A"], "generation_error"),
            (True, "X", ["A"], "ok"), (False, r.REFUSAL_TEXT, [], "ok")]:
            q = dict(in_corpus=known, expected=["A"], must_contain="x")
            self.assertEqual(e.classify(q, [], dict(answer=answer, sources=docs)), expected)

    def test_judge_invalid(self):
        with patch.object(r, "ask_model", return_value="invalid"):
            self.assertEqual(e.llm_judge("?", "", "")["overall_verdict"], "error")

    def test_restore(self):
        with patch.object(e.ingestion, "build_index", return_value=({"chunks": 1}, [])) as build, \
                patch.object(e, "run_eval", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                e.sweep_chunking(None, None, "")
            self.assertEqual(build.call_count, 2)
            self.assertEqual((e.ingestion.CHUNK_SIZE, e.ingestion.OVERLAP), (600, 150))
