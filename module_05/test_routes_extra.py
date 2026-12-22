import unittest
from unittest.mock import patch
import simple_chain as s


class TestRouting(unittest.TestCase):
    def test_hr_template(self):
        result = s.route_answer(dict(category="кадры"), None)
        self.assertIn("отделе кадров", result["answer"])
        self.assertEqual(result["action"], "специалисту")

    @patch.object(s, "rag_answer", return_value={"answer": "В базе нет данных по этому вопросу.", "sources": ["X"]})
    def test_refusal_with_irrelevant_hits(self, lookup):
        result = s.rag_node(dict(question="?", category="регламент"))
        self.assertEqual(result["action"], "специалисту")
        self.assertFalse(result["sources"])
