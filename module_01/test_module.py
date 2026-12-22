import unittest
from unittest.mock import patch
import llm_client as app


class TestProviders(unittest.TestCase):
    @patch.object(app, "call_huggingface")
    @patch.object(app, "call_gigachat", return_value={"answer": "ok"})
    def test_primary(self, primary, backup):
        result, provider, delay = app.ask_llm("test")
        self.assertEqual((provider, result["answer"]), ("GigaChat", "ok"))
        self.assertGreaterEqual(delay, 0)
        backup.assert_not_called()

    @patch.object(app, "call_huggingface", return_value={"answer": "fallback"})
    @patch.object(app, "call_gigachat", side_effect=ValueError("test 401"))
    def test_backup(self, primary, backup):
        result, provider, _ = app.ask_llm("test")
        backup.assert_called_once_with("test")
        self.assertEqual((provider, result["answer"]), ("HuggingFace", "fallback"))
