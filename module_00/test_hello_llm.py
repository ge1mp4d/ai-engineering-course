"""Offline checks. No real credentials or network calls."""
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from module_00 import hello_llm as app


def reply(text, tokens):
    choice = SimpleNamespace(message=SimpleNamespace(content=text))
    return SimpleNamespace(choices=[choice], usage=SimpleNamespace(total_tokens=tokens))


@patch.dict(os.environ, {}, clear=True)
class TestProviders(unittest.TestCase):
    def test_missing_credentials(self):
        for call, name in [(app.call_gigachat, "GIGACHAT_CREDENTIALS"),
                           (app.call_huggingface, "HF_API_KEY")]:
            with self.assertRaisesRegex(ValueError, name):
                call("RAG?")

    @patch.object(app, "GigaChat")
    def test_gigachat(self, sdk):
        os.environ["GIGACHAT_CREDENTIALS"] = "mock"
        chat = sdk.return_value.__enter__.return_value.chat
        chat.return_value = reply("first", 12)
        result = app.call_gigachat("RAG?")
        chat.assert_called_once_with("RAG?")
        self.assertEqual((result["answer"], result["tokens"]), ("first", 12))
        self.assertGreaterEqual(result["latency"], 0)

    @patch.object(app, "OpenAI")
    def test_huggingface(self, sdk):
        os.environ.update(HF_API_KEY="mock", HF_MODEL="test-model")
        create = sdk.return_value.chat.completions.create
        create.return_value = reply("second", 17)
        result = app.call_huggingface("RAG?")
        create.assert_called_once_with(model="test-model",
                                       messages=[{"role": "user", "content": "RAG?"}])
        self.assertEqual((result["answer"], result["tokens"]), ("second", 17))
        self.assertGreaterEqual(result["latency"], 0)

    @patch.object(app, "call_gigachat", side_effect=TimeoutError)
    @patch.object(app, "call_huggingface", return_value=dict(answer="ok", tokens=3, latency=0.25))
    def test_second_provider_after_timeout(self, hf, giga):
        output = StringIO()
        with redirect_stdout(output):
            app.main()
        hf.assert_called_once_with(app.QUESTION)
        self.assertIn("Токены: 3", output.getvalue())
        self.assertIn("Latency: 0.25", output.getvalue())
