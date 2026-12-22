import unittest
from unittest.mock import Mock
import httpx
from openai import OpenAI, APIStatusError, APITimeoutError
from module_01.llm import ask, reliable


class Tests(unittest.TestCase):
    def test_request(self):
        import json

        def handler(request):
            body = json.loads(request.content)
            self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
            self.assertEqual(body["messages"][1]["content"], "RAG?")
            self.assertEqual((body["temperature"], body["max_tokens"]), (0.7, 32))
            return httpx.Response(200, json=dict(
                id="demo", object="chat.completion", created=0, model="demo",
                choices=[dict(index=0, message=dict(role="assistant", content="ok"),
                              finish_reason="length")],
                usage=dict(prompt_tokens=5, completion_tokens=2, total_tokens=7)))

        with OpenAI(api_key="mock", http_client=httpx.Client(
                transport=httpx.MockTransport(handler))) as client:
            r = ask(client, "demo", "RAG?", temperature=0.7, max_tokens=32)
            self.assertEqual((r.answer, r.total_tokens, r.finish_reason), ("ok", 7, "length"))

    def test_validation(self):
        with self.assertRaises(ValueError):
            ask(None, "demo", "test", max_tokens=0)

    def test_empty(self):
        client = Mock()
        client.chat.completions.create.return_value.choices = []
        with self.assertRaises(ValueError):
            ask(client, "demo", "test")

    def test_timeout(self):
        timeout = APITimeoutError(request=httpx.Request("POST", "https://example.org"))
        primary = Mock(side_effect=[timeout, "ok"])
        self.assertEqual(reliable(primary, None, sleep=Mock()), "ok")

    def test_status(self):
        for status in (401, 403, 429, 503):
            response = httpx.Response(status, request=httpx.Request("POST", "https://example.org"))
            primary = Mock(side_effect=APIStatusError("error", response=response, body=None))
            backup = Mock(return_value="backup")
            if status in (401, 403):
                with self.assertRaises(APIStatusError):
                    reliable(primary, backup, sleep=Mock())
                backup.assert_not_called()
                self.assertEqual(primary.call_count, 1)
            else:
                self.assertEqual(reliable(primary, backup, sleep=Mock()), "backup")
                backup.assert_called_once()
                self.assertEqual(primary.call_count, 2)
