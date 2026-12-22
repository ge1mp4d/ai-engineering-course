import os
import unittest
from unittest.mock import patch
import llm_client as app


class TestReserve(unittest.TestCase):
    @patch.dict(os.environ, {"LOCAL_MODEL_DIR": "offline"})
    @patch("local_reserve.generate", return_value={"answer": "local"})
    @patch.object(app, "call_huggingface")
    @patch.object(app, "call_gigachat", side_effect=TimeoutError)
    def test_explicit_local(self, primary, cloud, local):
        result, label, _ = app.ask_llm("test")
        self.assertIn("Qwen", label)
        self.assertEqual(result["answer"], "local")
        cloud.assert_not_called()
        local.assert_called_once()
