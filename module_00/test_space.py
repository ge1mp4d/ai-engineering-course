import os
import unittest
from unittest.mock import patch, Mock
import hf_space


class SpaceTests(unittest.TestCase):
    @patch.dict(os.environ, {"HF_API_KEY": "test", "QWEN_TOKENIZER": "mock"})
    @patch("hf_space.Path.read_bytes", return_value=b"{}")
    @patch("hf_space.hashlib.sha256")
    @patch("hf_space.Tokenizer")
    @patch("hf_space.Client")
    def test_inference_and_error(self, client, tokenizer, digest, read):
        digest.return_value.hexdigest.return_value = hf_space.SHA256
        tokenizer.from_str.return_value.encode.return_value = Mock(ids=[1, 2])
        predict = client.return_value.predict
        predict.return_value = ({}, [{"role": "assistant", "content": "OK"}])
        result = hf_space.generate("hello")
        self.assertEqual(result["tokens"], 4)
        self.assertEqual(result["answer"], "OK")
        self.assertTrue(result["counted_locally"])
        predict.return_value = ({}, [{"role": "assistant", "content": "Sorry, I encountered an error: quota"}])
        with self.assertRaises(RuntimeError):
            hf_space.generate("hello")
