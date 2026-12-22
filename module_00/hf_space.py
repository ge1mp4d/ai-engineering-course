"""Hugging Face Spaces. No automatic retry or paid provider fallback."""
import hashlib
import os
import time
from pathlib import Path

from gradio_client import Client
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

SPACE = "https://akhaliq-qwen3-vl-4b-instruct.hf.space/"
MODEL = "Qwen/Qwen3-VL-4B-Instruct"
SHA256 = "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"


def generate(prompt):
    path = os.getenv("QWEN_TOKENIZER") or hf_hub_download(
        MODEL, "tokenizer.json", token=False
    )
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unexpected tokenizer version")
    tok = Tokenizer.from_str(raw.decode("utf8"))
    start = time.perf_counter()
    client = Client(SPACE, token=os.environ["HF_API_KEY"], verbose=False,
                    download_files=False)
    history = client.predict({"text": prompt, "files": []}, [], api_name="/chat_fn")[1]
    elapsed = time.perf_counter() - start
    last = history[-1]
    answer = last["content"].strip()
    if last["role"] != "assistant" or not answer or answer.startswith("Sorry, I encountered an error"):
        raise RuntimeError("Space did not return a model answer")
    n, m = [len(tok.encode(s, add_special_tokens=False).ids) for s in (prompt, answer)]
    return dict(answer=answer, latency=elapsed, tokens=n+m, total_tokens=n+m,
                prompt_tokens=n, completion_tokens=m, finish_reason="не передан Space",
                counted_locally=True)
