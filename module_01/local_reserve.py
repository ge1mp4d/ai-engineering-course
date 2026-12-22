"""Optional offline inference with an explicitly selected local model directory."""
import os
import time
from pathlib import Path


def generate(question, system, limit):
    start = time.perf_counter()
    folder = Path(os.environ["LOCAL_MODEL_DIR"]).resolve(strict=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, dtype="auto"
    ).eval()
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    data = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    n = data["input_ids"].shape[1]
    with torch.inference_mode():
        ids = model.generate(**data, do_sample=False, max_new_tokens=limit)[0, n:]
    answer = tokenizer.decode(ids, skip_special_tokens=True)
    total = n + len(ids)
    return dict(answer=answer, prompt_tokens=n, completion_tokens=len(ids),
                total_tokens=total, tokens=total, latency=time.perf_counter()-start,
                finish_reason="stop" if ids[-1].item() == tokenizer.eos_token_id else
                ("length" if len(ids) == limit else "stop"))
