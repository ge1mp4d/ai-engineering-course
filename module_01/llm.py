"""M1: OpenAI-compatible requests, usage and bounded failover."""
import os
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, APIConnectionError, APIStatusError


@dataclass(frozen=True)
class Result:
    model: str
    answer: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    finish_reason: str
    seconds: float


def ask(client, model, question, *, temperature=0.2, max_tokens=128):
    if not question.strip() or not 0 <= temperature <= 2 or max_tokens < 1:
        raise ValueError("Проверьте вопрос, temperature и max_tokens")
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=model, temperature=temperature, max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": "Отвечай кратко по-русски. Укажи, если данных мало."},
            {"role": "user", "content": question},
        ],
    )
    if not response.choices or not (response.choices[0].message.content or "").strip():
        raise ValueError("Нет текстового ответа")
    choice = response.choices[0]
    usage = response.usage
    return Result(model, choice.message.content, usage.prompt_tokens if usage else None,
                  usage.completion_tokens if usage else None, usage.total_tokens if usage else None,
                  choice.finish_reason, time.perf_counter() - start)


def reliable(primary, fallback, *, sleep=time.sleep):
    """Retry once on transient errors, then call a backup once."""
    for attempt in range(2):
        try:
            return primary()
        except APIStatusError as exc:
            if exc.status_code not in (408, 429) and not 500 <= exc.status_code < 600:
                raise
        except APIConnectionError:
            pass
        if attempt == 0:
            sleep(1)
    return fallback()


def main():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    key = os.getenv("HF_API_KEY")
    first = os.getenv("HF_MODEL")
    backup = os.getenv("HF_BACKUP_MODEL")
    if not all((key, first, backup)) or first == backup:
        raise SystemExit("Нужны HF_API_KEY и две разные модели HF_MODEL, HF_BACKUP_MODEL")
    question = "Что такое RAG? Приведи пример для производства."
    with OpenAI(api_key=key, base_url="https://router.huggingface.co/v1",
                timeout=20, max_retries=0) as client:
        for temp, limit in [(0.2, 128), (0.8, 128), (0.2, 32)]:
            def run(model):
                return ask(client, model, question, temperature=temp, max_tokens=limit)

            result = reliable(lambda: run(first), lambda: run(backup))
            print(f"T={temp}, max_tokens={limit}, модель={result.model}")
            print(result.answer)
            print(f"Вход={result.prompt_tokens}, выход={result.completion_tokens}, "
                  f"всего={result.total_tokens}, завершение={result.finish_reason}, "
                  f"время запроса={result.seconds:.2f} с")


if __name__ == "__main__":
    main()
