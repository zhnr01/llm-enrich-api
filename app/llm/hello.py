"""
Stage 0 checkpoint - prove a model will answer this machine, and nothing else.

Run:  python -m app.llm.hello

The same six lines work against OpenRouter and against Ollama. Only LLM_BASE_URL,
LLM_API_KEY and LLM_MODEL change. That is the entire argument against ever
hard-coding a provider, and it is why this file exists before the endpoint does.
"""

from __future__ import annotations

import sys

from openai import OpenAI

from app.config import get_settings


def main() -> int:
    settings = get_settings()
    settings.validate()

    print(f"provider : {settings.provider_label}")
    print(f"base url : {settings.llm_base_url}")
    print(f"model    : {settings.llm_model}")
    print(f"key      : {'set (' + str(len(settings.llm_api_key)) + ' chars)' if settings.llm_api_key else 'MISSING'}")

    client = OpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=settings.llm_timeout_seconds,  # never the SDK's 10-minute default
        max_retries=0,
    )

    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[{"role": "user", "content": "Reply with exactly the word: ready"}],
        temperature=settings.llm_temperature,
    )

    text = (response.choices[0].message.content or "").strip()
    usage = response.usage
    print(f"\nmodel said: {text!r}")
    if usage:
        print(
            "tokens    : "
            f"in={usage.prompt_tokens} out={usage.completion_tokens} total={usage.total_tokens}"
        )
    print(f"served by : {getattr(response, 'model', settings.llm_model)}")

    return 0 if "ready" in text.lower() else 1


if __name__ == "__main__":
    sys.exit(main())
