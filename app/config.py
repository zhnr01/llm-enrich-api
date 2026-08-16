"""
Stage 0 - configuration. Every knob in one place, read from the environment.

The point of this file is that the words "OpenRouter" and "Ollama" appear nowhere
in the rest of the codebase. Three environment variables - base URL, key, model -
are the only difference between a model running on this laptop and one running in
a datacentre, so they are the only things the code is allowed to know about.

Nothing secret is hard-coded. Nothing important is a silent default: the timeout,
the retry count and the temperature are all stated explicitly here, because a
default you did not choose is a default you will be surprised by at 3am.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# Read .env into the process environment (no-op when the file is absent, e.g. in CI).
load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT_DIR / "prompts"
LOGS_DIR = ROOT_DIR / "logs"
EVALS_DIR = ROOT_DIR / "evals"

# The prompt is a versioned file, and the version travels with every log line,
# every cache key and every quarantined record. Bump this when the file changes.
PROMPT_VERSION = "enrich-v1"

QUARANTINE_LOG = LOGS_DIR / "quarantine.jsonl"
COST_LOG = LOGS_DIR / "cost.jsonl"


def _flag(name: str, default: bool) -> bool:
    """Parse a boolean env var the forgiving way: 1/true/yes/on all mean True."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    """Typed view over the environment this service needs."""

    def __init__(self) -> None:
        # --- provider: the only three lines that know where the model lives ---
        self.llm_base_url: str = os.getenv("LLM_BASE_URL", "").strip()
        self.llm_api_key: str = os.getenv("LLM_API_KEY", "").strip()
        self.llm_model: str = os.getenv("LLM_MODEL", "").strip()

        # --- switches ---------------------------------------------------------
        # Stub mode: build and restart the server all day without spending a call.
        self.llm_stub: bool = _flag("LLM_STUB", False)
        # Kill switch: someone who is not me must be able to turn the model off
        # without a deploy, on the day the provider melts or the bill spikes.
        self.llm_enabled: bool = _flag("LLM_ENABLED", True)

        # --- reliability ------------------------------------------------------
        # The SDK default is 600s. On an HTTP endpoint that is not a timeout,
        # it is a hostage situation. The assignment caps this at 60s; we use 30.
        self.llm_timeout_seconds: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
        # Our own retry loop does the backoff, so the SDK's own retries are
        # switched off in client.py (max_retries=0). This is the number of
        # ATTEMPTS AFTER the first one, for retryable errors only.
        self.llm_max_retries: int = int(os.getenv("LLM_MAX_RETRIES", "2"))
        # Classification wants the same answer for the same input, not creativity.
        self.llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0"))

        # --- cost control -----------------------------------------------------
        # Refuse to send an oversized request instead of discovering the price later.
        self.llm_max_input_tokens: int = int(os.getenv("LLM_MAX_INPUT_TOKENS", "3000"))
        self.llm_cache_enabled: bool = _flag("LLM_CACHE_ENABLED", True)

        self.port: int = int(os.getenv("PORT", "8000"))

    # ------------------------------------------------------------------ helpers
    @property
    def calls_model(self) -> bool:
        """True only when a real network call to a model is permitted."""
        return self.llm_enabled and not self.llm_stub

    @property
    def provider_label(self) -> str:
        """A human-readable provider name for logs and /health - never a secret."""
        if "localhost" in self.llm_base_url or "127.0.0.1" in self.llm_base_url:
            return "ollama (local)"
        if "openrouter" in self.llm_base_url:
            return "openrouter"
        return self.llm_base_url or "unset"

    def validate(self) -> None:
        """
        Fail loudly at startup instead of mysteriously at request time.

        Deliberately skipped when the model is never going to be called: stub mode
        and the kill switch must both work on a machine with no key at all, which
        is what makes them useful in tests and in an outage.
        """
        if not self.calls_model:
            return

        missing = [
            name
            for name, value in (
                ("LLM_BASE_URL", self.llm_base_url),
                ("LLM_API_KEY", self.llm_api_key),
                ("LLM_MODEL", self.llm_model),
            )
            if not value
        ]
        if missing:
            raise RuntimeError(
                "Missing required environment variable(s): "
                + ", ".join(missing)
                + ". Copy .env.example to .env and fill in your provider lane "
                "(or set LLM_STUB=1 to run without a model)."
            )

        if self.llm_timeout_seconds <= 0 or self.llm_timeout_seconds > 60:
            raise RuntimeError(
                f"LLM_TIMEOUT_SECONDS must be >0 and <=60 (got {self.llm_timeout_seconds}). "
                "An HTTP endpoint that waits longer than a minute is indistinguishable "
                "from a broken one."
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Settings are read once per process."""
    return Settings()
