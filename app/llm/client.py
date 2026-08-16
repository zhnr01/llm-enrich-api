"""
The provider, behind one small interface - plus Stage 4's timeout and retry policy.

Everything the rest of the app knows about talking to a model is
`complete(messages) -> Completion`. Nothing above this file knows whether the
answer came from a datacentre or from a laptop, and nothing above this file is
allowed to import `openai`.

That matters more for an LLM than for a normal HTTP dependency, because the
provider is the thing you will actually swap: models are deprecated on a few
months' notice, a free tier changes its limits, and a cheaper model appears that
is good enough. When that happens I change three environment variables, not a
route.

WHAT THIS FILE DECIDES, EXPLICITLY (no silent defaults):

  timeout      30s, from LLM_TIMEOUT_SECONDS. The SDK's default is 600s, which on
               an HTTP endpoint is not a timeout - it is a hostage situation.
  SDK retries  OFF (max_retries=0). The SDK will happily retry twice on its own,
               so leaving it on top of my own loop means up to six calls when I
               think I made one. On a 50-call-a-day free tier that is the whole
               day, gone, in a loop I did not write.
  my retries   LLM_MAX_RETRIES=2 extra attempts, exponential backoff with jitter
               (1s, 2s, plus up to 250ms of random), and Retry-After obeyed when
               the provider sends it.
  retryable    timeouts, connection errors, 429, and 5xx. Those can succeed later.
  NEVER retry  400, 401, 403, 404. A bad key will still be a bad key in four
               seconds; retrying only burns quota and delays a clear error.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
)

from app.config import get_settings

# 400 Bad Request, 401 Unauthorized, 403 Forbidden, 404 Not Found.
# The provider has told us something about the request itself. Asking again
# cannot change the answer, so asking again is just spending money to be wrong.
NON_RETRYABLE_STATUS = {400, 401, 403, 404, 422}


class LLMError(RuntimeError):
    """
    Base for every provider failure, carrying how many attempts it took.

    `attempts` exists so "was this retried?" is a machine-checkable fact rather
    than something you infer from a stopwatch. I added it after writing the
    bad-key checkpoint by hand and finding I could only prove "no retries" by
    timing the command - which is exactly the kind of evidence that rots.
    """

    def __init__(self, message: str, status_code: int | None = None, attempts: int = 1) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.attempts = attempts


class LLMTimeout(LLMError):
    """The model did not answer inside our timeout. Becomes a 504."""


class LLMRateLimited(LLMError):
    """The provider's rate limit survived our retries. Becomes a 429."""


class LLMUnavailable(LLMError):
    """Any other provider failure - bad key, outage, refused connection. 502/503."""


@dataclass
class Completion:
    """One model answer, plus the receipt needed for the cost log."""

    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    duration_ms: int = 0
    attempts: int = 1
    finish_reason: str | None = None
    refusal: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class _RetryPlan:
    """What we decided to do about one failure, and why - so it can be logged."""

    retryable: bool
    wait_seconds: float = 0.0
    reason: str = ""
    status_code: int | None = None
    retries: list[str] = field(default_factory=list)


def _retry_after_seconds(exc: APIStatusError) -> float | None:
    """
    Obey Retry-After when the provider sends it, instead of guessing.

    The header comes in two shapes - a number of seconds, or an HTTP date. Handling
    only the number is a real bug, so both are handled here; an unparseable value
    falls back to our own backoff rather than raising.
    """
    response = getattr(exc, "response", None)
    header = None
    if response is not None:
        header = response.headers.get("retry-after") or response.headers.get("Retry-After")
    if not header:
        return None

    header = header.strip()
    try:
        return max(0.0, float(header))
    except ValueError:
        pass

    try:
        from email.utils import parsedate_to_datetime

        when = parsedate_to_datetime(header)
        if when is None:
            return None
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc)
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return max(0.0, (when - now).total_seconds())
    except Exception:  # noqa: BLE001 - a malformed header must never crash a request
        return None


def _backoff(attempt: int) -> float:
    """
    Exponential backoff with jitter: ~1s, ~2s, ~4s.

    The jitter is not decoration. Without it, every client that failed at the same
    instant retries at the same instant, and a struggling provider gets a
    synchronised stampede instead of a trickle.
    """
    return (2 ** (attempt - 1)) + random.uniform(0, 0.25)


class LLMClient:
    """A thin, honest wrapper around one OpenAI-compatible endpoint."""

    def __init__(self) -> None:
        settings = get_settings()
        self.model = settings.llm_model
        self.temperature = settings.llm_temperature
        self.max_retries = settings.llm_max_retries
        self.timeout_seconds = settings.llm_timeout_seconds

        self._client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.llm_timeout_seconds,
            # Explicitly off: my loop below owns backoff, jitter and Retry-After.
            # Two retry layers stacked on each other is how one call becomes six.
            max_retries=0,
        )

    # ------------------------------------------------------------------ internals
    def _classify(self, exc: Exception, attempt: int) -> _RetryPlan:
        """Decide whether this failure deserves another call. This is the policy."""
        if isinstance(exc, APITimeoutError):
            return _RetryPlan(True, _backoff(attempt), "timeout")

        if isinstance(exc, APIConnectionError):
            return _RetryPlan(True, _backoff(attempt), "connection-error")

        if isinstance(exc, APIStatusError):
            status_code = exc.status_code
            if status_code in NON_RETRYABLE_STATUS:
                # The whole point of the policy: stop here, loudly, immediately.
                return _RetryPlan(False, 0.0, f"http-{status_code}-not-retryable", status_code)
            if status_code == 429:
                wait = _retry_after_seconds(exc)
                return _RetryPlan(
                    True,
                    wait if wait is not None else _backoff(attempt),
                    "http-429" + ("-retry-after" if wait is not None else "-backoff"),
                    status_code,
                )
            if status_code >= 500:
                return _RetryPlan(True, _backoff(attempt), f"http-{status_code}", status_code)
            return _RetryPlan(False, 0.0, f"http-{status_code}", status_code)

        if isinstance(exc, httpx.TimeoutException):
            return _RetryPlan(True, _backoff(attempt), "timeout")

        return _RetryPlan(False, 0.0, f"unexpected-{type(exc).__name__}")

    @staticmethod
    def _raise_for(exc: Exception, plan: _RetryPlan, attempts: int) -> None:
        """Translate a provider failure into one of our three honest errors."""
        if plan.reason.startswith("timeout"):
            raise LLMTimeout(
                f"The model did not answer within the timeout (after {attempts} attempt(s)).",
                None,
                attempts,
            ) from exc
        if plan.status_code == 429:
            raise LLMRateLimited(
                f"The provider rate-limited this request (after {attempts} attempt(s)).",
                429,
                attempts,
            ) from exc
        if plan.status_code in (401, 403):
            raise LLMUnavailable(
                "The provider rejected our credentials (HTTP "
                f"{plan.status_code}). Not retried - a bad key stays bad.",
                plan.status_code,
                attempts,
            ) from exc
        if plan.status_code == 404:
            raise LLMUnavailable(
                "The provider has no endpoint for this model (HTTP 404). On OpenRouter this "
                "usually means the two privacy switches for free endpoints are still off.",
                404,
            ) from exc
        raise LLMUnavailable(
            f"The model provider failed: {type(exc).__name__}: {exc}", plan.status_code
        ) from exc

    # ---------------------------------------------------------------------- public
    def complete(self, messages: list[dict[str, str]]) -> Completion:
        """
        Send one chat completion, with the timeout and retry policy above.

        Returns a Completion, or raises exactly one of LLMTimeout /
        LLMRateLimited / LLMUnavailable. It never returns None and never lets a
        raw SDK exception escape upward, because the layers above should not have
        to know what library is underneath.
        """
        started = time.perf_counter()
        attempts = 0
        retry_log: list[str] = []
        last_exc: Exception | None = None
        last_plan = _RetryPlan(False)

        while attempts <= self.max_retries:
            attempts += 1
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=self.temperature,
                )
            except Exception as exc:  # noqa: BLE001 - classified immediately below
                last_exc = exc
                plan = self._classify(exc, attempts)
                last_plan = plan

                if not plan.retryable or attempts > self.max_retries:
                    plan.retries = retry_log
                    self._raise_for(exc, plan, attempts)

                retry_log.append(f"attempt{attempts}:{plan.reason}:wait={plan.wait_seconds:.2f}s")
                time.sleep(plan.wait_seconds)
                continue

            choice = response.choices[0]
            usage = response.usage
            return Completion(
                text=(choice.message.content or "").strip(),
                model=getattr(response, "model", self.model) or self.model,
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                duration_ms=int((time.perf_counter() - started) * 1000),
                attempts=attempts,
                finish_reason=choice.finish_reason,
                # A refusal is a normal, documented response - not an exception.
                # Reading it here means the layers above never crash on one.
                refusal=getattr(choice.message, "refusal", None),
            )

        # Only reachable if max_retries is negative; kept so the function has no
        # implicit `return None` path.
        assert last_exc is not None
        self._raise_for(last_exc, last_plan, attempts)
        raise AssertionError("unreachable")


_client: LLMClient | None = None


def get_client() -> LLMClient:
    """One client per process, built lazily so import never needs a key."""
    global _client
    if _client is None:
        _client = LLMClient()
    return _client


def reset_client() -> None:
    """Drop the cached client - used by tests that change the environment."""
    global _client
    _client = None
