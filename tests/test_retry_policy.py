"""
The retry policy itself, tested without a network.

Stage 4's rules are only worth writing down if they are enforced, and "was that
retried?" is exactly the kind of claim that quietly stops being true. So the client
is driven here with a fake transport that fails in a chosen way, and the assertions
are on *how many calls were made* and *how long we intended to wait* - not on
elapsed wall-clock time.

I added the `attempts` field these tests rely on after running the bad-key
checkpoint by hand: the only evidence I had that a 401 wasn't retried was that the
command felt fast. Timing evidence rots. This does not.
"""

from __future__ import annotations

import httpx
import pytest
from openai import APIConnectionError, APIStatusError, APITimeoutError

from app.llm.client import (
    NON_RETRYABLE_STATUS,
    LLMClient,
    LLMError,
    LLMRateLimited,
    LLMTimeout,
    LLMUnavailable,
    _backoff,
    _retry_after_seconds,
)

REQUEST = httpx.Request("POST", "http://test.invalid/v1/chat/completions")


def status_error(status: int, headers: dict[str, str] | None = None) -> APIStatusError:
    response = httpx.Response(status, request=REQUEST, headers=headers or {}, json={"error": "no"})
    return APIStatusError("boom", response=response, body=None)


class ExplodingClient:
    """Stands in for the OpenAI SDK client and always raises, counting calls."""

    def __init__(self, exc: Exception) -> None:
        self.exc = exc
        self.calls = 0
        outer = self

        class Completions:
            @staticmethod
            def create(**_: object) -> None:
                outer.calls += 1
                raise outer.exc

        class Chat:
            completions = Completions()

        self.chat = Chat()


def build_client(exc: Exception, max_retries: int = 2) -> tuple[LLMClient, ExplodingClient]:
    """
    A real LLMClient with a fake transport underneath.

    `__new__` skips `__init__` so no API key, base URL or network is needed - the
    logic under test is the retry loop, not the constructor.
    """
    client = LLMClient.__new__(LLMClient)
    fake = ExplodingClient(exc)
    client._client = fake  # type: ignore[assignment]
    client.model = "fake-model"
    client.temperature = 0.0
    client.max_retries = max_retries
    client.timeout_seconds = 30.0
    return client, fake


@pytest.fixture(autouse=True)
def no_real_sleeping(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """
    Record intended backoff instead of serving it.

    A test suite that actually slept through 1s + 2s of backoff would be a suite
    people skip. The waits are asserted, not endured.
    """
    waits: list[float] = []
    monkeypatch.setattr("app.llm.client.time.sleep", waits.append)
    return waits


# ------------------------------------------------------------- never retried
@pytest.mark.parametrize("status", sorted(NON_RETRYABLE_STATUS))
def test_client_errors_are_never_retried(status: int, no_real_sleeping: list[float]) -> None:
    """400/401/403/404/422: the provider told us about the request. Asking again
    cannot change the answer, so asking again is just paying to be wrong."""
    client, fake = build_client(status_error(status))

    with pytest.raises(LLMError) as caught:
        client.complete([{"role": "user", "content": "hi"}])

    assert fake.calls == 1, f"HTTP {status} was retried"
    assert caught.value.attempts == 1
    assert no_real_sleeping == [], f"backed off on a non-retryable HTTP {status}"


def test_a_bad_key_says_so_in_plain_language() -> None:
    client, _ = build_client(status_error(401))
    with pytest.raises(LLMUnavailable) as caught:
        client.complete([{"role": "user", "content": "hi"}])

    assert caught.value.status_code == 401
    assert "bad key stays bad" in str(caught.value)


def test_404_mentions_the_openrouter_privacy_switches() -> None:
    """
    The error message earns its keep here.

    A free-model 404 looks exactly like a broken URL, and the real cause is two
    privacy toggles being off. The message that cost me time is now in the code so
    it cannot cost me that time twice.
    """
    client, _ = build_client(status_error(404))
    with pytest.raises(LLMUnavailable) as caught:
        client.complete([{"role": "user", "content": "hi"}])
    assert "privacy switches" in str(caught.value)


# ------------------------------------------------------------------ retried
def test_timeouts_are_retried_then_surface_as_a_timeout(no_real_sleeping: list[float]) -> None:
    client, fake = build_client(APITimeoutError(request=REQUEST))

    with pytest.raises(LLMTimeout) as caught:
        client.complete([{"role": "user", "content": "hi"}])

    assert fake.calls == 3  # 1 initial + 2 retries
    assert caught.value.attempts == 3
    assert len(no_real_sleeping) == 2


def test_connection_errors_are_retried(no_real_sleeping: list[float]) -> None:
    client, fake = build_client(APIConnectionError(request=REQUEST))
    with pytest.raises(LLMUnavailable):
        client.complete([{"role": "user", "content": "hi"}])
    assert fake.calls == 3
    assert len(no_real_sleeping) == 2


def test_server_errors_are_retried(no_real_sleeping: list[float]) -> None:
    client, fake = build_client(status_error(503))
    with pytest.raises(LLMUnavailable):
        client.complete([{"role": "user", "content": "hi"}])
    assert fake.calls == 3
    assert len(no_real_sleeping) == 2


def test_rate_limits_are_retried_with_backoff(no_real_sleeping: list[float]) -> None:
    client, fake = build_client(status_error(429))

    with pytest.raises(LLMRateLimited) as caught:
        client.complete([{"role": "user", "content": "hi"}])

    assert fake.calls == 3
    assert caught.value.status_code == 429
    # Exponential, not flat: the second wait must exceed the first.
    assert no_real_sleeping[1] > no_real_sleeping[0]


def test_retry_after_is_obeyed_instead_of_guessed(no_real_sleeping: list[float]) -> None:
    """When the provider says how long to wait, guessing is strictly worse."""
    client, _ = build_client(status_error(429, {"retry-after": "7"}))
    with pytest.raises(LLMRateLimited):
        client.complete([{"role": "user", "content": "hi"}])
    assert no_real_sleeping == [7.0, 7.0]


def test_max_retries_zero_means_exactly_one_attempt(no_real_sleeping: list[float]) -> None:
    client, fake = build_client(status_error(500), max_retries=0)
    with pytest.raises(LLMUnavailable):
        client.complete([{"role": "user", "content": "hi"}])
    assert fake.calls == 1
    assert no_real_sleeping == []


# ------------------------------------------------------ backoff and Retry-After
def test_backoff_grows_and_always_carries_jitter() -> None:
    for attempt, base in ((1, 1), (2, 2), (3, 4)):
        waits = {_backoff(attempt) for _ in range(20)}
        assert all(base <= wait <= base + 0.25 for wait in waits)
        # Jitter must actually vary, or a thundering herd stays a herd.
        assert len(waits) > 1


def test_retry_after_parses_seconds_and_http_dates_and_survives_junk() -> None:
    """
    Both header formats, because handling only the number is a real bug.

    MDN documents seconds *and* an HTTP date. A provider that sends the date form
    to code expecting an int either crashes or silently waits zero.
    """
    assert _retry_after_seconds(status_error(429, {"retry-after": "12"})) == 12.0

    from email.utils import format_datetime
    from datetime import datetime, timedelta, timezone

    soon = datetime.now(timezone.utc) + timedelta(seconds=30)
    parsed = _retry_after_seconds(status_error(429, {"retry-after": format_datetime(soon)}))
    assert parsed is not None and 25 <= parsed <= 31

    # A past date must clamp to zero, never go negative.
    past = datetime.now(timezone.utc) - timedelta(seconds=60)
    assert _retry_after_seconds(status_error(429, {"retry-after": format_datetime(past)})) == 0.0

    # Junk and absence both fall back to our own backoff rather than raising.
    assert _retry_after_seconds(status_error(429, {"retry-after": "next tuesday"})) is None
    assert _retry_after_seconds(status_error(429)) is None
