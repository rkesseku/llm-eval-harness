"""Tests for the disk cache and the rate limiter (offline, no network)."""

from __future__ import annotations

import pytest

from llm_eval_harness.caching import (
    CachedLLMClient,
    DailyLimitExceeded,
    RateLimitedLLMClient,
    retry_after_seconds,
)
from llm_eval_harness.llm_client import CompletionResult, FakeLLMClient, ScriptedLLMClient


class TestCachedLLMClient:
    def test_second_call_is_served_from_disk(self, tmp_path) -> None:
        inner = FakeLLMClient(response='{"score": 4}')
        path = tmp_path / "cache.jsonl"
        client = CachedLLMClient(inner, path, model="m")
        first = client.complete(system="s", user="u", temperature=0.0, max_tokens=10)
        second = client.complete(system="s", user="u", temperature=0.0, max_tokens=10)
        assert first == second
        assert len(inner.calls) == 1
        assert (client.hits, client.misses) == (1, 1)

    def test_cache_survives_a_new_instance_and_offline_mode(self, tmp_path) -> None:
        path = tmp_path / "cache.jsonl"
        CachedLLMClient(FakeLLMClient(response="cached"), path, model="m").complete(
            system="s", user="u"
        )
        offline = CachedLLMClient(None, path, model="m")
        assert offline.complete(system="s", user="u").text == "cached"
        with pytest.raises(KeyError):
            offline.complete(system="s", user="other prompt")

    def test_prompt_text_is_not_written_to_disk(self, tmp_path) -> None:
        path = tmp_path / "cache.jsonl"
        client = CachedLLMClient(FakeLLMClient(), path, model="m")
        client.complete(system="SECRET SYSTEM", user="LICENSED ARTICLE TEXT")
        content = path.read_text(encoding="utf-8")
        assert "LICENSED ARTICLE TEXT" not in content
        assert "SECRET SYSTEM" not in content

    def test_key_depends_on_model_and_settings(self, tmp_path) -> None:
        a = CachedLLMClient(None, tmp_path / "a.jsonl", model="a")
        b = CachedLLMClient(None, tmp_path / "b.jsonl", model="b")
        kw = {"system": "s", "user": "u", "temperature": 0.0, "max_tokens": 10}
        assert a.key(**kw) != b.key(**kw)
        assert a.key(**kw) != a.key(**{**kw, "max_tokens": 11})

    def test_requires_model_without_inner_client(self, tmp_path) -> None:
        with pytest.raises(ValueError):
            CachedLLMClient(None, tmp_path / "x.jsonl")


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


class _RateLimitError(Exception):
    status_code = 429


class _FlakyClient:
    """Raises a 429 on the first call, then succeeds."""

    model = "flaky"

    def __init__(self, message: str) -> None:
        self.message = message
        self.calls = 0

    def complete(self, **_: object) -> CompletionResult:
        self.calls += 1
        if self.calls == 1:
            raise _RateLimitError(self.message)
        return CompletionResult("ok", 1, 1, 2, 1.0, "flaky")


class TestRateLimitedLLMClient:
    def test_waits_when_token_budget_is_spent(self) -> None:
        clock = _Clock()
        inner = ScriptedLLMClient(prompt_tokens=600, completion_tokens=400)  # 1,000 per call
        client = RateLimitedLLMClient(
            inner, tokens_per_minute=2000, sleep=clock.sleep, clock=clock.time
        )
        for _ in range(3):
            client.complete(system="s", user="u", max_tokens=100)
        assert len(inner.calls) == 3
        assert clock.slept and clock.now >= 60.0  # the third call had to wait

    def test_retries_after_provider_hint(self) -> None:
        clock = _Clock()
        inner = _FlakyClient("Error code: 429 rate_limit_exceeded. Please try again in 1.5s.")
        client = RateLimitedLLMClient(
            inner, tokens_per_minute=10_000, sleep=clock.sleep, clock=clock.time
        )
        assert client.complete(system="s", user="u").text == "ok"
        assert clock.slept == [1.5]
        assert client.retries == 1

    def test_daily_limit_raises_instead_of_retrying(self) -> None:
        clock = _Clock()
        inner = _FlakyClient("429 Rate limit reached on tokens per day (TPD): Limit 200000")
        client = RateLimitedLLMClient(
            inner, tokens_per_minute=10_000, sleep=clock.sleep, clock=clock.time
        )
        with pytest.raises(DailyLimitExceeded):
            client.complete(system="s", user="u")

    def test_can_wait_for_daily_quota_instead(self) -> None:
        clock = _Clock()
        inner = _FlakyClient("429 tokens per day (TPD): Limit 200000. Please try again in 4m25s.")
        client = RateLimitedLLMClient(
            inner, tokens_per_minute=10_000, wait_on_daily_limit=True,
            sleep=clock.sleep, clock=clock.time,
        )
        assert client.complete(system="s", user="u").text == "ok"
        assert clock.slept == [pytest.approx(270.0)]

    def test_other_errors_propagate(self) -> None:
        class Broken:
            model = "broken"

            def complete(self, **_: object) -> CompletionResult:
                raise RuntimeError("boom")

        client = RateLimitedLLMClient(Broken(), tokens_per_minute=100)
        with pytest.raises(RuntimeError, match="boom"):
            client.complete(system="s", user="u")

    def test_rejects_non_positive_budget(self) -> None:
        with pytest.raises(ValueError):
            RateLimitedLLMClient(FakeLLMClient(), tokens_per_minute=0)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Please try again in 2.5s.", 2.5),
        ("Please try again in 1m30s.", 90.0),
        ("Please try again in 850ms.", 0.85),
        ("no hint here", None),
    ],
)
def test_retry_after_seconds(message: str, expected: float | None) -> None:
    result = retry_after_seconds(message)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)
