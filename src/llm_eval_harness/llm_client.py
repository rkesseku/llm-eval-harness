"""
llm_client.py

Thin wrapper around an LLM provider with timing and token tracking.

The LLMClient protocol defines what every backend must implement: a single
`complete(...)` call that returns a CompletionResult. This lets evaluators and
the runner depend on the protocol, not on any specific vendor SDK -- so we can
swap Groq for OpenAI, Anthropic, or a fake in-memory client without touching
business logic.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class CompletionResult:
    """Result of one LLM call. Lightweight container, not a Pydantic model."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    model: str


@runtime_checkable
class LLMClient(Protocol):
    """Protocol every LLM backend must implement."""

    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> CompletionResult: ...


class GroqClient:
    """Concrete LLMClient backed by Groq's hosted models."""

    # Groq retired the Llama 3.x models from its catalogue in 2026; gpt-oss-120b replaces them.
    DEFAULT_MODEL = "openai/gpt-oss-120b"

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        extra_params: dict[str, Any] | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        # Imported lazily so offline use (fake clients, CI gate) needs no vendor SDK.
        from dotenv import load_dotenv
        from groq import Groq

        load_dotenv()
        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError(
                "GROQ_API_KEY not set. Copy .env.example to .env and add your key."
            )
        # timeout / max_retries default to the SDK's own values when not given. Pass
        # max_retries=0 when an outer RateLimitedLLMClient handles retries.
        options: dict[str, Any] = {}
        if timeout is not None:
            options["timeout"] = timeout
        if max_retries is not None:
            options["max_retries"] = max_retries
        self._client = Groq(api_key=key, **options)
        self.model = model or self.DEFAULT_MODEL
        # Provider-specific options sent with every request, e.g. {"reasoning_effort": "low"}
        # for gpt-oss or {"reasoning_format": "hidden"} for Qwen reasoning models.
        self._extra_params = dict(extra_params or {})

    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> CompletionResult:
        start = time.perf_counter()
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            **self._extra_params,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        text = response.choices[0].message.content or ""
        usage = response.usage

        return CompletionResult(
            text=text,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            latency_ms=elapsed_ms,
            model=self.model,
        )


class FakeLLMClient:
    """In-memory LLM client for tests. Returns canned responses.

    Use this in pytest so tests don't hit the network or burn API quota.
    """

    def __init__(self, *, response: str = "OK", tokens: int = 10) -> None:
        self._response = response
        self._tokens = tokens
        self.calls: list[dict[str, object]] = []  # for assertions in tests

    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> CompletionResult:
        self.calls.append(
            {
                "system": system,
                "user": user,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        return CompletionResult(
            text=self._response,
            prompt_tokens=self._tokens,
            completion_tokens=self._tokens,
            total_tokens=self._tokens * 2,
            latency_ms=0.1,
            model="fake",
        )


class ScriptedLLMClient:
    """Deterministic offline client with scripted responses and fixed latency/usage.

    `responses` maps a substring to a canned reply; the first key found in the
    user message wins, otherwise `default` is returned. Latency and token usage
    are constants, so latency/cost regression runs are fully reproducible and
    need no network or secrets.
    """

    def __init__(
        self,
        *,
        responses: dict[str, str] | None = None,
        default: str = "OK",
        latency_ms: float = 100.0,
        prompt_tokens: int = 50,
        completion_tokens: int = 20,
        model: str = "scripted",
    ) -> None:
        self._responses = dict(responses or {})
        self._default = default
        self._latency_ms = latency_ms
        self._prompt_tokens = prompt_tokens
        self._completion_tokens = completion_tokens
        self.model = model
        self.calls: list[dict[str, object]] = []

    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> CompletionResult:
        self.calls.append({"system": system, "user": user})
        text = self._default
        for key, reply in self._responses.items():
            if key in user:
                text = reply
                break
        return CompletionResult(
            text=text,
            prompt_tokens=self._prompt_tokens,
            completion_tokens=self._completion_tokens,
            total_tokens=self._prompt_tokens + self._completion_tokens,
            latency_ms=self._latency_ms,
            model=self.model,
        )
