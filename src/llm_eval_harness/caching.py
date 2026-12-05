"""
caching.py

Wrappers that make judge runs on free API tiers practical and repeatable.

- CachedLLMClient stores every response in an append-only JSONL file keyed by a
  hash of the request, so a rerun with the same prompts costs nothing and an
  analysis can be replayed offline from the cache alone.
- RateLimitedLLMClient keeps a rolling one-minute token and request budget and
  retries HTTP 429 responses after the delay the provider suggests. A per-day
  quota raises DailyLimitExceeded so a long run can stop and resume later.

Both implement the LLMClient protocol and can wrap any backend, including each other.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from llm_eval_harness.llm_client import CompletionResult, LLMClient

logger = logging.getLogger(__name__)


class DailyLimitExceeded(RuntimeError):
    """The provider's per-day quota is used up, so retrying today will not help."""


_RETRY_HINT = re.compile(r"try again in ([0-9hms.]+)")
_DURATION_PART = re.compile(r"([0-9.]+)(ms|h|m|s)")
_UNIT_SECONDS = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}


def retry_after_seconds(message: str) -> float | None:
    """Parse a hint such as 'Please try again in 1m2.5s' (or '850ms') from a 429 message."""
    match = _RETRY_HINT.search(message)
    if match is None:
        return None
    parts = _DURATION_PART.findall(match.group(1))
    if not parts:
        return None
    return sum(float(value) * _UNIT_SECONDS[unit] for value, unit in parts)


def _is_rate_limit(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) == 429 or "rate_limit" in str(exc).lower()


def _is_daily_limit(message: str) -> bool:
    return "per day" in message or "(TPD)" in message or "(RPD)" in message


class RateLimitedLLMClient:
    """Wraps an LLMClient with a tokens/requests-per-minute budget and 429 retries."""

    def __init__(
        self,
        inner: LLMClient,
        *,
        tokens_per_minute: int,
        requests_per_minute: int = 30,
        max_retries: int = 8,
        wait_on_daily_limit: bool = False,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if tokens_per_minute <= 0 or requests_per_minute <= 0:
            raise ValueError("per-minute budgets must be positive")
        self._inner = inner
        self._tpm = tokens_per_minute
        self._rpm = requests_per_minute
        self._max_retries = max_retries
        # Free tiers refill the daily token quota gradually, so an unattended run can wait
        # for it instead of stopping.
        self._wait_on_daily = wait_on_daily_limit
        self._sleep = sleep
        self._clock = clock
        self._window: deque[list[float]] = deque()  # [timestamp, tokens]
        self._lock = threading.Lock()
        self.model = getattr(inner, "model", "unknown")
        self.retries = 0

    def _reserve(self, estimate: int) -> list[float]:
        """Block until the rolling window has room, then record a reservation."""
        with self._lock:
            while True:
                now = self._clock()
                while self._window and now - self._window[0][0] >= 60.0:
                    self._window.popleft()
                used = sum(entry[1] for entry in self._window)
                fits = used + estimate <= self._tpm and len(self._window) < self._rpm
                if fits or not self._window:
                    entry = [now, float(estimate)]
                    self._window.append(entry)
                    return entry
                wait = max(0.05, 60.0 - (now - self._window[0][0]))
                if wait > 30:
                    logger.info("%s: per-minute budget spent, waiting %.0fs", self.model, wait)
                self._sleep(wait)

    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> CompletionResult:
        # Roughly four characters per token for English prompts, plus a typical completion
        # (judges answer in far fewer tokens than their cap). Real usage replaces it later.
        estimate = (len(system) + len(user)) // 4 + min(max_tokens, 256)
        attempt = 0
        while True:
            entry = self._reserve(estimate)
            try:
                result = self._inner.complete(
                    system=system, user=user, temperature=temperature, max_tokens=max_tokens
                )
            except Exception as exc:
                if not _is_rate_limit(exc):
                    raise
                message = str(exc)
                if _is_daily_limit(message):
                    if not self._wait_on_daily:
                        raise DailyLimitExceeded(message) from exc
                    wait = min(1800.0, (retry_after_seconds(message) or 600.0) + 5.0)
                    logger.info("%s: daily quota spent, waiting %.0fs", self.model, wait)
                    self._sleep(wait)
                    continue
                if attempt >= self._max_retries:
                    raise
                self.retries += 1
                # Cap the wait: a long hint usually means another quota; retrying soon is cheap.
                wait = min(120.0, retry_after_seconds(message) or min(60.0, 2.0**attempt))
                logger.warning("%s: HTTP 429, retry %d in %.1fs: %s", self.model, self.retries,
                               wait, message[:160])
                self._sleep(wait)
                attempt += 1
                continue
            with self._lock:
                entry[1] = float(result.total_tokens)  # replace the estimate with real usage
            return result


class CachedLLMClient:
    """Wraps an LLMClient with an append-only JSONL response cache on disk.

    The key is a SHA-256 of (model, system, user, temperature, max_tokens). Only the key
    and the response are written, never the prompt, so a cache built from licensed text
    can be shared. With ``offline=True`` (or no inner client) a cache miss raises KeyError
    instead of calling the provider, which is how tests and the CI replay run.
    """

    def __init__(
        self,
        inner: LLMClient | None,
        path: str | Path,
        *,
        model: str | None = None,
        offline: bool = False,
    ) -> None:
        if inner is None and model is None:
            raise ValueError("pass model= when no inner client is given")
        self._inner = inner
        self._path = Path(path)
        self.model = model or getattr(inner, "model", "unknown")
        self._offline = offline or inner is None
        self._lock = threading.Lock()
        self._store: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        if self._path.exists():
            with self._path.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        row = json.loads(line)
                        self._store[row["key"]] = row["result"]

    def key(self, *, system: str, user: str, temperature: float, max_tokens: int) -> str:
        payload = json.dumps(
            [self.model, system, user, round(float(temperature), 4), int(max_tokens)],
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def __contains__(self, key: object) -> bool:
        return key in self._store

    def __len__(self) -> int:
        return len(self._store)

    def complete(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> CompletionResult:
        key = self.key(system=system, user=user, temperature=temperature, max_tokens=max_tokens)
        cached = self._store.get(key)
        if cached is not None:
            self.hits += 1
            return CompletionResult(**cached)
        if self._offline or self._inner is None:
            raise KeyError(f"cache miss for {self.model} in offline mode ({key[:12]})")
        self.misses += 1
        result = self._inner.complete(
            system=system, user=user, temperature=temperature, max_tokens=max_tokens
        )
        record = asdict(result)
        with self._lock:
            self._store[key] = record
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"key": key, "result": record}, ensure_ascii=False) + "\n")
        return result
