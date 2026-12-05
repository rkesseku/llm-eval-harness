"""
meta/run.py

Score SummEval summaries with several LLM judges through the harness's own
evaluators, with every response cached on disk.

Each judge model runs in its own thread with its own rate limiter, because Groq's
free-tier limits are per model. Summaries are processed article by article, so if
a daily quota runs out the finished articles are complete for that judge and a
later rerun picks up where the cache stops.
"""

from __future__ import annotations

import csv
import logging
import re
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llm_eval_harness.caching import CachedLLMClient, DailyLimitExceeded, RateLimitedLLMClient
from llm_eval_harness.evaluators.base import Evaluator
from llm_eval_harness.evaluators.correctness import CorrectnessEvaluator
from llm_eval_harness.evaluators.groundedness import GroundednessEvaluator
from llm_eval_harness.llm_client import LLMClient
from llm_eval_harness.meta.summeval import SummaryItem

logger = logging.getLogger(__name__)

# Judge dimension -> (evaluator class, SummEval dimension it is compared with).
TASKS: dict[str, tuple[type[Evaluator], str]] = {
    "groundedness": (GroundednessEvaluator, "consistency"),
    "correctness": (CorrectnessEvaluator, "relevance"),
}
JUDGE_MAX_TOKENS = 1024  # room for a reasoning model to think before the JSON answer


@dataclass(frozen=True)
class JudgeSpec:
    """A judge model and the per-model limits of the account it runs on."""

    model: str
    tokens_per_minute: int
    requests_per_minute: int = 30
    extra_params: dict[str, Any] = field(default_factory=dict)

    @property
    def slug(self) -> str:
        return re.sub(r"[^A-Za-z0-9._-]+", "_", self.model)


def cache_path(cache_dir: str | Path, spec: JudgeSpec) -> Path:
    return Path(cache_dir) / f"{spec.slug}.jsonl"


def build_client(
    spec: JudgeSpec,
    cache_dir: str | Path,
    *,
    offline: bool,
    backend: Callable[[JudgeSpec], LLMClient] | None = None,
    wait_on_daily_limit: bool = False,
) -> CachedLLMClient:
    """Cache outermost, so a cache hit never waits on the rate limiter."""
    if offline:
        return CachedLLMClient(None, cache_path(cache_dir, spec), model=spec.model, offline=True)
    if backend is None:
        from llm_eval_harness.llm_client import GroqClient

        def backend(s: JudgeSpec) -> LLMClient:
            return GroqClient(
                model=s.model, extra_params=s.extra_params, timeout=90.0, max_retries=0
            )

    limited = RateLimitedLLMClient(
        backend(spec),
        tokens_per_minute=int(spec.tokens_per_minute * 0.95),
        requests_per_minute=spec.requests_per_minute,
        wait_on_daily_limit=wait_on_daily_limit,
    )
    return CachedLLMClient(limited, cache_path(cache_dir, spec), model=spec.model)


def score_items(
    items: Iterable[SummaryItem],
    client: LLMClient,
    *,
    tasks: Iterable[str] = tuple(TASKS),
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Run each task's evaluator on each item and return one row per (item, task)."""
    evaluators = {t: TASKS[t][0](client, max_tokens=JUDGE_MAX_TOKENS) for t in tasks}
    rows: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        for task, evaluator in evaluators.items():
            case = item.groundedness_case() if task == "groundedness" else item.correctness_case()
            result = evaluator.evaluate(case, item.summary)
            if result.error and "DailyLimitExceeded" in result.reasoning:
                raise DailyLimitExceeded(result.error)
            human_dim = TASKS[task][1]
            rows.append(
                {
                    "item_id": item.item_id,
                    "doc_id": item.doc_id,
                    "system_id": item.system_id,
                    "judge": getattr(client, "model", "unknown"),
                    "task": task,
                    "human_dimension": human_dim,
                    "judge_score": result.details.get("raw_score") if not result.error else None,
                    "error": (result.error or "")[:200],
                    "tokens": result.tokens_used,
                    "summary_words": len(item.summary.split()),
                    "expert_1": item.expert[human_dim][0],
                    "expert_2": item.expert[human_dim][1],
                    "expert_3": item.expert[human_dim][2],
                    "crowd_mean": sum(item.crowd[human_dim]) / len(item.crowd[human_dim]),
                }
            )
        if progress is not None:
            progress(f"{getattr(client, 'model', '?')}: {i + 1} summaries scored")
    return rows


def run_judges(
    items: list[SummaryItem],
    specs: list[JudgeSpec],
    cache_dir: str | Path,
    *,
    offline: bool = False,
    backend: Callable[[JudgeSpec], LLMClient] | None = None,
    progress: Callable[[str], None] | None = None,
    wait_on_daily_limit: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Score `items` with every judge in parallel. Returns rows and a status per judge."""
    all_rows: list[dict[str, Any]] = []
    status: dict[str, str] = {}
    lock = threading.Lock()

    def worker(spec: JudgeSpec) -> None:
        client = build_client(
            spec, cache_dir, offline=offline, backend=backend,
            wait_on_daily_limit=wait_on_daily_limit,
        )
        try:
            rows = score_items(items, client, progress=progress)
            state = "complete"
        except DailyLimitExceeded as exc:
            rows, state = [], f"stopped at daily limit: {str(exc)[:160]}"
            logger.warning("%s %s", spec.model, state)
        with lock:
            all_rows.extend(rows)
            status[spec.model] = state

    threads = [threading.Thread(target=worker, args=(s,), daemon=True) for s in specs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return all_rows, status


def write_rows(rows: list[dict[str, Any]], path: str | Path) -> None:
    if not rows:
        raise ValueError("no rows to write")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (r["judge"], r["task"], r["doc_id"], r["system_id"]))
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
