"""
meta/summeval.py

Load SummEval (Fabbri et al., 2021) and turn it into harness TestCases.

SummEval has 1,600 summaries: 100 CNN/DailyMail test articles, each summarized by
16 systems, and each summary rated 1-5 by three experts on coherence, consistency,
fluency and relevance. Two of those dimensions line up with judges the harness
already ships:

- consistency ("is every fact in the summary supported by the article?") is what
  GroundednessEvaluator scores, with the article as the retrieved context;
- relevance ("does the summary keep the important content?") is closest to what
  CorrectnessEvaluator scores against a reference summary.

The official annotation file has no article text, so the text is joined in from the
mteb/summeval mirror by article id. Run scripts/download_summeval.sh first.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from llm_eval_harness.models import TestCase

DIMENSIONS = ("coherence", "consistency", "fluency", "relevance")
SUMMARY_TASK = "Summarize the news article in a few sentences."


@dataclass(frozen=True)
class SummaryItem:
    """One SummEval summary with its source, a reference and the expert ratings."""

    doc_id: str
    system_id: str
    summary: str
    article: str
    reference: str
    expert: dict[str, tuple[int, ...]] = field(default_factory=dict)  # dimension -> 3 ratings
    crowd: dict[str, tuple[int, ...]] = field(default_factory=dict)  # dimension -> 5 ratings

    @property
    def item_id(self) -> str:
        return f"{self.doc_id}:{self.system_id}"

    def expert_mean(self, dimension: str) -> float:
        ratings = self.expert[dimension]
        return sum(ratings) / len(ratings)

    def groundedness_case(self) -> TestCase:
        return TestCase(
            id=self.item_id,
            input=SUMMARY_TASK,
            context=self.article,
            tags=["summeval", "consistency"],
            metadata={"doc_id": self.doc_id, "system_id": self.system_id},
        )

    def correctness_case(self) -> TestCase:
        return TestCase(
            id=self.item_id,
            input=SUMMARY_TASK,
            expected_output=self.reference,
            tags=["summeval", "relevance"],
            metadata={"doc_id": self.doc_id, "system_id": self.system_id},
        )


def _clean(text: str) -> str:
    return " ".join(text.split())


def load_summeval(
    annotations_path: str | Path = "data/raw/model_annotations.aligned.jsonl",
    articles_path: str | Path = "data/raw/summeval_mteb.parquet",
    articles: dict[str, str] | None = None,
) -> list[SummaryItem]:
    """Join the official annotations with the source articles.

    `articles` (doc id -> text) may be passed directly, which tests use to avoid
    reading a parquet file.
    """
    if articles is None:
        import pandas as pd  # optional dependency, only needed for the real data

        frame = pd.read_parquet(articles_path, columns=["id", "text"])
        articles = dict(zip(frame["id"], frame["text"], strict=True))

    items: list[SummaryItem] = []
    with Path(annotations_path).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            doc_id = row["id"]
            if doc_id not in articles:
                raise KeyError(f"no article text for {doc_id}")
            items.append(
                SummaryItem(
                    doc_id=doc_id,
                    system_id=row["model_id"],
                    summary=_clean(row["decoded"]),
                    article=_clean(articles[doc_id]),
                    # The first reference is the original CNN/DailyMail highlight.
                    reference=_clean(row["references"][0]),
                    expert={
                        d: tuple(int(a[d]) for a in row["expert_annotations"]) for d in DIMENSIONS
                    },
                    crowd={
                        d: tuple(int(a[d]) for a in row["turker_annotations"]) for d in DIMENSIONS
                    },
                )
            )
    return items


def sample_documents(
    items: list[SummaryItem], n_docs: int, *, seed: int = 0
) -> list[SummaryItem]:
    """Keep every summary of `n_docs` randomly chosen articles.

    Sampling whole articles (rather than single summaries) keeps all 16 systems per
    article, so judges are compared on the same source text, and it lets the
    bootstrap resample articles as clusters.
    """
    doc_ids = sorted({item.doc_id for item in items})
    if n_docs > len(doc_ids):
        raise ValueError(f"asked for {n_docs} articles, only {len(doc_ids)} available")
    chosen = set(random.Random(seed).sample(doc_ids, n_docs))
    return sorted(
        (item for item in items if item.doc_id in chosen),
        key=lambda item: (item.doc_id, int(item.system_id.lstrip("M"))),
    )


def first_documents(items: list[SummaryItem], n_docs: int) -> list[SummaryItem]:
    """Keep the summaries of the first `n_docs` articles in article-id order.

    Article ids are content hashes, so id order is unrelated to the ratings. Judges score
    articles in this order, which lets a run cut short by a daily quota be trimmed to the
    articles every judge finished.
    """
    keep = set(sorted({item.doc_id for item in items})[:n_docs])
    return [item for item in items if item.doc_id in keep]
