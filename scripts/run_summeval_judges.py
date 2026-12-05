"""Score a SummEval subset with four Groq-hosted judges and write the score table.

    python scripts/run_summeval_judges.py            # calls Groq for cache misses
    python scripts/run_summeval_judges.py --offline  # rebuilds the table from the cache only

Needs GROQ_API_KEY for the online run and the raw data from scripts/download_summeval.sh.
Every judge response is cached in docs/results/judge_cache/, so reruns are free.

Subset: 25 articles are drawn with a fixed seed, judges score them in article-id order,
and the analysis uses the first N_DOCS of them (6 articles x 16 systems = 96 summaries).
Groq's free tier allows 200,000 tokens per model per day, about 125 summaries per judge
with both tasks, so N_DOCS was set to what every judge could finish within that quota.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from llm_eval_harness.meta.run import JudgeSpec, run_judges, write_rows
from llm_eval_harness.meta.summeval import first_documents, load_summeval, sample_documents

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
POOL_DOCS = 25  # seeded draw of articles that the judges work through in id order
N_DOCS = 6  # articles analysed: 6 x 16 systems = 96 summaries
SEED = 0

# Limits are the free-tier per-model values Groq reported on 2026-12-04: 8,000 tokens per
# minute (6,000 for allam-2-7b) and 200,000 tokens per day. Requests per minute are
# kept conservative.
JUDGES = [
    JudgeSpec("openai/gpt-oss-120b", 8000, extra_params={"reasoning_effort": "low"}),
    JudgeSpec("openai/gpt-oss-20b", 8000, extra_params={"reasoning_effort": "low"}),
    JudgeSpec("qwen/qwen3.8-27b", 8000, extra_params={"reasoning_format": "hidden"}),
    JudgeSpec("allam-2-7b", 6000),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="use the cache only")
    parser.add_argument("--n-docs", type=int, default=N_DOCS)
    parser.add_argument("--judge", action="append", help="run only these models (repeatable)")
    parser.add_argument(
        "--wait-for-quota", action="store_true",
        help="when the daily token quota runs out, wait for it to refill instead of stopping",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    pool = sample_documents(
        load_summeval(
            ROOT / "data/raw/model_annotations.aligned.jsonl",
            ROOT / "data/raw/summeval_mteb.parquet",
        ),
        POOL_DOCS,
        seed=SEED,
    )
    items = first_documents(pool, args.n_docs)
    judges = [j for j in JUDGES if not args.judge or j.model in args.judge]
    start = time.time()

    def progress(msg: str) -> None:
        if msg.split(": ")[1].split()[0] in {"1", "25", "50", "75", "96", "100", "200", "400"}:
            print(f"[{time.time() - start:7.0f}s] {msg}", flush=True)

    rows, status = run_judges(
        items, judges, RESULTS / "judge_cache", offline=args.offline, progress=progress,
        wait_on_daily_limit=args.wait_for_quota,
    )
    print(json.dumps(status, indent=2))
    if rows and len(judges) == len(JUDGES):
        write_rows(rows, RESULTS / "summeval_judge_scores.csv")
        errors = sum(1 for r in rows if r["error"])
        print(f"wrote {len(rows)} rows ({errors} with errors)")
    return 0 if all(s == "complete" for s in status.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
