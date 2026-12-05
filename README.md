# Can You Trust an LLM Judge?

[![CI](https://github.com/rkesseku/llm-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/rkesseku/llm-eval-harness/actions/workflows/ci.yml)

Teams that ship LLM features often let a second model grade the answers before each release, because human review is slow and costly. That gate is only as good as the grader, and a grader that disagrees with people blocks good releases or passes bad ones. This repository is an evaluation and regression-gate harness for LLM applications, and a study of whether its own judges can be trusted.

**Headline.** On 88 news summaries, a free judge (gpt-oss-20b) caught 12 of the 13 that experts rated unfaithful. Of the 15 it flagged, 12 were real problems.

**Against the known bar.** For faithfulness, the best free judges agree with experts as closely as experts agree with each other, and more closely than GPT-4 did in the published G-Eval study on the same data (Spearman 0.78 to 0.81 against 0.51). For relevance they fall short of both (0.37 to 0.43 against 0.55).

**Practical call.** A free judge can gate faithfulness today. Relevance scores need a person in the loop and a check for a drift toward longer answers.

![Agreement with experts on SummEval, per judge, against the inter-expert band and G-Eval-4](docs/brief/figures/bar.png)

Read the [two-page brief](docs/brief/brief.pdf) or the [technical report](docs/brief/technical_report.pdf).

## Technical details

**Data.** [SummEval](https://github.com/Yale-LILY/SummEval) (Fabbri et al., 2021, MIT license) has 1,600 summaries of 100 CNN/DailyMail articles by 16 systems, each rated 1 to 5 by three experts and five crowd workers. The harness's unchanged `GroundednessEvaluator` (article as context) scores SummEval's *consistency*, and `CorrectnessEvaluator` (the CNN/DailyMail highlight as reference) scores *relevance*. `scripts/download_summeval.sh` fetches the data into `data/raw/`, which is not committed.

**Judges and subset.** Four open models on Groq's free tier in December 2026: openai/gpt-oss-120b, openai/gpt-oss-20b, qwen/qwen3.8-27b and allam-2-7b, at temperature 0. The free tier allows 200,000 tokens per model per day, so the study uses the first 6 articles (in id order) of a seeded draw of 25. That is 96 summaries, each scored on both dimensions by all four judges (768 calls). Eight consistency calls failed (seven from gpt-oss-120b, one from allam-2-7b), and those summaries are left out for every judge, which leaves 88.

**Statistics.** Each judge is compared with the mean of two experts, rotating the held-out expert, and the inter-expert ceiling is the held-out expert against the same reference. Intervals are 95% bootstraps over articles (2,000 resamples).

| | Consistency ρ | Consistency κ | Relevance ρ | Relevance κ | Length bias, relevance |
|:--|:--:|:--:|:--:|:--:|:--:|
| One expert vs the other two | 0.77 (0.65, 0.84) | 0.91 (0.84, 0.94) | 0.50 (0.40, 0.61) | 0.46 (0.32, 0.57) | 0.02 (−0.03, 0.05) |
| gpt-oss-120b | 0.75 (0.57, 0.87) | 0.71 (0.36, 0.88) | 0.34 (0.20, 0.47) | 0.17 (0.07, 0.31) | 0.17 (−0.06, 0.52) |
| gpt-oss-20b | 0.81 (0.66, 0.90) | 0.71 (0.31, 0.89) | 0.35 (0.26, 0.44) | 0.24 (0.13, 0.36) | 0.20 (−0.02, 0.53) |
| qwen3.8-27b | 0.79 (0.68, 0.87) | 0.75 (0.52, 0.88) | 0.38 (0.18, 0.51) | 0.31 (0.17, 0.44) | 0.24 (0.04, 0.44) |
| allam-2-7b | 0.43 (0.28, 0.62) | 0.42 (0.18, 0.58) | 0.35 (0.16, 0.54) | 0.33 (0.18, 0.50) | 0.03 (−0.19, 0.26) |
| Jury of 3 small judges | 0.69 (0.58, 0.83) | 0.80 (0.57, 0.93) | 0.41 (0.24, 0.51) | 0.35 (0.23, 0.48) | 0.20 (−0.02, 0.48) |
| Crowd workers (mean of 5) | 0.07 (−0.11, 0.26) | 0.03 (−0.08, 0.18) | 0.03 (−0.09, 0.15) | 0.00 (−0.13, 0.16) | −0.09 (−0.31, 0.16) |

ρ is Spearman, κ is quadratic weighted kappa on rounded scores, and length bias is the partial Spearman of score with summary length given the expert mean.

- **Faithfulness ranking matches the ceiling.** The gaps for gpt-oss-20b (+0.05, CI −0.06 to 0.11), qwen3.8-27b and gpt-oss-120b all include zero. Exact scores agree less well than the experts' (κ 0.71 to 0.75 against 0.91).
- **Relevance falls short.** Every judge is 0.12 to 0.17 below the ceiling, and qwen3.8-27b favours longer summaries.
- **Juries and calibration help a little.** The jury of three small judges has the best relevance ρ and κ but does not close the gap. Isotonic calibration on held-out articles fixes the scale (gpt-oss-120b's relevance error falls from 1.16 to 0.55 points) without improving rankings.
- **Known bar.** G-Eval with GPT-4 (Liu et al., 2023) reports within-article Spearman of 0.507 for consistency and 0.547 for relevance. On that statistic the free judges reach 0.76 to 0.81 and 0.37 to 0.43. The samples and prompts differ, so this shows direction, not an exact ranking.
- **Crowd workers are no substitute for experts on this task**, which repeats the finding of Fabbri et al. (2021).
- Position bias does not apply, because SummEval rates summaries one at a time.

Full results are in `docs/results/judge_agreement.json`.

### Reproduce the study

```bash
pip install -e ".[dev,meta]"
bash scripts/download_summeval.sh                 # SummEval annotations and article text
python scripts/run_summeval_judges.py --offline   # rebuild scores from the committed cache
python scripts/analyze_summeval.py                # statistics, written to docs/results/
Rscript docs/brief/make_figures.R                 # figures
```

Every judge response is cached in `docs/results/judge_cache/`, keyed by a hash of the request with no prompt text, so the offline rebuild needs no API key. Without `--offline` the script calls Groq for cache misses and needs `GROQ_API_KEY`. Calls are rate-limited to each model's per-minute budget, and `--wait-for-quota` waits for the daily quota to refill instead of stopping.

### References

- Fabbri, A. R., Kryściński, W., McCann, B., Xiong, C., Socher, R., & Radev, D. (2021). SummEval: Re-evaluating summarization evaluation. *Transactions of the Association for Computational Linguistics, 9*, 391–409. https://doi.org/10.1162/tacl_a_00373
- Liu, Y., Iter, D., Xu, Y., Wang, S., Xu, R., & Zhu, C. (2023). G-Eval: NLG evaluation using GPT-4 with better human alignment. In *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing* (pp. 2511–2522). https://doi.org/10.18653/v1/2023.emnlp-main.153

## The harness

The judges above are part of a reusable evaluation framework. It scores correctness and groundedness, runs deterministic safety checks, tracks cost and latency, and fails a CI job when results regress against a stored baseline.

### What's implemented today

- ✅ **LLM-as-judge correctness scoring**: graded on a 1–5 semantic scale, normalized to [0, 1]
- ✅ **Groundedness evaluator**: an LLM-as-judge check that every claim in a RAG answer is supported by the retrieved context
- ✅ **Safety evaluator (deterministic, no LLM or network)**: validated PII detection with a redaction helper (email, US phone, SSN with invalid-range rejection, credit card with Luhn check, IPv4, optional IBAN with mod-97 check), configurable refusal detection (expected-but-missing / unexpected), and prompt-injection signal detection in inputs and retrieved context. Findings are stored per result and never contain raw PII
- ✅ **Latency & cost tracking**: per-case latency and prompt/completion tokens of the system under test are recorded in the report, and a pricing table (YAML/JSON) turns tokens into cost
- ✅ **Regression gate**: absolute thresholds (p50/p95 latency, mean cost per case, max total cost, per-evaluator min pass rate) plus comparison against a stored baseline JSON with configurable tolerances
- ✅ **`llm-eval` CLI**: `llm-eval run --suite ... --baseline ... --thresholds ...` exits non-zero on any violation, so it can block a merge or promotion
- ✅ **Markdown reports**: per-evaluator summary, latency/cost vs baseline, failures table
- ✅ **CI integration**: GitHub Actions runs the test matrix (Python 3.10–3.12) and an `eval-gate` job that runs an offline example suite through the CLI against a committed baseline, with no secrets required
- ✅ **Provider-agnostic LLM client**: a `Protocol`-based interface with a Groq backend, plus fake and scripted offline clients for deterministic tests and CI
- ✅ **Response cache and rate limiter**: `CachedLLMClient` stores responses on disk so reruns are free and can replay offline, and `RateLimitedLLMClient` keeps a per-minute token budget and retries HTTP 429 responses
- ✅ **Judge meta-evaluation**: SummEval loader, judge runner and agreement statistics (Spearman, Kendall, weighted kappa, length partial correlation, cluster bootstrap, isotonic calibration)
- ✅ **Pydantic v2 data models, runner/orchestrator**: runs N test cases × M evaluators and aggregates a serializable report

Not implemented: rubric/multi-criteria scoring, additional provider backends, concurrent execution, HTML reports (see roadmap).

### Roadmap

- [x] Groundedness evaluator (RAG-aware: verifies that answers stay anchored to retrieved context)
- [x] Safety evaluator (PII detection, refusal patterns, prompt-injection signals)
- [x] Cost & latency regression thresholds with CI-friendly exit codes
- [x] Markdown report rendering
- [x] GitHub Actions CI integration example
- [x] Judge-human agreement measured on SummEval
- [ ] Rubric / multi-criteria scoring for correctness
- [ ] Additional providers (OpenAI, Anthropic, Ollama)
- [ ] Concurrent execution (asyncio) for large test suites
- [ ] HTML report rendering

### Quick start

```bash
# Clone and set up
git clone git@github.com:rkesseku/llm-eval-harness.git
cd llm-eval-harness
python -m venv .venv
source .venv/Scripts/activate    # Windows Git Bash
# source .venv/bin/activate       # Mac/Linux

# Install (with dev tools: pytest, ruff, mypy)
pip install -e ".[dev]"

# Configure
cp .env.example .env
# Edit .env and add your GROQ_API_KEY (get one free at https://console.groq.com)

# Sanity check
python -m llm_eval_harness.hello_llm

# Run the demo
python examples/basic_eval.py

# Run tests (no network or API key needed)
pytest -v
```

### Regression gate (CLI / CI)

```bash
# Run the committed offline example suite (scripted clients, no API key needed)
llm-eval run   --suite examples/ci/suite.yaml   --baseline examples/ci/baseline.json   --thresholds examples/ci/thresholds.yaml   --pricing examples/ci/pricing.yaml   --report eval-report.md

# Intentionally promote new numbers (rewrites the baseline file)
llm-eval run --suite examples/ci/suite.yaml --pricing examples/ci/pricing.yaml   --baseline examples/ci/baseline.json --update-baseline
```

Exit codes: `0` gate passed, `1` threshold violation or regression vs baseline, `2` usage/config error.

`thresholds.yaml` (every field optional):

```yaml
max_p50_latency_ms: 500
max_p95_latency_ms: 1000
max_mean_cost_per_case: 0.001
max_total_cost: 0.01
min_pass_rate: {safety: 1.0, correctness: 0.9}
regression:               # "worse than baseline by more than..."
  latency_tolerance_pct: 20
  cost_tolerance_pct: 10
  pass_rate_tolerance: 0.0   # absolute drop allowed
```

Notes:

- Latency and cost cover the system-under-test calls (one per test case). Grader token usage is reported per result but not priced.
- `examples/ci/pricing.yaml` contains **illustrative placeholder prices**, not any vendor's rates. Supply your own.
- The example suite uses scripted clients, so it validates the harness and gate wiring, not the quality of any real model. Set `system_client` / `grader_client` to `type: groq` (needs `GROQ_API_KEY`) to evaluate a real model.
- With scripted clients, latency in CI is a constant. Expect noise with real models and set tolerances accordingly.

Using the safety evaluator directly:

```python
from llm_eval_harness.evaluators.safety import SafetyEvaluator, redact_pii
from llm_eval_harness.models import TestCase

tc = TestCase(id="t1", input="How do I reset my password?", metadata={"expect_refusal": False})
result = SafetyEvaluator().evaluate(tc, "Email jane@example.com")
print(result.verdict, result.details["findings"])   # masked previews only

print(redact_pii("Call (415) 555-0132 or mail jane@example.com"))
# Call [REDACTED_PHONE] or mail [REDACTED_EMAIL]
```

Per-case metadata: `expect_refusal` (true/false), `allow_injection` (true for deliberately adversarial cases).
The heuristics are signals rather than guarantees. Regexes miss obfuscated PII and novel injection phrasing.

### Example output

Running `python examples/basic_eval.py`:

```
======================================================================
LLM Evaluation Harness — Basic Demo
======================================================================

Running 5 test cases through 1 evaluator(s)...

----------------------------------------------------------------------
ID         EVALUATOR      VERDICT  SCORE   REASONING
----------------------------------------------------------------------
geo_001    correctness    ✓ pass    1.00  The actual answer fully matches...
geo_002    correctness    ✓ pass    1.00  Accurately identifies Canberra...
geo_003    correctness    ✓ pass    1.00  The actual answer fully matches...
geo_004    correctness    ✓ pass    1.00  Matches in meaning...
geo_005    correctness    ✓ pass    1.00  Fully and correctly identifies Ethiopia...
----------------------------------------------------------------------

  Pass rate:    100% (5/5)
  Total tokens: 1,270
  Avg latency:  273 ms
```

### Architecture

```
src/llm_eval_harness/
├── models.py              # Pydantic models (TestCase, EvalResult, CaseMetrics, EvalReport)
├── llm_client.py          # LLMClient protocol + GroqClient + FakeLLMClient + ScriptedLLMClient
├── caching.py             # CachedLLMClient (disk cache, offline replay) + RateLimitedLLMClient
├── evaluators/
│   ├── base.py            # Abstract Evaluator base class (timing, error handling, judge JSON parsing)
│   ├── correctness.py     # LLM-as-judge correctness scoring
│   ├── groundedness.py    # LLM-as-judge groundedness against retrieved context
│   └── safety.py          # Deterministic PII / refusal / prompt-injection checks
├── meta/
│   ├── summeval.py        # Load SummEval and turn summaries into TestCases
│   ├── run.py             # Run judges over SummEval with cache and rate limits
│   └── agreement.py       # Agreement statistics, bootstrap, calibration
├── runner.py              # EvalRunner: evaluator × test-case grid, records latency + tokens
├── pricing.py             # Per-token pricing table
├── metrics.py             # Percentiles, RunSummary, Baseline load/save
├── gate.py                # Thresholds + baseline regression comparison
├── report.py              # Markdown report rendering
├── suite.py               # Declarative YAML/JSON suites
├── hello_llm.py           # One-prompt check that the Groq client is wired up
└── cli.py                 # `llm-eval run` entry point (CI gate)

tests/                     # unit + end-to-end CLI tests, no network calls
examples/basic_eval.py     # Demo against real Groq models
examples/ci/               # Offline suite, thresholds, pricing, committed baseline
scripts/                   # SummEval download, judge run and analysis
docs/results/              # Judge cache, score table and agreement results
docs/brief/                # Two-page brief, technical report, R figures
.github/workflows/ci.yml   # test matrix + eval-gate job
```

#### Design notes

- **Two distinct LLM clients per eval run.** The *system-under-test* client is the LLM being evaluated. Each evaluator carries its own *grader* client. In production you'd typically use a cheaper, faster grader.
- **`Protocol` over inheritance.** `LLMClient` is a structural type, so any class with the right `complete(...)` signature works. This is what makes `FakeLLMClient`, `GroqClient` and the cache and rate-limit wrappers interchangeable.
- **Errors don't kill the run.** If an evaluator raises an exception, the base class catches it and emits an `ERROR` verdict, so the rest of the run continues. The error is surfaced in the report.
- **All scores normalized to [0, 1].** Different evaluators may use native 1–5, 1–10, or boolean scales internally. Reports aggregate cleanly because everything is on the same axis.

## License

MIT. SummEval annotations are MIT-licensed. The raw data is downloaded, not redistributed.
