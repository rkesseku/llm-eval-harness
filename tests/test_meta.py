"""Tests for the SummEval meta-evaluation code (synthetic fixtures, no network or raw data)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from llm_eval_harness.evaluators.base import parse_judge_json
from llm_eval_harness.llm_client import ScriptedLLMClient
from llm_eval_harness.meta.agreement import (
    cluster_bootstrap,
    crossfit_isotonic,
    flag_rates,
    leave_one_out,
    partial_spearman,
    spearman,
    system_level_kendall,
    to_bins,
    weighted_kappa,
)
from llm_eval_harness.meta.run import JudgeSpec, run_judges, write_rows
from llm_eval_harness.meta.summeval import first_documents, load_summeval, sample_documents


def _annotation(doc: str, system: str, summary: str, cons: int) -> dict:
    rating = {"coherence": 3, "consistency": cons, "fluency": 4, "relevance": 3}
    return {
        "id": doc,
        "model_id": system,
        "decoded": summary,
        "references": [f"reference for {doc}", "second reference"],
        "expert_annotations": [rating, {**rating, "consistency": max(1, cons - 1)}, rating],
        "turker_annotations": [rating] * 5,
        "filepath": "x",
    }


@pytest.fixture()
def summeval_file(tmp_path):
    path = tmp_path / "annotations.jsonl"
    rows = [
        _annotation(f"doc-{d}", f"M{s}", f"summary {d} {s} " + "word " * s, cons=1 + (s % 5))
        for d in range(4)
        for s in range(3)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    articles = {f"doc-{d}": f"Article  {d}\nbody text." for d in range(4)}
    return path, articles


class TestSummEvalLoader:
    def test_joins_articles_and_ratings(self, summeval_file) -> None:
        path, articles = summeval_file
        items = load_summeval(path, articles=articles)
        assert len(items) == 12
        item = items[0]
        assert item.article == "Article 0 body text."  # whitespace normalized
        assert item.reference == "reference for doc-0"
        assert len(item.expert["consistency"]) == 3
        assert item.groundedness_case().context == item.article
        assert item.correctness_case().expected_output == item.reference

    def test_missing_article_raises(self, summeval_file) -> None:
        path, _ = summeval_file
        with pytest.raises(KeyError):
            load_summeval(path, articles={})

    def test_sampling_keeps_whole_articles_and_is_seeded(self, summeval_file) -> None:
        path, articles = summeval_file
        items = load_summeval(path, articles=articles)
        a = sample_documents(items, 2, seed=1)
        assert a == sample_documents(items, 2, seed=1)
        assert len(a) == 6 and len({i.doc_id for i in a}) == 2
        with pytest.raises(ValueError):
            sample_documents(items, 9)

    def test_first_documents_takes_a_prefix_in_id_order(self, summeval_file) -> None:
        path, articles = summeval_file
        items = load_summeval(path, articles=articles)
        kept = first_documents(items, 2)
        assert {i.doc_id for i in kept} == {"doc-0", "doc-1"}
        assert len(kept) == 6


def test_parse_judge_json_tolerates_prose_around_json() -> None:
    assert parse_judge_json('Sure.\n{"score": 3, "reasoning": "ok"}\nDone') == (3, "ok")
    with pytest.raises(ValueError):
        parse_judge_json("no json at all")
    with pytest.raises(ValueError):
        parse_judge_json('{"verdict": 3}')


class TestAgreement:
    def test_binning_rounds_half_up(self) -> None:
        assert list(to_bins(np.array([1.0, 2.5, 3.33, 4.67, 5.0]))) == [1, 3, 3, 5, 5]

    def test_perfect_and_constant_cases(self) -> None:
        x = np.array([1, 2, 3, 4, 5], float)
        assert spearman(x, x) == pytest.approx(1.0)
        assert weighted_kappa(x, x) == pytest.approx(1.0)
        assert np.isnan(spearman(x, np.ones(5)))

    def test_weighted_kappa_matches_sklearn(self) -> None:
        from sklearn.metrics import cohen_kappa_score

        rng = np.random.default_rng(1)
        a = rng.integers(1, 6, size=200)
        b = np.clip(a + rng.integers(-1, 2, size=200), 1, 5)
        expected = cohen_kappa_score(a, b, labels=[1, 2, 3, 4, 5], weights="quadratic")
        assert weighted_kappa(a, b) == pytest.approx(expected)

    def test_leave_one_out_ceiling_is_one_for_identical_experts(self) -> None:
        experts = np.repeat(np.arange(1, 6, dtype=float)[:, None], 3, axis=1)
        assert leave_one_out(spearman, None, experts) == pytest.approx(1.0)

    def test_partial_spearman_removes_shared_driver(self) -> None:
        rng = np.random.default_rng(0)
        human = rng.normal(size=500)
        length = rng.normal(size=500)
        judge = human + 0.8 * length + rng.normal(scale=0.1, size=500)
        assert partial_spearman(judge, length, human) > 0.5
        assert abs(partial_spearman(human + rng.normal(scale=0.1, size=500), length, human)) < 0.2

    def test_cluster_bootstrap_interval_contains_estimate(self) -> None:
        rng = np.random.default_rng(0)
        groups = np.repeat([f"d{i}" for i in range(30)], 5)
        x = rng.normal(size=150)
        y = x + rng.normal(size=150)
        est, lo, hi = cluster_bootstrap(lambda ix: spearman(x[ix], y[ix]), groups, n_boot=200)
        assert lo <= est <= hi

    def test_system_level_kendall(self) -> None:
        systems = np.array(["a", "a", "b", "b", "c", "c"])
        human = np.array([1, 2, 3, 3, 5, 4], float)
        assert system_level_kendall(human * 2, human, systems) == pytest.approx(1.0)

    def test_isotonic_is_out_of_fold_and_monotone(self) -> None:
        groups = np.repeat([f"d{i}" for i in range(10)], 4)
        scores = np.tile([1.0, 2.0, 4.0, 5.0], 10)
        target = scores * 0.5 + 2.0
        calibrated = crossfit_isotonic(scores, target, groups)
        assert np.allclose(calibrated, target)
        with pytest.raises(ValueError):
            crossfit_isotonic(scores[:4], target[:4], groups[:4])

    def test_flag_rates(self) -> None:
        rates = flag_rates(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
        assert rates == {"recall": 0.5, "precision": 0.5}


def test_run_judges_with_scripted_backend_then_offline_replay(summeval_file, tmp_path) -> None:
    path, articles = summeval_file
    items = load_summeval(path, articles=articles)[:3]
    specs = [JudgeSpec("judge-a", 100_000), JudgeSpec("judge/b", 100_000)]

    def backend(spec: JudgeSpec) -> ScriptedLLMClient:
        return ScriptedLLMClient(default='{"score": 4, "reasoning": "fine"}', model=spec.model)

    cache = tmp_path / "cache"
    rows, status = run_judges(items, specs, cache, backend=backend)
    assert status == {"judge-a": "complete", "judge/b": "complete"}
    assert len(rows) == 3 * 2 * 2  # items x tasks x judges
    assert {r["judge_score"] for r in rows} == {4}
    assert (cache / "judge_b.jsonl").exists()

    replay, _ = run_judges(items, specs, cache, offline=True)
    key = ("item_id", "judge", "task", "judge_score")
    assert sorted(tuple(r[k] for k in key) for r in replay) == sorted(
        tuple(r[k] for k in key) for r in rows
    )
    write_rows(replay, tmp_path / "scores.csv")
    assert (tmp_path / "scores.csv").read_text(encoding="utf-8").startswith("item_id,")
