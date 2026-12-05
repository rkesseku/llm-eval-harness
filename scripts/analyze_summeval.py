"""Judge-human agreement analysis for the SummEval judge runs.

    python scripts/analyze_summeval.py

Reads docs/results/summeval_judge_scores.csv (from run_summeval_judges.py) and writes
docs/results/judge_agreement.json plus two tidy CSV files used by the brief's figures.
Every interval is a 95% cluster bootstrap over articles (2,000 resamples).
"""

from __future__ import annotations

import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from llm_eval_harness.meta.agreement import (
    cluster_bootstrap,
    crossfit_isotonic,
    flag_rates,
    kendall,
    leave_one_out,
    mae,
    partial_spearman,
    spearman,
    system_level_kendall,
    to_bins,
    weighted_kappa,
)

ROOT = Path(__file__).resolve().parents[1]
warnings.filterwarnings("ignore", category=RuntimeWarning)  # nan metrics on degenerate resamples
RESULTS = ROOT / "docs" / "results"
N_BOOT = 2000
SMALL_JUDGES = ["openai/gpt-oss-20b", "qwen/qwen3.8-27b", "allam-2-7b"]
LARGE_JUDGE = "openai/gpt-oss-120b"
# A summary counts as unfaithful when the experts' mean consistency is below 4, and the
# harness's groundedness gate fails a summary when its normalized score is below 0.8,
# which on the 1-5 scale means any score under 5.
HUMAN_FLAG_BELOW = 4.0
JUDGE_PASS_SCORE = 5


def wide_table(scores: pd.DataFrame, task: str) -> tuple[pd.DataFrame, list[str], int]:
    part = scores[scores["task"] == task]
    judges = sorted(part["judge"].unique())
    base = (
        part.drop_duplicates("item_id")
        .set_index("item_id")[
            ["doc_id", "system_id", "summary_words", "expert_1", "expert_2", "expert_3",
             "crowd_mean"]
        ]
    )
    wide = part.pivot(index="item_id", columns="judge", values="judge_score")
    n_all = len(wide)
    wide = wide.dropna()  # keep summaries every judge scored, so all compare on one set
    table = base.join(wide, how="inner")
    return table, judges, n_all - len(table)


def candidates(table: pd.DataFrame, judges: list[str]) -> dict[str, np.ndarray]:
    cands = {j: table[j].to_numpy(float) for j in judges}
    small = [j for j in SMALL_JUDGES if j in judges]
    cands["jury: 3 small judges"] = table[small].mean(axis=1).to_numpy(float)
    cands["jury: all 4 judges"] = table[judges].mean(axis=1).to_numpy(float)
    cands["crowd workers (mean of 5)"] = table["crowd_mean"].to_numpy(float)
    return cands


def _ci(stat, groups) -> dict[str, float]:
    est, lo, hi = cluster_bootstrap(stat, groups, n_boot=N_BOOT, seed=0)
    return {"estimate": round(est, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}


def _article_mean_ci(per_article, groups) -> dict[str, float]:
    """Mean of a per-article statistic with a cluster-bootstrap interval.

    The statistic is computed once per article. A bootstrap resample that draws an
    article k times weights that article's value by k, which is what resampling
    articles means for an average over articles.
    """
    uniq = np.unique(groups)
    rows = {g: np.flatnonzero(groups == g) for g in uniq}
    values = np.array([per_article(rows[g]) for g in uniq])
    size = np.array([len(rows[g]) for g in uniq])
    position = {g: i for i, g in enumerate(uniq)}
    row_article = np.array([position[g] for g in groups])

    def stat(ix):
        weight = np.bincount(row_article[ix], minlength=len(uniq)) / size
        ok = ~np.isnan(values) & (weight > 0)
        return float(np.sum(weight[ok] * values[ok]) / np.sum(weight[ok]))

    return _ci(stat, groups)


def analyze_candidate(args: tuple) -> tuple[str, str, dict]:
    task, name, cand, experts, words, systems, groups, calibrated = args
    ref = experts.mean(axis=1)
    out: dict = {}
    for metric_name, metric in (
        ("spearman", spearman), ("kendall", kendall), ("weighted_kappa", weighted_kappa)
    ):
        out[metric_name] = _ci(
            lambda ix, m=metric: leave_one_out(m, cand[ix], experts[ix]), groups
        )
        # Gap to the inter-expert ceiling, paired within each bootstrap resample.
        out[f"{metric_name}_minus_human"] = _ci(
            lambda ix, m=metric: leave_one_out(m, cand[ix], experts[ix])
            - leave_one_out(m, None, experts[ix]),
            groups,
        )
    out["spearman_vs_3_expert_mean"] = _ci(lambda ix: spearman(cand[ix], ref[ix]), groups)
    # Per-article correlation with the 3-expert mean, averaged over articles: the
    # statistic G-Eval and other SummEval papers report, so it can be compared with them.
    for metric_name, metric in (("spearman", spearman), ("kendall", kendall)):
        out[f"summary_level_{metric_name}"] = _article_mean_ci(
            lambda rows, m=metric: m(cand[rows], ref[rows]), groups
        )
    out["length_partial_spearman"] = _ci(
        lambda ix: partial_spearman(cand[ix], words[ix], ref[ix]), groups
    )
    out["system_level_kendall"] = _ci(
        lambda ix: system_level_kendall(cand[ix], ref[ix], systems[ix]), groups
    )
    out["mae_vs_expert_mean"] = _ci(lambda ix: mae(cand[ix], ref[ix]), groups)
    if calibrated is not None:
        out["isotonic_mae_vs_expert_mean"] = _ci(lambda ix: mae(calibrated[ix], ref[ix]), groups)
        out["isotonic_weighted_kappa"] = _ci(
            lambda ix: leave_one_out(weighted_kappa, calibrated[ix], experts[ix]), groups
        )
        out["isotonic_spearman"] = _ci(
            lambda ix: leave_one_out(spearman, calibrated[ix], experts[ix]), groups
        )
    if task == "groundedness" and name in _single_or_jury_names():
        human_flag = ref < HUMAN_FLAG_BELOW
        judge_flag = cand < JUDGE_PASS_SCORE
        out["gate_recall"] = _ci(
            lambda ix: flag_rates(judge_flag[ix], human_flag[ix])["recall"], groups
        )
        out["gate_precision"] = _ci(
            lambda ix: flag_rates(judge_flag[ix], human_flag[ix])["precision"], groups
        )
        out["gate_flag_rate"] = round(float(judge_flag.mean()), 4)
    return task, name, out


def _single_or_jury_names() -> set[str]:
    return set(SMALL_JUDGES) | {LARGE_JUDGE, "jury: 3 small judges", "jury: all 4 judges"}


def human_baselines(experts, words, groups) -> dict:
    out = {}
    for metric_name, metric in (
        ("spearman", spearman), ("kendall", kendall), ("weighted_kappa", weighted_kappa)
    ):
        out[metric_name] = _ci(lambda ix, m=metric: leave_one_out(m, None, experts[ix]), groups)

    def human_length(ix):
        vals = []
        for i in range(experts.shape[1]):
            others = np.delete(experts[ix], i, axis=1).mean(axis=1)
            vals.append(partial_spearman(experts[ix][:, i], words[ix], others))
        return float(np.nanmean(vals))

    out["length_partial_spearman"] = _ci(human_length, groups)
    for metric_name, metric in (("spearman", spearman), ("kendall", kendall)):
        out[f"summary_level_{metric_name}"] = _article_mean_ci(
            lambda rows, m=metric: leave_one_out(m, None, experts[rows]), groups
        )
    return out


def main() -> None:
    scores = pd.read_csv(RESULTS / "summeval_judge_scores.csv")
    report: dict = {
        "data": "SummEval (Fabbri et al., 2021), expert ratings averaged over 3 annotators",
        "n_boot": N_BOOT,
        "tasks": {},
    }
    jobs, meta = [], {}
    for task in ("groundedness", "correctness"):
        table, judges, dropped = wide_table(scores, task)
        experts = table[["expert_1", "expert_2", "expert_3"]].to_numpy(float)
        words = table["summary_words"].to_numpy(float)
        systems = table["system_id"].to_numpy()
        groups = table["doc_id"].to_numpy()
        ref = experts.mean(axis=1)
        cands = candidates(table, judges)
        calibrated = {
            name: crossfit_isotonic(c, ref, groups) for name, c in cands.items()
            if not name.startswith("crowd")
        }
        for name, cand in cands.items():
            jobs.append((task, name, cand, experts, words, systems, groups, calibrated.get(name)))
        errors = scores[(scores["task"] == task) & scores["error"].fillna("").ne("")]
        meta[task] = {
            "human_dimension": scores.loc[scores["task"] == task, "human_dimension"].iloc[0],
            "n_summaries": len(table),
            "n_articles": int(table["doc_id"].nunique()),
            "n_systems": int(table["system_id"].nunique()),
            "dropped_summaries_with_judge_errors": int(dropped),
            "judge_errors": {j: int(n) for j, n in errors["judge"].value_counts().items()},
            "expert_mean_distribution": {
                str(k): int(v) for k, v in pd.Series(to_bins(ref)).value_counts().sort_index().items()
            },
            "judge_score_distribution": {
                j: {str(k): int(v) for k, v in table[j].astype(int).value_counts().sort_index().items()}
                for j in judges
            },
            "tokens_per_call": {
                j: round(float(scores[(scores["task"] == task) & (scores["judge"] == j)]["tokens"].mean()), 1)
                for j in judges
            },
            "human_ceiling": human_baselines(experts, words, groups),
            "candidates": {},
        }
        if task == "groundedness":
            hf = ref < HUMAN_FLAG_BELOW
            meta[task]["human_flag_rate"] = round(float(hf.mean()), 4)

    workers = max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for task, name, out in pool.map(analyze_candidate, jobs):
            meta[task]["candidates"][name] = out
    report["tasks"] = meta
    (RESULTS / "judge_agreement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Tidy tables for the R figures.
    rows = []
    for task, m in meta.items():
        for metric in ("spearman", "weighted_kappa", "length_partial_spearman",
                       "summary_level_spearman"):
            h = m["human_ceiling"][metric]
            rows.append({"task": task, "candidate": "expert vs other experts", "metric": metric, **h})
            for name, out in m["candidates"].items():
                rows.append({"task": task, "candidate": name, "metric": metric, **out[metric]})
            if metric in ("spearman", "weighted_kappa"):
                for name, out in m["candidates"].items():
                    key = f"isotonic_{metric}"
                    if key in out:
                        rows.append({"task": task, "candidate": f"{name} + isotonic",
                                     "metric": metric, **out[key]})
    pd.DataFrame(rows).to_csv(RESULTS / "agreement_summary.csv", index=False)

    dist = []
    for task in ("groundedness", "correctness"):
        table, judges, _ = wide_table(scores, task)
        ref = table[["expert_1", "expert_2", "expert_3"]].mean(axis=1)
        for j in judges:
            for h, s in zip(to_bins(ref.to_numpy()), table[j].astype(int), strict=True):
                dist.append({"task": task, "judge": j, "expert_bin": int(h), "judge_score": int(s)})
    (pd.DataFrame(dist).groupby(["task", "judge", "expert_bin", "judge_score"]).size()
     .rename("n").reset_index().to_csv(RESULTS / "score_crosstab.csv", index=False))
    print(json.dumps({t: {"n": m["n_summaries"], "ceiling_rho": m["human_ceiling"]["spearman"]}
                      for t, m in meta.items()}, indent=2))


if __name__ == "__main__":
    main()
