"""
meta/agreement.py

Statistics for "can you trust an LLM judge?": how closely judge scores track expert
ratings, how closely experts track each other, whether judges reward length, and
whether a jury or a calibration step narrows the gap.

Summaries of one article are not independent, so every confidence interval is a
cluster bootstrap that resamples articles with replacement.

Needs numpy, scipy and scikit-learn (the `meta` extra).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr
from sklearn.isotonic import IsotonicRegression

LABELS = [1, 2, 3, 4, 5]
_QUADRATIC = (np.subtract.outer(np.arange(5), np.arange(5)) ** 2) / 16.0


def to_bins(values: np.ndarray) -> np.ndarray:
    """Round mean ratings to the 1-5 scale (half up), for kappa against integer scores."""
    return np.clip(np.floor(np.asarray(values, dtype=float) + 0.5), 1, 5).astype(int)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def kendall(a: np.ndarray, b: np.ndarray) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(kendalltau(a, b).statistic)  # tau-b, which corrects for ties


def weighted_kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Quadratic-weighted Cohen's kappa on the 1-5 scale (both inputs binned)."""
    a, b = to_bins(a) - 1, to_bins(b) - 1
    observed = np.bincount(a * 5 + b, minlength=25).reshape(5, 5).astype(float)
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / observed.sum()
    denom = float((_QUADRATIC * expected).sum())
    if denom == 0.0:
        return float("nan")
    return 1.0 - float((_QUADRATIC * observed).sum()) / denom


def partial_spearman(x: np.ndarray, y: np.ndarray, control: np.ndarray) -> float:
    """Spearman correlation of x and y after removing a linear effect of `control` on ranks."""
    rx, ry, rc = (rankdata(v) for v in (x, y, control))
    design = np.column_stack([np.ones_like(rc), rc])

    def resid(v: np.ndarray) -> np.ndarray:
        coef, *_ = np.linalg.lstsq(design, v, rcond=None)
        return v - design @ coef

    ex, ey = resid(rx), resid(ry)
    if np.std(ex) == 0 or np.std(ey) == 0:
        return float("nan")
    return float(np.corrcoef(ex, ey)[0, 1])


def leave_one_out(
    metric: Callable[[np.ndarray, np.ndarray], float],
    candidate: np.ndarray | None,
    experts: np.ndarray,
) -> float:
    """Average of metric(candidate, mean of the other experts) over held-out experts.

    With `candidate=None` the held-out expert itself is the candidate, which gives the
    inter-human agreement ceiling on exactly the same reference (a mean of two experts)
    that a judge is scored against.
    """
    k = experts.shape[1]
    values = []
    for i in range(k):
        others = np.delete(experts, i, axis=1).mean(axis=1)
        cand = experts[:, i] if candidate is None else candidate
        values.append(metric(cand, others))
    return float(np.nanmean(values))


def cluster_bootstrap(
    stat: Callable[[np.ndarray], float],
    groups: Sequence[str],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and 95% percentile interval, resampling groups (articles).

    `stat` receives an index array into the original rows.
    """
    groups = np.asarray(groups)
    uniq, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    point = stat(np.arange(len(groups)))
    draws = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        draws[b] = stat(np.concatenate([members[g] for g in pick]))
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def system_level_kendall(
    scores: np.ndarray, reference: np.ndarray, systems: Sequence[str]
) -> float:
    """Kendall tau between per-system mean judge score and per-system mean human rating."""
    systems = np.asarray(systems)
    uniq = np.unique(systems)
    j = np.array([scores[systems == s].mean() for s in uniq])
    h = np.array([reference[systems == s].mean() for s in uniq])
    return kendall(j, h)


def crossfit_isotonic(
    scores: np.ndarray, target: np.ndarray, groups: Sequence[str], *, n_folds: int = 5, seed: int = 0
) -> np.ndarray:
    """Out-of-fold isotonic calibration of judge scores onto the human scale.

    Articles are split into folds, a monotone map is fitted on the other folds and
    applied to the held-out fold, so no summary is calibrated with its own label.
    """
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    n_folds = min(n_folds, len(uniq))
    if n_folds < 2:
        raise ValueError("need at least two groups to cross-fit")
    order = np.random.default_rng(seed).permutation(len(uniq))
    fold_of = {uniq[g]: i % n_folds for i, g in enumerate(order)}
    folds = np.array([fold_of[g] for g in groups])
    out = np.empty(len(scores), dtype=float)
    for f in range(n_folds):
        train, test = folds != f, folds == f
        model = IsotonicRegression(y_min=1.0, y_max=5.0, out_of_bounds="clip")
        model.fit(scores[train], target[train])
        out[test] = model.predict(scores[test])
    return out


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def flag_rates(judge_flag: np.ndarray, human_flag: np.ndarray) -> dict[str, float]:
    """Recall and precision of the judge's FAIL verdict for summaries experts flag."""
    judge_flag, human_flag = judge_flag.astype(bool), human_flag.astype(bool)
    tp = float(np.sum(judge_flag & human_flag))
    recall = tp / human_flag.sum() if human_flag.any() else float("nan")
    precision = tp / judge_flag.sum() if judge_flag.any() else float("nan")
    return {"recall": recall, "precision": precision}
