"""Detection metrics for binary labels and anomaly scores.

Conventions
-----------
* ``y``: binary labels (bool or {0, 1}); 1/True = anomaly (positive).
* ``s``: scores, **higher = more anomalous**; NaN scores raise ``ValueError``.
* Flagging rule at threshold ``t``: a point is flagged iff ``s > t`` (strict), matching
  :meth:`behavior_engine.stats.conformal.ConformalCalibrator.threshold`.
* ``tpr_at_fpr(y, s, fpr)``: the threshold is chosen on the negatives only, as the *smallest*
  ``t`` whose empirical FPR ``#{neg > t} / n_neg`` is ``<= fpr``; this is
  ``t = (k+1)-th largest negative score`` with ``k = floor(fpr * n_neg)``. Ties are handled
  conservatively: a positive tied with ``t`` is *not* counted as detected, and tied negatives
  may push the realised FPR strictly below the target (it never exceeds it).
* Metrics needing both classes raise ``ValueError`` when one is missing.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import rankdata

from .conformal import max_count_at_level

__all__ = [
    "auroc",
    "auprc",
    "threshold_at_fpr",
    "tpr_at_fpr",
    "recall_at_fpr",
    "fpr_at_threshold",
    "tpr_at_threshold",
    "bootstrap_ci",
]


def _check_ys(y, s, need_both: bool = True) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y).ravel()
    s_arr = np.asarray(s, dtype=float).ravel()
    if y_arr.shape != s_arr.shape:
        raise ValueError(f"y and s must have the same length ({y_arr.size} != {s_arr.size})")
    if y_arr.size == 0:
        raise ValueError("empty input")
    if y_arr.dtype != bool:
        y_num = y_arr.astype(float)
        if np.isnan(y_num).any() or not np.isin(y_num, (0.0, 1.0)).all():
            raise ValueError("y must be binary (bool or 0/1)")
        y_arr = y_num.astype(bool)
    if np.isnan(s_arr).any():
        raise ValueError("s contains NaN")
    if need_both:
        n_pos = int(y_arr.sum())
        if n_pos == 0 or n_pos == y_arr.size:
            missing = "positive" if n_pos == 0 else "negative"
            raise ValueError(f"y contains no {missing} examples; metric is undefined")
    return y_arr, s_arr


def auroc(y, s) -> float:
    """Area under the ROC curve via the Mann-Whitney U statistic (ties count 0.5).

    Equals ``sklearn.metrics.roc_auc_score(y, s)``.
    """
    y_arr, s_arr = _check_ys(y, s)
    n_pos = int(y_arr.sum())
    n_neg = y_arr.size - n_pos
    ranks = rankdata(s_arr)  # mid-ranks for ties
    u = ranks[y_arr].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def auprc(y, s) -> float:
    """Average precision ``sum_n (R_n - R_{n-1}) P_n`` over distinct score thresholds.

    Equals ``sklearn.metrics.average_precision_score(y, s)`` (no interpolation). The chance
    level is the positive prevalence.
    """
    y_arr, s_arr = _check_ys(y, s)
    order = np.argsort(-s_arr, kind="mergesort")
    s_sorted = s_arr[order]
    y_sorted = y_arr[order]
    # last index of each block of tied scores
    distinct = np.flatnonzero(np.diff(s_sorted)) if s_sorted.size > 1 else np.array([], int)
    ends = np.r_[distinct, s_sorted.size - 1]
    tp = np.cumsum(y_sorted)[ends].astype(float)
    fp = (ends + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def _check_rate(rate: float, name: str) -> float:
    rate = float(rate)
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {rate}")
    return rate


def threshold_at_fpr(y, s, fpr: float) -> float:
    """Smallest threshold ``t`` (flag ``s > t``) with empirical FPR ``<= fpr`` on negatives.

    Returns the ``(k+1)``-th largest negative score with ``k = floor(fpr * n_neg)``, or
    ``-inf`` when ``k >= n_neg`` (``fpr = 1``: everything flagged). Only negatives are needed.
    """
    fpr = _check_rate(fpr, "fpr")
    y_arr, s_arr = _check_ys(y, s, need_both=False)
    neg = np.sort(s_arr[~y_arr])[::-1]
    if neg.size == 0:
        raise ValueError("y contains no negative examples; FPR is undefined")
    k = max_count_at_level(fpr, neg.size)
    if k >= neg.size:
        return -np.inf
    return float(neg[k])


def fpr_at_threshold(y, s, threshold: float) -> float:
    """Empirical false-positive rate ``#{neg: s > threshold} / n_neg`` (strict ``>``)."""
    y_arr, s_arr = _check_ys(y, s, need_both=False)
    neg = s_arr[~y_arr]
    if neg.size == 0:
        raise ValueError("y contains no negative examples; FPR is undefined")
    return float(np.mean(neg > threshold))


def tpr_at_threshold(y, s, threshold: float) -> float:
    """Empirical true-positive rate ``#{pos: s > threshold} / n_pos`` (strict ``>``)."""
    y_arr, s_arr = _check_ys(y, s, need_both=False)
    pos = s_arr[y_arr]
    if pos.size == 0:
        raise ValueError("y contains no positive examples; TPR is undefined")
    return float(np.mean(pos > threshold))


def tpr_at_fpr(y, s, fpr: float) -> float:
    """TPR at the threshold :func:`threshold_at_fpr` picks (empirical FPR ``<= fpr``).

    Conservative with ties: positives tied with the threshold count as missed.
    """
    _check_ys(y, s)
    t = threshold_at_fpr(y, s, fpr)
    return tpr_at_threshold(y, s, t)


def recall_at_fpr(y, s, fpr: float) -> float:
    """Alias of :func:`tpr_at_fpr`."""
    return tpr_at_fpr(y, s, fpr)


def bootstrap_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y,
    s,
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
    stratified: bool = True,
) -> tuple[float, float, float]:
    """Percentile bootstrap confidence interval for ``metric_fn(y, s)``.

    Parameters
    ----------
    metric_fn : callable ``(y, s) -> float``
    y, s : labels and scores (see module conventions).
    n_boot : number of bootstrap resamples (>= 1).
    seed : seed for ``numpy.random.default_rng``; results are deterministic.
    level : two-sided confidence level in (0, 1).
    stratified : if True (default) positives and negatives are resampled separately, keeping
        class counts fixed. If False, rows are resampled jointly and resamples missing a class
        are discarded (and redrawn up to ``10 * n_boot`` attempts).

    Returns
    -------
    (point, lo, hi) : point estimate on the full data and the ``(1-level)/2``,
    ``(1+level)/2`` percentiles of the bootstrap distribution. Resamples where the metric is
    NaN are dropped.
    """
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    y_arr, s_arr = _check_ys(y, s)
    point = float(metric_fn(y_arr, s_arr))
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_arr)
    neg_idx = np.flatnonzero(~y_arr)
    n = y_arr.size
    stats: list[float] = []
    attempts = 0
    while len(stats) < n_boot:
        attempts += 1
        if attempts > 10 * n_boot:
            raise ValueError(
                "too many bootstrap resamples lacked a class; use stratified=True or more data"
            )
        if stratified:
            idx = np.concatenate(
                [
                    pos_idx[rng.integers(0, pos_idx.size, pos_idx.size)],
                    neg_idx[rng.integers(0, neg_idx.size, neg_idx.size)],
                ]
            )
        else:
            idx = rng.integers(0, n, n)
            n_pos = int(y_arr[idx].sum())
            if n_pos == 0 or n_pos == n:
                continue
        stats.append(float(metric_fn(y_arr[idx], s_arr[idx])))
    arr = np.asarray(stats)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return point, float("nan"), float("nan")
    lo, hi = np.quantile(arr, [(1.0 - level) / 2.0, (1.0 + level) / 2.0])
    return point, float(lo), float(hi)
