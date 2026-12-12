"""Multiple-testing corrections returning adjusted p-values.

All functions accept array-like p-values of any shape and return an array of the same shape.
NaN entries are passed through unchanged and are *excluded* from the number of tests ``m``.
Results equal ``statsmodels.stats.multitest.multipletests`` (methods ``fdr_bh``, ``bonferroni``,
``holm``) on the non-NaN entries.
"""

from __future__ import annotations

import numpy as np

__all__ = ["benjamini_hochberg", "bonferroni", "holm"]


def _prepare(p) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.asarray(p, dtype=float)
    flat = arr.ravel()
    valid = ~np.isnan(flat)
    vals = flat[valid]
    if vals.size and (vals.min() < 0.0 or vals.max() > 1.0):
        raise ValueError("p-values must lie in [0, 1]")
    return arr, valid, vals


def _finish(arr: np.ndarray, valid: np.ndarray, adj: np.ndarray) -> np.ndarray:
    out = np.full(arr.size, np.nan)
    out[valid] = adj
    return out.reshape(arr.shape)


def benjamini_hochberg(p) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values (monotone step-up adjusted p-values).

    ``q_(i) = min_{j >= i} min(1, m * p_(j) / j)`` for sorted p-values; rejecting ``q <= alpha``
    controls the FDR at ``alpha`` under independence/PRDS. NaN passthrough.
    """
    arr, valid, vals = _prepare(p)
    m = vals.size
    if m == 0:
        return _finish(arr, valid, vals)
    order = np.argsort(vals, kind="stable")
    ranked = vals[order] * m / np.arange(1, m + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q_sorted = np.minimum(q_sorted, 1.0)
    q = np.empty(m)
    q[order] = q_sorted
    return _finish(arr, valid, q)


def bonferroni(p) -> np.ndarray:
    """Bonferroni-adjusted p-values ``min(1, m * p)`` (FWER control). NaN passthrough."""
    arr, valid, vals = _prepare(p)
    return _finish(arr, valid, np.minimum(vals * vals.size, 1.0))


def holm(p) -> np.ndarray:
    """Holm step-down adjusted p-values (FWER control, uniformly more powerful than Bonferroni).

    ``p~_(i) = max_{j <= i} min(1, (m - j + 1) * p_(j))``. NaN passthrough.
    """
    arr, valid, vals = _prepare(p)
    m = vals.size
    if m == 0:
        return _finish(arr, valid, vals)
    order = np.argsort(vals, kind="stable")
    ranked = np.minimum(vals[order] * (m - np.arange(m)), 1.0)
    adj_sorted = np.maximum.accumulate(ranked)
    adj = np.empty(m)
    adj[order] = adj_sorted
    return _finish(arr, valid, adj)
