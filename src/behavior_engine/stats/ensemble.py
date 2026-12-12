"""Rank-based score ensembling relative to a fitted reference.

Each method's raw score is mapped to its mid-rank ECDF value against that method's *train*
scores::

    r(s) = (#{train < s} + 0.5 * #{train == s}) / n_train   in [0, 1]

so scores from different methods (and different runs) are on a common, comparable scale.
``rank_average`` then takes the NaN-aware mean over methods. Higher = more anomalous throughout.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["RankReference", "rank_average"]


class RankReference:
    """Per-method reference distributions for mid-rank ECDF transforms.

    ``fit`` accepts a DataFrame (one column per method) or a 2-D array (columns = methods) or a
    1-D array (single method). NaN train scores are ignored per column; a column with no finite
    or infinite (non-NaN) train score raises ``ValueError``.

    Attributes (after ``fit``)
    --------------------------
    columns_ : list of column labels (``range(n_methods)`` for arrays)
    sorted_ : dict column -> sorted non-NaN train scores
    """

    def __init__(self) -> None:
        self.columns_: list | None = None
        self.sorted_: dict | None = None
        self._from_frame = False

    @staticmethod
    def _as_frame(scores) -> tuple[pd.DataFrame, bool, bool]:
        if isinstance(scores, pd.DataFrame):
            return scores, True, False
        if isinstance(scores, pd.Series):
            return scores.to_frame(), True, False
        arr = np.asarray(scores, dtype=float)
        if arr.ndim == 1:
            return pd.DataFrame(arr.reshape(-1, 1)), False, True
        if arr.ndim != 2:
            raise ValueError(f"expected 1-D or 2-D scores, got {arr.ndim}-D")
        return pd.DataFrame(arr), False, False

    def fit(self, train_scores) -> RankReference:
        """Store the sorted train scores of every method column."""
        frame, is_frame, _ = self._as_frame(train_scores)
        if frame.shape[1] == 0:
            raise ValueError("train_scores has no method columns")
        self._from_frame = is_frame
        self.columns_ = list(frame.columns)
        self.sorted_ = {}
        for col in self.columns_:
            vals = frame[col].to_numpy(dtype=float)
            vals = np.sort(vals[~np.isnan(vals)])
            if vals.size == 0:
                raise ValueError(f"method column {col!r} has no non-NaN train scores")
            self.sorted_[col] = vals
        return self

    def _check_fitted(self) -> None:
        if self.sorted_ is None:
            raise RuntimeError("RankReference is not fitted; call fit() first")

    @staticmethod
    def _ecdf(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
        left = np.searchsorted(ref, x, side="left")
        right = np.searchsorted(ref, x, side="right")
        r = (left + 0.5 * (right - left)) / ref.size
        return np.where(np.isnan(x), np.nan, r)

    def transform(self, scores):
        """Mid-rank ECDF of each method column against its train scores, in ``[0, 1]``.

        DataFrame in -> DataFrame out (same index, reference columns; columns are matched by
        name and missing ones raise). Array in -> array out. NaN scores stay NaN.
        """
        self._check_fitted()
        frame, is_frame, was_1d = self._as_frame(scores)
        if is_frame and self._from_frame:
            missing = [c for c in self.columns_ if c not in frame.columns]
            if missing:
                raise ValueError(f"score columns missing: {missing}")
            frame = frame[self.columns_]
        elif frame.shape[1] != len(self.columns_):
            raise ValueError(f"expected {len(self.columns_)} method columns, got {frame.shape[1]}")
        out = np.column_stack(
            [
                self._ecdf(self.sorted_[ref_col], frame.iloc[:, j].to_numpy(dtype=float))
                for j, ref_col in enumerate(self.columns_)
            ]
        )
        if is_frame:
            return pd.DataFrame(out, index=frame.index, columns=frame.columns)
        return out.ravel() if was_1d else out


def rank_average(scores, reference: RankReference):
    """Ensemble score: NaN-aware mean over methods of the reference rank transform.

    Parameters
    ----------
    scores : DataFrame (columns = methods) or 2-D array
    reference : fitted :class:`RankReference`

    Returns
    -------
    pandas.Series (same index, name ``"score"``) for DataFrame input, else 1-D ndarray; values
    in ``[0, 1]``, NaN only where every method is NaN. Higher = more anomalous.
    """
    ranks = reference.transform(scores)
    arr = np.asarray(ranks, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    valid = ~np.isnan(arr)
    counts = valid.sum(axis=1)
    sums = np.where(valid, arr, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    if isinstance(ranks, pd.DataFrame):
        return pd.Series(mean, index=ranks.index, name="score")
    return mean
