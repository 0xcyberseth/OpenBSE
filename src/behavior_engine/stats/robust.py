"""Robust location/scale estimation and standardisation.

Conventions
-----------
* All estimators are NaN-aware: NaNs are ignored when fitting and propagate (stay NaN) when
  transforming.
* ``mad`` is the *unscaled* median absolute deviation, ``median(|x - median(x)|)``.
* The robust scale used for z-scores follows a documented fallback chain so that no column is
  ever divided by zero:

  1. ``1.4826 * MAD``          (consistent for the normal sigma)
  2. ``IQR / 1.349``           (consistent for the normal sigma; used when MAD is degenerate)
  3. ``std`` (ddof=1)          (used when MAD and IQR are both degenerate)
  4. ``1.0``                   (constant, single-row or all-NaN columns)

  A scale candidate is *degenerate* when it is not finite or ``<= SCALE_TOL * max(1, |center|)``.
  ``RobustScaler.scale_source_`` records which rung of the chain was used for each column.
* All-NaN columns get ``center = 0`` and ``scale = 1`` (their transformed values remain NaN).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

__all__ = [
    "MAD_TO_SIGMA",
    "IQR_TO_SIGMA",
    "SCALE_TOL",
    "mad",
    "robust_scale",
    "robust_z",
    "RobustScaler",
]

#: Factor making the MAD a consistent estimator of the normal standard deviation.
MAD_TO_SIGMA = 1.4826
#: Divisor making the IQR a consistent estimator of the normal standard deviation.
IQR_TO_SIGMA = 1.349
#: Relative tolerance below which a scale estimate is treated as zero.
SCALE_TOL = 1e-12


def _as_float_array(x) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    return arr


def _nanmedian(x: np.ndarray, axis) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(x, axis=axis)


def mad(x, axis: int | None = 0) -> np.ndarray | float:
    """Unscaled, NaN-aware median absolute deviation ``median(|x - median(x)|)``.

    Parameters
    ----------
    x : array-like
        Input data.
    axis : int or None
        Axis along which to compute (default 0, i.e. per column). ``None`` flattens.

    Returns
    -------
    ndarray or float
        The MAD; NaN where a slice is entirely NaN. Multiply by :data:`MAD_TO_SIGMA` for a
        normal-consistent scale.
    """
    arr = _as_float_array(x)
    med = _nanmedian(arr, axis=axis)
    if axis is not None:
        med = np.expand_dims(med, axis)
    out = _nanmedian(np.abs(arr - med), axis=axis)
    return float(out) if np.ndim(out) == 0 else out


def _is_degenerate(scale: np.ndarray, center: np.ndarray) -> np.ndarray:
    ref = SCALE_TOL * np.maximum(1.0, np.abs(np.nan_to_num(center, nan=0.0)))
    return ~np.isfinite(scale) | (scale <= ref)


def _robust_center_scale(arr2d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (center, scale, source) per column of a 2-D array using the fallback chain."""
    n_cols = arr2d.shape[1]
    center = _nanmedian(arr2d, axis=0) if arr2d.shape[0] else np.full(n_cols, np.nan)
    center = np.atleast_1d(np.asarray(center, dtype=float))
    all_nan = ~np.isfinite(center)
    center = np.where(all_nan, 0.0, center)

    scale = np.full(n_cols, np.nan)
    source = np.full(n_cols, "unit", dtype=object)
    if arr2d.shape[0] == 0:
        return center, np.ones(n_cols), source

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cand_mad = MAD_TO_SIGMA * np.atleast_1d(mad(arr2d, axis=0))
        q75, q25 = np.nanpercentile(arr2d, [75, 25], axis=0)
        cand_iqr = np.atleast_1d((q75 - q25) / IQR_TO_SIGMA)
        n_valid = np.sum(~np.isnan(arr2d), axis=0)
        cand_std = np.where(n_valid > 1, np.nanstd(arr2d, axis=0, ddof=1), np.nan)
        cand_std = np.atleast_1d(cand_std)

    for name, cand in (("mad", cand_mad), ("iqr", cand_iqr), ("std", cand_std)):
        take = np.isnan(scale) & ~_is_degenerate(cand, center)
        scale = np.where(take, cand, scale)
        source = np.where(take, name, source)
    unit = np.isnan(scale)
    scale = np.where(unit, 1.0, scale)
    source = np.where(unit, "unit", source)
    return center, scale, source


def robust_scale(x, axis: int = 0) -> np.ndarray | float:
    """Robust scale estimate along ``axis`` using the module's fallback chain.

    Returns ``1.4826*MAD``, falling back to ``IQR/1.349``, then ``std`` (ddof=1), then ``1.0``;
    the result is always finite and strictly positive.
    """
    arr = _as_float_array(x)
    if arr.ndim == 0:
        return 1.0
    moved = np.moveaxis(arr, axis, 0)
    flat = moved.reshape(moved.shape[0], -1)
    _, scale, _ = _robust_center_scale(flat)
    scale = scale.reshape(moved.shape[1:])
    return float(scale) if scale.ndim == 0 else scale


def robust_z(x, center=None, scale=None, axis: int = 0) -> np.ndarray:
    """Robust z-score ``(x - center) / scale`` along ``axis``.

    Parameters
    ----------
    x : array-like
        Data (1-D or n-D). NaNs propagate.
    center : array-like or float, optional
        Location; defaults to the NaN-aware median along ``axis``.
    scale : array-like or float, optional
        Scale; defaults to :func:`robust_scale` (``1.4826*MAD`` with fallback chain). A user
        supplied scale must be strictly positive.

    Returns
    -------
    ndarray
        Same shape as ``x``.
    """
    arr = _as_float_array(x)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if center is None:
        center = _nanmedian(arr, axis=axis)
        center = np.where(np.isnan(center), 0.0, center)
    if scale is None:
        scale = robust_scale(arr, axis=axis)
    center = np.asarray(center, dtype=float)
    scale = np.asarray(scale, dtype=float)
    if np.any(~(scale > 0)):
        raise ValueError("scale must be strictly positive")
    if center.ndim > 0:
        center = np.expand_dims(center, axis)
    if scale.ndim > 0:
        scale = np.expand_dims(scale, axis)
    return (arr - center) / scale


class RobustScaler:
    """Per-column robust standardiser: ``(x - median) / (1.4826 * MAD)``.

    Fitting is NaN-aware; degenerate scales follow the fallback chain documented in the module
    docstring (MAD -> IQR -> std -> 1.0), so ``transform`` never divides by zero.

    Accepts 2-D arrays, DataFrames (columns are matched by name at transform time) or 1-D arrays
    (treated as a single column; output is 1-D).

    Attributes (after ``fit``)
    --------------------------
    center_ : ndarray (n_features,)
    scale_ : ndarray (n_features,), finite and > 0
    scale_source_ : ndarray of str, each one of ``"mad"``, ``"iqr"``, ``"std"``, ``"unit"``
    feature_names_in_ : list[str] or None
    n_features_in_ : int
    """

    def __init__(self) -> None:
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.scale_source_: np.ndarray | None = None
        self.feature_names_in_: list | None = None
        self.n_features_in_: int | None = None

    @staticmethod
    def _to_2d(X) -> tuple[np.ndarray, bool]:
        arr = _as_float_array(X)
        if arr.ndim == 1:
            return arr.reshape(-1, 1), True
        if arr.ndim != 2:
            raise ValueError(f"expected 1-D or 2-D input, got {arr.ndim}-D")
        return arr, False

    def fit(self, X) -> RobustScaler:
        """Estimate per-column median and robust scale from ``X`` (NaNs ignored)."""
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = list(X.columns)
            arr = X.to_numpy(dtype=float)
        else:
            self.feature_names_in_ = None
            arr, _ = self._to_2d(X)
        if arr.shape[0] == 0:
            raise ValueError("cannot fit RobustScaler on zero rows")
        self.center_, self.scale_, source = _robust_center_scale(arr)
        self.scale_source_ = np.asarray(source, dtype=object)
        self.n_features_in_ = arr.shape[1]
        return self

    def _check_fitted(self) -> None:
        if self.center_ is None:
            raise RuntimeError("RobustScaler is not fitted; call fit() first")

    def transform(self, X):
        """Return ``(X - center_) / scale_``; DataFrame in -> DataFrame out (same index/columns)."""
        self._check_fitted()
        if isinstance(X, pd.DataFrame):
            if self.feature_names_in_ is not None:
                missing = [c for c in self.feature_names_in_ if c not in X.columns]
                if missing:
                    raise ValueError(f"columns missing at transform time: {missing}")
                X = X[self.feature_names_in_]
            arr = X.to_numpy(dtype=float)
            self._check_width(arr.shape[1])
            return pd.DataFrame(
                (arr - self.center_) / self.scale_, index=X.index, columns=X.columns
            )
        arr, was_1d = self._to_2d(X)
        self._check_width(arr.shape[1])
        out = (arr - self.center_) / self.scale_
        return out.ravel() if was_1d else out

    def _check_width(self, width: int) -> None:
        if width != self.n_features_in_:
            raise ValueError(f"expected {self.n_features_in_} features, got {width}")

    def fit_transform(self, X):
        """Fit on ``X`` and return its transform."""
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        """Map standardised values back to the original scale."""
        self._check_fitted()
        if isinstance(Z, pd.DataFrame):
            arr = Z.to_numpy(dtype=float)
            self._check_width(arr.shape[1])
            return pd.DataFrame(arr * self.scale_ + self.center_, index=Z.index, columns=Z.columns)
        arr, was_1d = self._to_2d(Z)
        self._check_width(arr.shape[1])
        out = arr * self.scale_ + self.center_
        return out.ravel() if was_1d else out
