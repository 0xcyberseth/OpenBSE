"""Split-conformal p-values for anomaly scores.

Conventions
-----------
* Scores: **higher = more anomalous**.
* Conformal p-value of a test score ``s`` against ``n`` calibration scores::

      p(s) = (1 + #{cal >= s}) / (n + 1)

  Ties count *against* the test point (``>=``), which keeps the test valid with discrete scores:
  under exchangeability of calibration and test scores, ``P(p <= alpha) <= alpha`` for every
  ``alpha``; with continuous scores ``P(p <= alpha) = floor(alpha (n+1)) / (n+1)``.
* Flagging rule: a point is flagged at level ``alpha`` iff ``p <= alpha``.
* ``threshold(alpha)`` returns the score ``t`` such that, for deterministic p-values,
  ``p(s) <= alpha  <=>  s > t`` (strict inequality). Because ``p`` is a non-increasing,
  left-continuous step function that only drops *just above* a calibration score, the set
  ``{s : p(s) <= alpha}`` is the open interval ``(t, inf)``: ``t`` is its infimum (itself a
  calibration score, which is *not* flagged). ``t = +inf`` when no score can be flagged
  (``alpha < 1/(n+1)``) and ``t = -inf`` when every score is flagged (``alpha >= 1``).
* Optional randomized (smoothed) p-values::

      p(s) = (#{cal > s} + U * (1 + #{cal == s})) / (n + 1),   U ~ Uniform(0, 1)

  are exactly Uniform(0, 1) under exchangeability, even with ties (``P(p <= alpha) = alpha``).
"""

from __future__ import annotations

import math
import warnings

import numpy as np

__all__ = ["ConformalCalibrator", "SmallCalibrationWarning", "max_count_at_level"]


class SmallCalibrationWarning(UserWarning):
    """Calibration set too small: no score can reach ``p <= alpha`` (``n + 1 < 1/alpha``)."""


def max_count_at_level(level: float, denom: int) -> int:
    """Largest integer ``k`` with ``k / denom <= level`` in floating point (``-1`` if none).

    Used so that integer cut-offs agree exactly with float comparisons such as ``p <= alpha``.
    """
    if denom <= 0:
        raise ValueError("denom must be positive")
    if not level >= 0:
        return -1
    k = min(int(math.floor(level * denom)), denom)
    while k + 1 <= denom and (k + 1) / denom <= level:
        k += 1
    while k >= 0 and k / denom > level:
        k -= 1
    return k


class ConformalCalibrator:
    """Split-conformal calibrator turning anomaly scores into valid p-values.

    Parameters
    ----------
    randomized : bool, default False
        If True, ``p_values`` returns smoothed p-values (exactly uniform under exchangeability).
    seed : int or None, default 0
        Seed of the generator used for randomized p-values. The generator is created once in
        ``__init__``; successive ``p_values`` calls (also across re-fits) draw fresh uniforms, so
        results are deterministic given the seed and the call sequence.
    """

    def __init__(self, randomized: bool = False, seed: int | None = 0) -> None:
        self.randomized = bool(randomized)
        self.seed = seed
        self._rng = np.random.default_rng(seed)
        self.cal_scores_: np.ndarray | None = None

    @property
    def n_cal(self) -> int:
        """Number of calibration scores (0 before ``fit``)."""
        return 0 if self.cal_scores_ is None else int(self.cal_scores_.size)

    def fit(self, cal_scores) -> ConformalCalibrator:
        """Store sorted calibration scores (higher = more anomalous).

        Raises
        ------
        ValueError
            If ``cal_scores`` is empty or contains NaN. ``+/-inf`` are allowed.
        """
        arr = np.asarray(cal_scores, dtype=float).ravel()
        if arr.size == 0:
            raise ValueError("cal_scores must not be empty")
        if np.isnan(arr).any():
            raise ValueError("cal_scores contains NaN; impute or drop before calibrating")
        # The generator is deliberately NOT re-seeded here: refitting must not replay the same
        # uniforms, which would correlate randomized p-values across fits.
        self.cal_scores_ = np.sort(arr)
        return self

    def _check_fitted(self) -> np.ndarray:
        if self.cal_scores_ is None:
            raise RuntimeError("ConformalCalibrator is not fitted; call fit() first")
        return self.cal_scores_

    def p_values(self, scores) -> np.ndarray:
        """Conformal p-values ``(1 + #{cal >= s}) / (n + 1)`` (or randomized variant).

        Vectorised with ``searchsorted``; output has the shape of ``scores``. NaN scores yield
        NaN p-values (never flagged by ``p <= alpha``).
        """
        cal = self._check_fitted()
        s = np.asarray(scores, dtype=float)
        shape = s.shape
        flat = s.ravel()
        n = cal.size
        nan = np.isnan(flat)
        left = np.searchsorted(cal, flat, side="left")  # #{cal < s}
        n_ge = n - left
        if self.randomized:
            right = np.searchsorted(cal, flat, side="right")  # #{cal <= s}
            n_gt = n - right
            n_eq = right - left
            u = self._rng.random(flat.size)
            p = (n_gt + u * (1.0 + n_eq)) / (n + 1.0)
        else:
            p = (1.0 + n_ge) / (n + 1.0)
        p = np.where(nan, np.nan, p)
        return p.reshape(shape)

    def _warn_if_small(self, alpha: float) -> bool:
        n = self.n_cal
        if alpha < 1.0 / (n + 1):
            warnings.warn(
                f"calibration set of size {n} is too small for alpha={alpha}: the smallest "
                f"attainable p-value is 1/(n+1)={1.0 / (n + 1):.4g}, so nothing can be flagged; "
                f"need n_cal >= {math.ceil(1.0 / alpha) - 1}",
                SmallCalibrationWarning,
                stacklevel=3,
            )
            return True
        return False

    def threshold(self, alpha: float) -> float:
        """Score cut-off ``t`` with ``p(s) <= alpha  <=>  s > t`` (deterministic p-values).

        Returns ``+inf`` (and emits :class:`SmallCalibrationWarning`) when ``alpha < 1/(n+1)``,
        and ``-inf`` when ``alpha >= 1``. For randomized p-values the equivalence holds only
        outside ties; ``s > t`` implies ``p <= alpha`` is then *not* guaranteed and ``p_values``
        should be used directly.
        """
        cal = self._check_fitted()
        alpha = _check_alpha(alpha)
        n = cal.size
        self._warn_if_small(alpha)
        # p(s) <= alpha  <=>  1 + #{cal >= s} <= alpha (n+1)  <=>  #{cal >= s} <= k
        k = max_count_at_level(alpha, n + 1) - 1
        if k < 0:
            return math.inf
        if k >= n:
            return -math.inf
        # #{cal >= s} <= k  <=>  s > cal_sorted[n - k - 1]
        return float(cal[n - k - 1])

    def flag(self, scores, alpha: float) -> np.ndarray:
        """Boolean array ``p_values(scores) <= alpha`` (warns if ``alpha < 1/(n+1)``)."""
        self._check_fitted()
        alpha = _check_alpha(alpha)
        self._warn_if_small(alpha)
        p = self.p_values(scores)
        with np.errstate(invalid="ignore"):
            return p <= alpha


def _check_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    return alpha
