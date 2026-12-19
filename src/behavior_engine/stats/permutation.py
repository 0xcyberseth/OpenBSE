"""Paired permutation (sign-flip) test.

Used by the version comparison detector: the same inputs are run through two models, so each
input gives a pair ``(x_i, y_i)``. Under the null that the two versions behave the same, the sign
of each difference ``d_i = x_i - y_i`` is exchangeable, so flipping signs at random gives the null
distribution of the mean difference.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

__all__ = ["PermutationResult", "paired_permutation_test"]

_ALTERNATIVES = ("two-sided", "greater", "less")
# Enumerate all 2**n sign patterns instead of sampling when there are at most this many.
_EXACT_LIMIT = 2**16
# Max sign-matrix entries held in memory at once when sampling.
_CHUNK_ELEMENTS = 2**22


@dataclass(frozen=True)
class PermutationResult:
    """Outcome of :func:`paired_permutation_test`.

    ``statistic`` is the observed mean difference ``mean(x - y)``; ``n`` the number of pairs used
    (pairs with a NaN are dropped); ``exact`` tells whether every sign pattern was enumerated.
    """

    statistic: float
    p_value: float
    n: int
    n_permutations: int
    exact: bool


def _tail_count(null: np.ndarray, observed: float, alternative: str) -> int:
    # Small tolerance so that ties with the observed value are counted despite float rounding.
    tol = 1e-12 * max(1.0, abs(observed))
    if alternative == "greater":
        return int(np.sum(null >= observed - tol))
    if alternative == "less":
        return int(np.sum(null <= observed + tol))
    return int(np.sum(np.abs(null) >= abs(observed) - tol))


def paired_permutation_test(
    x,
    y,
    *,
    n_permutations: int = 9999,
    alternative: str = "two-sided",
    seed: int = 0,
) -> PermutationResult:
    """Sign-flip permutation test of ``mean(x - y) == 0`` for paired samples.

    If ``n <= 16`` every sign pattern is enumerated and the p-value is
    exact. Otherwise ``n_permutations`` random patterns are drawn (deterministic for a given
    ``seed``) and ``p = (1 + #{null at least as extreme}) / (n_permutations + 1)``, which is a
    valid p-value. ``alternative`` is ``"two-sided"``, ``"greater"`` (x tends to be larger) or
    ``"less"``. Pairs where either value is NaN are dropped.
    """
    if alternative not in _ALTERNATIVES:
        raise ValueError(f"alternative must be one of {_ALTERNATIVES}, got {alternative!r}")
    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1")
    xa = np.asarray(x, dtype=float).ravel()
    ya = np.asarray(y, dtype=float).ravel()
    if xa.shape != ya.shape:
        raise ValueError(f"x and y must have the same length, got {xa.size} and {ya.size}")
    keep = ~(np.isnan(xa) | np.isnan(ya))
    d = xa[keep] - ya[keep]
    n = d.size
    if n == 0:
        raise ValueError("no complete pairs to test")

    observed = float(d.mean())
    if 2**n <= _EXACT_LIMIT:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
        null = signs @ d / n
        p = _tail_count(null, observed, alternative) / null.size
        return PermutationResult(observed, float(p), n, int(null.size), True)

    # Draw sign patterns in chunks so memory stays bounded for large n.
    rng = np.random.default_rng(seed)
    chunk = max(1, _CHUNK_ELEMENTS // n)
    count = 0
    for start in range(0, n_permutations, chunk):
        size = min(chunk, n_permutations - start)
        signs = rng.choice((1.0, -1.0), size=(size, n))
        count += _tail_count(signs @ d / n, observed, alternative)
    p = (1 + count) / (n_permutations + 1)
    return PermutationResult(observed, float(p), n, n_permutations, False)
