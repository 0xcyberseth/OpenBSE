from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import permutation_test

from behavior_engine.stats import PermutationResult, paired_permutation_test


def _scipy_exact(x, y, alternative):
    res = permutation_test(
        (x, y),
        lambda a, b: np.mean(a - b),
        permutation_type="samples",
        alternative=alternative,
        n_resamples=np.inf,
    )
    return res.pvalue


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_exact_matches_scipy(alternative):
    rng = np.random.default_rng(1)
    x = rng.normal(size=10)
    y = x + rng.normal(0.4, 1.0, size=10)
    res = paired_permutation_test(x, y, alternative=alternative)
    assert res.exact
    assert res.n_permutations == 2**10
    assert res.p_value == pytest.approx(_scipy_exact(x, y, alternative))


def test_identical_samples_give_p_one():
    x = np.arange(30.0)
    res = paired_permutation_test(x, x)
    assert res.statistic == 0.0
    assert res.p_value == 1.0


def test_clear_shift_is_detected():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    res = paired_permutation_test(x + 0.5, x + rng.normal(0, 0.1, 200), n_permutations=999)
    assert not res.exact
    assert res.p_value == pytest.approx(1 / 1000)
    assert res.statistic > 0


def test_one_sided_direction():
    rng = np.random.default_rng(2)
    y = rng.normal(size=100)
    x = y + 0.3 + rng.normal(0, 0.2, 100)
    assert paired_permutation_test(x, y, alternative="greater").p_value < 0.01
    assert paired_permutation_test(x, y, alternative="less").p_value > 0.99


def test_null_p_values_are_roughly_uniform():
    rng = np.random.default_rng(3)
    ps = [
        paired_permutation_test(
            rng.normal(size=40), rng.normal(size=40), n_permutations=199, seed=i
        ).p_value
        for i in range(200)
    ]
    assert np.mean(np.array(ps) <= 0.05) < 0.1
    assert 0.35 < np.mean(ps) < 0.65


def test_sampled_test_is_deterministic_per_seed():
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=50), rng.normal(size=50)
    a = paired_permutation_test(x, y, n_permutations=499, seed=7)
    b = paired_permutation_test(x, y, n_permutations=499, seed=7)
    assert a == b


def test_chunked_sampling_matches_single_chunk(monkeypatch):
    import behavior_engine.stats.permutation as perm

    rng = np.random.default_rng(5)
    x, y = rng.normal(size=40), rng.normal(0.1, 1, size=40)
    full = paired_permutation_test(x, y, n_permutations=300, seed=1)
    monkeypatch.setattr(perm, "_CHUNK_ELEMENTS", 40 * 7)
    chunked = paired_permutation_test(x, y, n_permutations=300, seed=1)
    assert 0 < chunked.p_value <= 1
    # Different chunking draws different patterns, but both estimate the same p-value.
    assert abs(chunked.p_value - full.p_value) < 0.15


def test_nan_pairs_are_dropped():
    x = np.array([1.0, 2.0, np.nan, 4.0])
    y = np.array([0.0, np.nan, 1.0, 1.0])
    res = paired_permutation_test(x, y)
    assert res.n == 2
    assert res.statistic == pytest.approx(2.0)


def test_result_type():
    res = paired_permutation_test([1.0, 2.0], [0.0, 0.0])
    assert isinstance(res, PermutationResult)
    assert res.p_value == pytest.approx(0.5)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"x": [1.0, 2.0], "y": [1.0]}, "same length"),
        ({"x": [np.nan], "y": [1.0]}, "no complete pairs"),
        ({"x": [], "y": []}, "no complete pairs"),
        ({"x": [1.0], "y": [0.0], "alternative": "both"}, "alternative"),
        ({"x": [1.0], "y": [0.0], "n_permutations": 0}, "n_permutations"),
    ],
)
def test_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        paired_permutation_test(**kwargs)
