"""Tests for behavior_engine.stats (robust, conformal, multiple, metrics, ensemble)."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom, norm
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.stats.multitest import multipletests

from behavior_engine.stats import (
    IQR_TO_SIGMA,
    MAD_TO_SIGMA,
    ConformalCalibrator,
    RankReference,
    RobustScaler,
    SmallCalibrationWarning,
    auprc,
    auroc,
    benjamini_hochberg,
    bonferroni,
    bootstrap_ci,
    fpr_at_threshold,
    holm,
    mad,
    max_count_at_level,
    rank_average,
    recall_at_fpr,
    robust_scale,
    robust_z,
    threshold_at_fpr,
    tpr_at_fpr,
    tpr_at_threshold,
)

# ----------------------------------------------------------------------------- robust


class TestRobust:
    def test_mad_unscaled_and_axis(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
        assert mad(x) == 1.0
        X = np.column_stack([x, 2 * x])
        np.testing.assert_allclose(mad(X, axis=0), [1.0, 2.0])
        np.testing.assert_allclose(mad(X.T, axis=1), [1.0, 2.0])
        assert mad(X, axis=None) == pytest.approx(
            np.median(np.abs(X.ravel() - np.median(X.ravel())))
        )

    def test_mad_nan_aware(self):
        assert mad([1.0, np.nan, 2.0, 3.0]) == 1.0
        assert np.isnan(mad([np.nan, np.nan]))

    def test_scaler_basic(self):
        rng = np.random.default_rng(0)
        X = rng.normal(5.0, 2.0, size=(2001, 3))
        sc = RobustScaler().fit(X)
        np.testing.assert_allclose(sc.center_, np.median(X, axis=0))
        np.testing.assert_allclose(sc.scale_, MAD_TO_SIGMA * mad(X))
        assert list(sc.scale_source_) == ["mad"] * 3
        Z = sc.transform(X)
        np.testing.assert_allclose(np.median(Z, axis=0), 0.0, atol=1e-12)
        # consistent for normal sigma: robust scale ~ 2 -> z-spread ~ 1
        np.testing.assert_allclose(sc.scale_, 2.0, rtol=0.1)
        np.testing.assert_allclose(sc.inverse_transform(Z), X)
        np.testing.assert_allclose(RobustScaler().fit_transform(X), Z)

    def test_scaler_nan(self):
        X = np.array([[1.0, np.nan], [2.0, 1.0], [np.nan, 2.0], [4.0, 3.0], [5.0, 4.0]])
        sc = RobustScaler().fit(X)
        np.testing.assert_allclose(sc.center_, [3.0, 2.5])
        Z = sc.transform(X)
        assert np.isnan(Z[0, 1]) and np.isnan(Z[2, 0])
        assert np.isfinite(Z[[1, 3, 4], 0]).all()
        assert Z[3, 0] == pytest.approx((4.0 - 3.0) / (MAD_TO_SIGMA * 1.5))

    def test_scaler_constant_and_fallback_chain(self):
        n = 20
        const = np.full(n, 7.0)
        # >50% equal values: MAD == 0 but IQR > 0
        iqr_col = np.r_[np.zeros(11), np.arange(1, 10, dtype=float)]
        # MAD == 0 and IQR == 0 but std > 0
        std_col = np.r_[np.zeros(18), [10.0, 20.0]]
        X = np.column_stack([const, iqr_col, std_col, np.full(n, np.nan)])
        assert mad(iqr_col) == 0.0
        sc = RobustScaler().fit(X)
        assert list(sc.scale_source_) == ["unit", "iqr", "std", "unit"]
        q75, q25 = np.percentile(iqr_col, [75, 25])
        assert sc.scale_[1] == pytest.approx((q75 - q25) / IQR_TO_SIGMA)
        assert sc.scale_[2] == pytest.approx(np.std(std_col, ddof=1))
        assert sc.scale_[0] == 1.0 and sc.scale_[3] == 1.0
        assert sc.center_[3] == 0.0
        assert np.all(np.isfinite(sc.scale_)) and np.all(sc.scale_ > 0)
        Z = sc.transform(X)
        np.testing.assert_array_equal(Z[:, 0], 0.0)
        assert np.isnan(Z[:, 3]).all()
        assert np.isfinite(Z[:, :3]).all()

    def test_scaler_single_row(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no RuntimeWarnings leak out
            sc = RobustScaler().fit(np.array([[1.0, -2.0, np.nan]]))
            Z = sc.transform(np.array([[1.0, -2.0, 3.0], [2.0, 0.0, 4.0]]))
        np.testing.assert_array_equal(sc.scale_, [1.0, 1.0, 1.0])
        np.testing.assert_allclose(Z, [[0.0, 0.0, 3.0], [1.0, 2.0, 4.0]])

    def test_scaler_1d_and_dataframe(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        z = RobustScaler().fit_transform(x)
        assert z.shape == (5,)
        df = pd.DataFrame({"a": x, "b": 2 * x}, index=list("vwxyz"))
        sc = RobustScaler().fit(df)
        out = sc.transform(df[["b", "a"]])  # reordered columns matched by name
        assert list(out.columns) == ["a", "b"]
        assert list(out.index) == list("vwxyz")
        np.testing.assert_allclose(out["a"], out["b"])
        with pytest.raises(ValueError, match="missing"):
            sc.transform(df[["a"]])
        with pytest.raises(ValueError, match="expected 2 features"):
            sc.transform(np.ones((2, 3)))

    def test_scaler_errors(self):
        with pytest.raises(RuntimeError):
            RobustScaler().transform(np.ones((2, 2)))
        with pytest.raises(ValueError):
            RobustScaler().fit(np.empty((0, 2)))
        with pytest.raises(ValueError):
            RobustScaler().fit(np.ones((2, 2, 2)))

    def test_robust_z(self):
        x = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
        z = robust_z(x)
        np.testing.assert_allclose(z, (x - 3.0) / MAD_TO_SIGMA)
        np.testing.assert_allclose(robust_z(x, center=0.0, scale=2.0), x / 2.0)
        np.testing.assert_array_equal(robust_z(np.full(4, 3.0)), 0.0)  # unit fallback
        X = np.column_stack([x, 10 * x])
        np.testing.assert_allclose(robust_z(X)[:, 1], robust_z(X)[:, 0])
        np.testing.assert_allclose(robust_z(X.T, axis=1), robust_z(X).T)
        assert robust_scale(x) == pytest.approx(MAD_TO_SIGMA)
        with pytest.raises(ValueError):
            robust_z(x, scale=0.0)


# ----------------------------------------------------------------------------- conformal


def _brute_p(cal, s):
    cal = np.asarray(cal)
    return np.array([(1 + np.sum(cal >= v)) / (len(cal) + 1) for v in np.atleast_1d(s)])


class TestConformal:
    def test_p_values_match_definition_with_ties(self):
        rng = np.random.default_rng(1)
        cal = rng.integers(0, 5, 50).astype(float)
        test = np.r_[rng.integers(-1, 7, 200).astype(float), 2.5]
        cc = ConformalCalibrator().fit(cal)
        np.testing.assert_allclose(cc.p_values(test), _brute_p(cal, test))
        # explicit tie example: cal = [1, 2, 2, 3]; s = 2 -> (1 + 3) / 5
        cc = ConformalCalibrator().fit([3.0, 2.0, 1.0, 2.0])
        np.testing.assert_allclose(cc.p_values([2.0, 3.0, 3.5, 0.0]), [0.8, 0.4, 0.2, 1.0])

    def test_shape_nan_and_errors(self):
        cc = ConformalCalibrator().fit(np.arange(10.0))
        assert cc.n_cal == 10
        p = cc.p_values(np.array([[0.0, np.nan], [100.0, 5.0]]))
        assert p.shape == (2, 2) and np.isnan(p[0, 1])
        assert p[1, 0] == pytest.approx(1 / 11)
        assert not cc.flag([np.nan], 0.5)[0]
        with pytest.raises(ValueError, match="NaN"):
            ConformalCalibrator().fit([1.0, np.nan])
        with pytest.raises(ValueError):
            ConformalCalibrator().fit([])
        with pytest.raises(RuntimeError):
            ConformalCalibrator().p_values([1.0])
        with pytest.raises(ValueError):
            cc.threshold(0.0)
        with pytest.raises(ValueError):
            cc.threshold(1.5)

    def test_threshold_equivalence(self):
        rng = np.random.default_rng(2)
        for cal in (rng.normal(size=137), rng.integers(0, 6, 80).astype(float)):
            cc = ConformalCalibrator().fit(cal)
            grid = np.unique(np.r_[cal, cal + 1e-9, cal - 1e-9, rng.normal(size=500) * 3])
            p = cc.p_values(grid)
            for alpha in (0.01, 0.05, 0.1, 0.29, 0.5, 1.0):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SmallCalibrationWarning)
                    t = cc.threshold(alpha)
                    flags = cc.flag(grid, alpha)
                np.testing.assert_array_equal(p <= alpha, grid > t)
                np.testing.assert_array_equal(flags, grid > t)
                if np.isfinite(t):
                    assert t in cal  # the threshold is a calibration score, itself not flagged
                    assert cc.p_values([t])[0] > alpha

    def test_threshold_extremes_and_small_n_warning(self):
        cc = ConformalCalibrator().fit(np.arange(50.0))  # n + 1 = 51 < 100 = 1/0.01
        with pytest.warns(SmallCalibrationWarning, match="too small"):
            assert cc.threshold(0.01) == math.inf
        with pytest.warns(SmallCalibrationWarning):
            assert not cc.flag(np.array([1e9]), 0.01).any()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert cc.threshold(1.0) == -math.inf
            # alpha = 1/(n+1) exactly is attainable: only s > max(cal) flagged
            assert ConformalCalibrator().fit(np.arange(99.0)).threshold(0.01) == 98.0

    def test_max_count_at_level_float_safety(self):
        assert max_count_at_level(0.29, 100) == 29  # 0.29 * 100 = 28.999999999999996
        assert max_count_at_level(0.07, 100) == 7
        assert max_count_at_level(0.0, 10) == 0
        assert max_count_at_level(1.0, 10) == 10
        assert max_count_at_level(-0.1, 10) == -1
        for d in range(1, 60):
            for lvl in np.linspace(0, 1, 41):
                k = max_count_at_level(lvl, d)
                assert k / d <= lvl and (k == d or (k + 1) / d > lvl)

    @pytest.mark.parametrize("alpha", [0.01, 0.05, 0.1])
    def test_validity_by_simulation(self, alpha):
        # Exchangeable data, independent repetitions, one test point each.
        reps, n_cal = 20000, 199
        rng = np.random.default_rng(int(alpha * 1000))
        data = rng.standard_normal((reps, n_cal + 1))
        cc = ConformalCalibrator()
        hits = 0
        for r in range(reps):
            cc.fit(data[r, :n_cal])
            hits += bool(cc.p_values(data[r, n_cal])[()] <= alpha)
        rate = hits / reps
        exact = math.floor(alpha * (n_cal + 1) + 1e-9) / (n_cal + 1)
        assert exact <= alpha
        upper = binom.ppf(0.9995, reps, alpha) / reps  # 99.9% two-sided band upper edge
        assert rate <= upper
        assert rate >= alpha - 0.01

    def test_validity_with_discrete_scores(self):
        # Heavy ties: deterministic p stays valid (conservative); randomized is exact.
        reps, n_cal, alpha = 20000, 99, 0.1
        rng = np.random.default_rng(7)
        data = rng.integers(0, 4, (reps, n_cal + 1)).astype(float)
        det, rnd = ConformalCalibrator(), ConformalCalibrator(randomized=True, seed=3)
        h_det = h_rnd = 0
        for r in range(reps):
            det.fit(data[r, :n_cal])
            rnd.fit(data[r, :n_cal])
            h_det += bool(det.p_values(data[r, n_cal])[()] <= alpha)
            h_rnd += bool(rnd.p_values(data[r, n_cal])[()] <= alpha)
        lo, hi = binom.ppf([0.0005, 0.9995], reps, alpha) / reps
        assert h_det / reps <= hi
        assert lo <= h_rnd / reps <= hi

    def test_randomized_uniform_and_deterministic(self):
        rng = np.random.default_rng(11)
        cal = rng.integers(0, 3, 500).astype(float)
        test = rng.integers(0, 3, 20000).astype(float)  # same distribution as cal
        p1 = ConformalCalibrator(randomized=True, seed=5).fit(cal).p_values(test)
        p2 = ConformalCalibrator(randomized=True, seed=5).fit(cal).p_values(test)
        np.testing.assert_array_equal(p1, p2)
        # refitting must not replay the same uniforms (would correlate p-values across fits)
        cc = ConformalCalibrator(randomized=True, seed=5).fit(cal)
        first = cc.p_values(test[:100])
        assert not np.array_equal(cc.fit(cal).p_values(test[:100]), first)
        assert ((p1 > 0) & (p1 <= 1)).all()
        # randomized p lies between #{cal > s}/(n+1) and the deterministic p
        pdet = ConformalCalibrator().fit(cal).p_values(test)
        assert (p1 <= pdet + 1e-15).all()
        # roughly uniform (conditional on this cal set, deviation is O(1/sqrt(n_cal)))
        for a in (0.1, 0.3, 0.5, 0.8):
            assert abs(np.mean(p1 <= a) - a) < 0.05

    def test_measured_fpr_matches_alpha_on_large_clean_set(self):
        # Mirrors the M2 acceptance criterion: FPR on fresh clean data within 0.5 pp of alpha.
        rng = np.random.default_rng(2024)
        alpha = 0.01
        cc = ConformalCalibrator().fit(rng.standard_normal(5000))
        clean = rng.standard_normal(200_000)
        fpr = np.mean(cc.p_values(clean) <= alpha)
        assert abs(fpr - alpha) <= 0.005
        assert np.mean(clean > cc.threshold(alpha)) == fpr


# ----------------------------------------------------------------------------- multiple


def _random_p(rng, m, ties=False, nan=False):
    p = rng.uniform(size=m) ** 2
    if ties:
        p = np.round(p, 2)
        p[: m // 5] = p[0]
    if nan:
        p[rng.choice(m, m // 7, replace=False)] = np.nan
    return p


class TestMultiple:
    @pytest.mark.parametrize(
        ("fn", "method"),
        [(benjamini_hochberg, "fdr_bh"), (bonferroni, "bonferroni"), (holm, "holm")],
    )
    @pytest.mark.parametrize("ties", [False, True])
    @pytest.mark.parametrize("nan", [False, True])
    def test_matches_statsmodels(self, fn, method, ties, nan):
        seed = ["fdr_bh", "bonferroni", "holm"].index(method) * 4 + 2 * ties + nan
        rng = np.random.default_rng(seed)
        for m in (1, 2, 7, 50, 333):
            p = _random_p(rng, m, ties, nan)
            out = fn(p)
            valid = ~np.isnan(p)
            np.testing.assert_array_equal(np.isnan(out), ~valid)
            if valid.any():
                expected = multipletests(p[valid], method=method)[1]
                np.testing.assert_allclose(out[valid], expected, rtol=1e-12, atol=1e-15)

    def test_bh_monotone_and_bounds(self):
        rng = np.random.default_rng(3)
        p = _random_p(rng, 200, ties=True)
        q = benjamini_hochberg(p)
        order = np.argsort(p)
        assert np.all(np.diff(q[order]) >= 0)
        assert np.all(q >= p) and np.all(q <= 1)
        assert np.all(holm(p) >= q - 1e-15)  # FWER adjustments are never smaller than BH
        assert np.all(bonferroni(p) >= holm(p))

    def test_shape_empty_and_errors(self):
        p = np.array([[0.01, 0.2], [np.nan, 0.03]])
        assert benjamini_hochberg(p).shape == (2, 2)
        assert holm([]).shape == (0,)
        assert np.isnan(benjamini_hochberg([np.nan, np.nan])).all()
        for fn in (benjamini_hochberg, bonferroni, holm):
            with pytest.raises(ValueError):
                fn([0.5, 1.2])
            with pytest.raises(ValueError):
                fn([-0.1])

    def test_hand_example(self):
        p = [0.01, 0.04, 0.03, 0.005]
        np.testing.assert_allclose(benjamini_hochberg(p), [0.02, 0.04, 0.04, 0.02])
        np.testing.assert_allclose(bonferroni(p), [0.04, 0.16, 0.12, 0.02])
        np.testing.assert_allclose(holm(p), [0.03, 0.06, 0.06, 0.02])


# ----------------------------------------------------------------------------- metrics


class TestMetrics:
    def test_auroc_auprc_match_sklearn(self):
        rng = np.random.default_rng(5)
        for trial in range(30):
            n = int(rng.integers(2, 300))
            y = rng.uniform(size=n) < rng.uniform(0.05, 0.6)
            y[0], y[1] = True, False
            s = rng.normal(size=n) + y * rng.uniform(0, 2)
            if trial % 2:
                s = np.round(s, 1)  # many ties
            if trial % 5 == 0:
                s = rng.integers(0, 3, n).astype(float)  # extreme ties
            assert auroc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
            assert auprc(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-12)
            assert auroc(y.astype(int), s) == auroc(y, s)

    def test_metric_edge_values(self):
        y = np.array([0, 0, 1, 1])
        assert auroc(y, [1, 2, 3, 4]) == 1.0
        assert auroc(y, [4, 3, 2, 1]) == 0.0
        assert auroc(y, [1, 1, 1, 1]) == 0.5
        assert auprc(y, [1, 1, 1, 1]) == 0.5  # prevalence
        assert auprc(y, [1, 2, 3, 4]) == 1.0

    def test_input_errors(self):
        with pytest.raises(ValueError, match="no positive"):
            auroc([0, 0, 0], [1, 2, 3])
        with pytest.raises(ValueError, match="no negative"):
            auprc([1, 1], [1, 2])
        with pytest.raises(ValueError, match="no negative"):
            tpr_at_fpr([1, 1], [1, 2], 0.1)
        with pytest.raises(ValueError, match="no positive"):
            bootstrap_ci(auroc, [0, 0], [1, 2])
        with pytest.raises(ValueError, match="binary"):
            auroc([0, 2, 1], [1, 2, 3])
        with pytest.raises(ValueError, match="NaN"):
            auroc([0, 1], [np.nan, 1])
        with pytest.raises(ValueError, match="same length"):
            auroc([0, 1, 1], [1, 2])
        with pytest.raises(ValueError):
            auroc([], [])
        with pytest.raises(ValueError):
            tpr_at_fpr([0, 1], [0, 1], 1.5)
        with pytest.raises(ValueError, match="no negative"):
            fpr_at_threshold([1, 1], [0, 1], 0.5)
        with pytest.raises(ValueError, match="no positive"):
            tpr_at_threshold([0, 0], [0, 1], 0.5)

    def test_tpr_at_fpr_conventions(self):
        # negatives 0..9 (10 of them), positives at 8.5, 9, 9.5, 10
        neg = np.arange(10.0)
        pos = np.array([8.5, 9.0, 9.5, 10.0])
        y = np.r_[np.zeros(10), np.ones(4)]
        s = np.r_[neg, pos]
        # fpr = 0.1 -> k = 1 negative may exceed t -> t = 2nd largest negative = 8
        assert threshold_at_fpr(y, s, 0.1) == 8.0
        assert fpr_at_threshold(y, s, 8.0) == pytest.approx(0.1)
        assert tpr_at_fpr(y, s, 0.1) == 1.0
        # fpr = 0 -> t = max negative = 9; positive tied at 9 is NOT detected (conservative)
        assert threshold_at_fpr(y, s, 0.0) == 9.0
        assert fpr_at_threshold(y, s, 9.0) == 0.0
        assert tpr_at_fpr(y, s, 0.0) == 0.5
        # fpr = 0.05 < 1/10 -> floor -> same as 0
        assert tpr_at_fpr(y, s, 0.05) == 0.5
        # fpr = 1 -> everything flagged
        assert threshold_at_fpr(y, s, 1.0) == -np.inf
        assert tpr_at_fpr(y, s, 1.0) == 1.0
        assert recall_at_fpr(y, s, 0.0) == tpr_at_fpr(y, s, 0.0)

    def test_tpr_at_fpr_tied_negatives_never_exceed_target(self):
        y = np.r_[np.zeros(10), np.ones(2)]
        s = np.r_[[0, 0, 0, 0, 0, 0, 5, 5, 5, 5], [5, 6]].astype(float)
        # fpr 0.2 -> k = 2 -> t = 3rd largest neg = 5; realised FPR 0 (ties, conservative)
        t = threshold_at_fpr(y, s, 0.2)
        assert t == 5.0
        assert fpr_at_threshold(y, s, t) == 0.0
        assert tpr_at_fpr(y, s, 0.2) == 0.5
        # fpr 0.4 -> k = 4 -> t = 5th largest = 0 -> FPR 0.4, both positives detected
        assert tpr_at_fpr(y, s, 0.4) == 1.0
        assert fpr_at_threshold(y, s, threshold_at_fpr(y, s, 0.4)) == pytest.approx(0.4)

    def test_tpr_at_fpr_random_invariants(self):
        rng = np.random.default_rng(9)
        for _ in range(50):
            n = int(rng.integers(5, 200))
            y = rng.uniform(size=n) < 0.3
            y[:2] = [True, False]
            s = np.round(rng.normal(size=n) + y, 1)
            for f in (0.0, 0.01, 0.05, 0.2, 0.5):
                t = threshold_at_fpr(y, s, f)
                assert fpr_at_threshold(y, s, t) <= f + 1e-12
                # t is minimal: any smaller candidate (next lower negative) exceeds the target
                lower = s[~y][s[~y] < t]
                if lower.size:
                    assert fpr_at_threshold(y, s, lower.max()) > f

    def test_bootstrap_deterministic_and_ordered(self):
        rng = np.random.default_rng(0)
        y = np.r_[np.zeros(80), np.ones(20)].astype(bool)
        s = rng.normal(size=100) + y
        a = bootstrap_ci(auroc, y, s, n_boot=200, seed=1)
        b = bootstrap_ci(auroc, y, s, n_boot=200, seed=1)
        assert a == b
        point, lo, hi = a
        assert point == auroc(y, s)
        assert lo <= point <= hi
        p2, lo2, hi2 = bootstrap_ci(auroc, y, s, n_boot=200, seed=1, stratified=False)
        assert p2 == point and lo2 <= hi2
        _, lo3, hi3 = bootstrap_ci(auroc, y, s, n_boot=200, seed=1, level=0.5)
        assert lo <= lo3 <= hi3 <= hi
        with pytest.raises(ValueError):
            bootstrap_ci(auroc, y, s, n_boot=0)
        with pytest.raises(ValueError):
            bootstrap_ci(auroc, y, s, level=1.0)

    def test_bootstrap_stratified_keeps_class_counts(self):
        y = np.r_[np.zeros(30), np.ones(5)].astype(bool)
        s = np.arange(35.0)
        seen = []

        def metric(yy, ss):
            seen.append(int(yy.sum()))
            return auroc(yy, ss)

        bootstrap_ci(metric, y, s, n_boot=50)
        assert set(seen) == {5}

    def test_bootstrap_unstratified_drops_single_class_resamples(self):
        y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)  # P(no positive) ~ 0.35
        s = np.arange(10.0)[::-1]
        point, lo, hi = bootstrap_ci(auroc, y, s, n_boot=100, seed=0, stratified=False)
        assert point == 1.0 and lo == hi == 1.0

    def test_bootstrap_coverage_simulation(self):
        true_auc = norm.cdf(1 / math.sqrt(2))  # pos ~ N(1,1), neg ~ N(0,1)
        rng = np.random.default_rng(123)
        covered = 0
        reps = 100
        for r in range(reps):
            y = np.r_[np.zeros(150), np.ones(50)].astype(bool)
            s = rng.normal(size=200) + y
            _, lo, hi = bootstrap_ci(auroc, y, s, n_boot=200, seed=r, level=0.95)
            covered += lo <= true_auc <= hi
        assert covered >= 90


# ----------------------------------------------------------------------------- ensemble


class TestEnsemble:
    def test_mid_rank_ecdf(self):
        ref = RankReference().fit(np.array([1.0, 2.0, 2.0, 3.0]))
        out = ref.transform(np.array([0.0, 1.0, 2.0, 2.5, 3.0, 9.0, np.nan]))
        np.testing.assert_allclose(out, [0.0, 0.125, 0.5, 0.75, 0.875, 1.0, np.nan], equal_nan=True)

    def test_frame_columns_and_nan_train(self):
        train = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan], "b": [10.0, 20.0, 30.0, 40.0]})
        ref = RankReference().fit(train)
        assert ref.columns_ == ["a", "b"]
        assert ref.sorted_["a"].size == 3
        test = pd.DataFrame({"b": [25.0, 0.0], "a": [2.0, np.nan]}, index=["x", "y"])
        out = ref.transform(test)
        assert list(out.columns) == ["a", "b"] and list(out.index) == ["x", "y"]
        np.testing.assert_allclose(out.to_numpy(), [[0.5, 0.5], [np.nan, 0.0]], equal_nan=True)
        comb = rank_average(test, ref)
        assert isinstance(comb, pd.Series) and comb.name == "score"
        np.testing.assert_allclose(comb.to_numpy(), [0.5, 0.0])  # NaN-aware mean
        with pytest.raises(ValueError, match="missing"):
            ref.transform(test[["a"]])

    def test_rank_average_bounds_and_monotonicity(self):
        rng = np.random.default_rng(4)
        train = rng.normal(size=(500, 3)) * [1.0, 10.0, 0.1]
        ref = RankReference().fit(train)
        test = rng.normal(size=(1000, 3)) * 5
        comb = rank_average(test, ref)
        assert comb.shape == (1000,)
        assert np.all((comb >= 0) & (comb <= 1))
        # increasing every method's score never decreases the ensemble score
        bumped = rank_average(test + np.abs(rng.normal(size=test.shape)), ref)
        assert np.all(bumped >= comb)
        # strictly increasing in a common shift through the train range
        grid = np.linspace(-1, 1, 50)[:, None] * [1.0, 10.0, 0.1]
        g = rank_average(grid, ref)
        assert np.all(np.diff(g) > 0)
        # extreme values hit the bounds exactly
        assert rank_average(np.full((1, 3), 1e9), ref)[0] == 1.0
        assert rank_average(np.full((1, 3), -1e9), ref)[0] == 0.0
        # train scores themselves average to ~0.5
        assert rank_average(train, ref).mean() == pytest.approx(0.5, abs=1e-12)

    def test_all_nan_row_and_errors(self):
        ref = RankReference().fit(np.ones((3, 2)))
        out = rank_average(np.array([[np.nan, np.nan], [1.0, np.nan]]), ref)
        assert np.isnan(out[0]) and out[1] == 0.5
        with pytest.raises(ValueError, match="expected 2"):
            ref.transform(np.ones((2, 3)))
        with pytest.raises(ValueError, match="no non-NaN"):
            RankReference().fit(np.array([[1.0, np.nan], [2.0, np.nan]]))
        with pytest.raises(RuntimeError):
            RankReference().transform(np.ones((1, 1)))
        with pytest.raises(ValueError):
            RankReference().fit(np.ones((2, 2, 2)))
