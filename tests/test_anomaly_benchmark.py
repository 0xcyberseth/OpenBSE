"""Tests for benchmarks.runner and scripts/run_anomaly_benchmark.py (SIMULATED outputs)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

from behavior_engine.benchmarks import (
    ANOMALY_TYPES,
    BenchmarkReport,
    clopper_pearson,
    make_fresh_clean,
    make_injected_anomaly_benchmark,
    run_injected_anomaly_benchmark,
)
from behavior_engine.detectors import AnomalousOutputDetector

ROOT = Path(__file__).resolve().parents[1]


def fast_factory(seed: int) -> AnomalousOutputDetector:
    return AnomalousOutputDetector(seed=seed, n_estimators=30, cluster_view=False)


@pytest.fixture(scope="module")
def report() -> BenchmarkReport:
    return run_injected_anomaly_benchmark(
        fast_factory,
        seeds=(0, 1),
        n_ref=400,
        n_test=400,
        anomaly_rate=0.05,
        alpha=0.05,
        n_boot=50,
        n_fresh=600,
    )


def test_per_seed_table(report):
    ps = report.per_seed
    assert list(ps["seed"]) == [0, 1]
    for c in [
        "auroc",
        "auprc",
        "tpr_at_1pct_fpr",
        "tpr_at_5pct_fpr",
        "fpr_fresh_clean_at_alpha",
        "n_flagged_test",
        "recall_at_flag",
    ] + [f"recall_{t}" for t in ANOMALY_TYPES]:
        assert c in ps.columns, c
    assert ps["auroc"].between(0, 1).all()
    assert (ps["n_fresh"] == 600).all()
    assert (ps[[f"n_{t}" for t in ANOMALY_TYPES]].sum(axis=1) == 20).all()
    assert (ps["n_cal"] > 0).all()


def test_aggregate_and_cis(report):
    ag = report.aggregate
    for m in ["auroc", "auprc", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr", "fpr_fresh_clean_at_alpha"]:
        a = ag[m]
        assert a["ci_low"] <= a["ci_high"]
        assert a["mean"] == pytest.approx(report.per_seed[m].mean())
        assert a["sd_over_seeds"] >= 0
    # AUROC's percentile bootstrap brackets the point estimate
    assert ag["auroc"]["ci_low"] <= ag["auroc"]["mean"] <= ag["auroc"]["ci_high"]
    assert set(f"recall_{t}" for t in ANOMALY_TYPES) <= set(ag)


def test_pooled_fpr(report):
    f = report.fpr
    assert f["n_fresh_total"] == 1200
    assert f["n_flagged_total"] == report.per_seed["n_flagged_fresh"].sum()
    assert f["pooled_rate"] == pytest.approx(f["n_flagged_total"] / 1200)
    lo, hi = f["pooled_ci95_clopper_pearson"]
    assert lo <= f["pooled_rate"] <= hi
    assert 0 < f["conformal_expected_fpr"] <= 0.05
    assert f["conformal_fpr_sd_per_seed"] > f["conformal_fpr_sd_of_seed_mean"] > 0


def test_ablation(report):
    ab = report.ablation
    assert set(ab["method"]) == {
        "ensemble",
        "robust_z",
        "mahalanobis",
        "iforest",
        "lof",
        "ecod",
        "knn",
        "conditional",
    }
    assert len(ab) == 2 * 8
    summ = report.ablation_summary()
    assert summ["auroc"].is_monotonic_decreasing


def test_acceptance_and_json(report):
    acc = report.acceptance
    for k in [
        "auroc_ge_0.90",
        "tpr_at_1pct_fpr_ge_0.80",
        "fpr_within_0.005_of_alpha_pooled",
        "all_pass",
    ]:
        assert isinstance(acc[k], bool)
    assert acc["all_pass"] == (
        acc["auroc_ge_0.90"]
        and acc["tpr_at_1pct_fpr_ge_0.80"]
        and acc["fpr_within_0.005_of_alpha_pooled"]
    )
    d = json.loads(report.to_json())
    assert "SIMULATED" in d["data"]
    assert d["config"]["n_fresh_per_seed"] == 600
    assert d["config"]["detector"] == "AnomalousOutputDetector"
    assert len(d["per_seed"]) == 2 and len(d["ablation_mean_over_seeds"]) == 8


def test_deterministic():
    kw = dict(seeds=(3,), n_ref=360, n_test=300, anomaly_rate=0.05, n_boot=20, alpha=0.05)
    a = run_injected_anomaly_benchmark(fast_factory, **kw)
    b = run_injected_anomaly_benchmark(fast_factory, **kw)
    pd.testing.assert_frame_equal(a.per_seed, b.per_seed)
    assert a.aggregate == b.aggregate


def test_fresh_clean_superset():
    b = make_injected_anomaly_benchmark(n_ref=120, n_test=50, seed=4)
    big = make_fresh_clean(4, n_ref=120, n_fresh=130)
    o_small, o_big = b.fresh_clean.outputs(), big.outputs()
    assert len(o_big) == 130
    pd.testing.assert_frame_equal(o_small, o_big.iloc[:50].reset_index(drop=True))
    np.testing.assert_array_equal(
        b.fresh_clean.activations("hs_002"), big.activations("hs_002")[:50]
    )
    # same world: the reference run is identical too
    ref_big = make_injected_anomaly_benchmark(n_ref=120, n_test=130, anomaly_rate=0.0, seed=4)
    pd.testing.assert_frame_equal(b.reference.outputs(), ref_big.reference.outputs())


def test_factory_calling_conventions():
    calls = []

    def no_arg():
        calls.append(None)
        return AnomalousOutputDetector(n_estimators=20, cluster_view=False)

    def with_seed(seed):
        calls.append(seed)
        return AnomalousOutputDetector(seed=seed, n_estimators=20, cluster_view=False)

    kw = dict(seeds=(5,), n_ref=360, n_test=200, anomaly_rate=0.05, n_boot=5, alpha=0.05)
    run_injected_anomaly_benchmark(no_arg, **kw)
    run_injected_anomaly_benchmark(with_seed, **kw)
    assert calls == [None, 5]


@pytest.mark.parametrize(
    "kw",
    [
        dict(seeds=()),
        dict(n_boot=0),
        dict(alpha=0.0),
        dict(anomaly_rate=0.001),
        dict(n_fresh=0),
    ],
)
def test_errors(kw):
    base = dict(seeds=(0,), n_ref=100, n_test=100, n_boot=5)
    base.update(kw)
    with pytest.raises(ValueError):
        run_injected_anomaly_benchmark(fast_factory, **base)


def test_clopper_pearson():
    for k, n in [(0, 50), (3, 100), (50, 50), (17, 2000)]:
        lo, hi = clopper_pearson(k, n)
        ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
        assert lo == pytest.approx(ci.low) and hi == pytest.approx(ci.high)
    with pytest.raises(ValueError):
        clopper_pearson(3, 2)


def test_script(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location(
        "run_anomaly_benchmark", ROOT / "scripts" / "run_anomaly_benchmark.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "sub" / "report.json"
    code = mod.main(
        [
            "--seeds",
            "0",
            "--n-ref",
            "360",
            "--n-test",
            "200",
            "--n-fresh",
            "300",
            "--anomaly-rate",
            "0.05",
            "--alpha",
            "0.05",
            "--n-boot",
            "10",
            "--out",
            str(out),
        ]
    )
    assert code in (0, 2)
    d = json.loads(out.read_text())
    assert d["config"]["n_fresh_per_seed"] == 300 and d["config"]["seeds"] == [0]
    assert d["config"]["detector_params_last_seed"]["reference_vocab"] is True
    printed = capsys.readouterr().out
    assert json.loads(printed) == d
    assert code == (0 if d["acceptance"]["all_pass"] else 2)


@pytest.mark.slow
def test_full_benchmark_meets_acceptance():
    """Full-size run (3 seeds, 2000/2000): the M2 acceptance criteria on simulated outputs."""
    rep = run_injected_anomaly_benchmark(seeds=(0, 1, 2), n_boot=200, n_fresh=4000)
    assert rep.aggregate["auroc"]["mean"] >= 0.90
    assert rep.aggregate["tpr_at_1pct_fpr"]["mean"] >= 0.80
    assert rep.acceptance["fpr_within_0.005_of_alpha_pooled"]
