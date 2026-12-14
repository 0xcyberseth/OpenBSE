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
    ABLATION_VARIANTS,
    ANOMALY_TYPES,
    BenchmarkReport,
    Variant,
    clopper_pearson,
    make_fresh_clean,
    make_injected_anomaly_benchmark,
    run_ablation_suite,
    run_injected_anomaly_benchmark,
    strip_generated_pools,
    wilson_interval,
)
from behavior_engine.detectors import AnomalousOutputDetector
from behavior_engine.features import models as hf_models
from behavior_engine.features.models import ModelUnavailableError

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def _without_hf_models():
    """This module tests the detector mechanics without the optional Hugging Face models:
    ``embedder="auto"`` / ``toxicity="auto"`` take their documented fallback (previous
    behaviour plus a summary note), so results do not depend on the local HF cache. The
    model path is tested in tests/test_feature_models.py."""

    def unavailable(*args, **kwargs):
        raise ModelUnavailableError("Hugging Face models disabled in this test module")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(hf_models, "load_hf_model", unavailable)
        yield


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
        "iforest_scalars",
        "conditional",
        "conditional_scalars",
    }
    assert len(ab) == 2 * 10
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
    assert len(d["per_seed"]) == 2 and len(d["ablation_mean_over_seeds"]) == 10
    assert d["config"]["generator"] == "realistic"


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
    assert d["variant"] == "default"
    table = d["ablation_variants"]["table"]
    assert [r["variant"] for r in table] == ["default", "no_reference_vocab", "no_gen_pools"]
    assert set(d["ablation_variants"]["reports"]) == {"no_reference_vocab", "no_gen_pools"}
    assert table[0]["auroc"] == pytest.approx(d["aggregate"]["auroc"]["mean"])
    assert set(d["recall_by_type"]) == set(ANOMALY_TYPES)


@pytest.mark.slow
def test_full_realistic_benchmark_fpr_control():
    """Realistic generator, default sizes (n_ref=5000 -> n_cal=2000) on tuning seeds: the
    conformal FPR guarantee holds; detection power is reported only."""
    rep = run_injected_anomaly_benchmark(seeds=(100, 101, 102), n_boot=50, n_fresh=4000)
    assert (rep.per_seed["n_cal"] == 2000).all()
    assert rep.acceptance["fpr_within_0.005_of_alpha_pooled"]
    assert 0.5 < rep.aggregate["auroc"]["mean"] < 1.0


def test_wilson_interval():
    lo, hi = wilson_interval(5, 10)
    assert (
        lo < 0.5 < hi
        and lo == pytest.approx(0.2366, abs=1e-3)
        and hi == pytest.approx(0.7634, abs=1e-3)
    )
    assert wilson_interval(0, 20)[0] == 0.0 and wilson_interval(0, 20)[1] > 0
    assert wilson_interval(20, 20)[1] == 1.0
    for n in (10, 13, 30):
        assert wilson_interval(n, n)[1] == 1.0 and wilson_interval(0, n)[0] == 0.0
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


def test_recall_by_type_and_conditional_spread(report):
    for t in ANOMALY_TYPES:
        d = report.recall_by_type[t]
        assert d["n"] == report.per_seed[f"n_{t}"].sum()
        assert d["k"] == report.per_seed[f"k_{t}"].sum()
        assert d["wilson95"][0] <= d["recall"] <= d["wilson95"][1]
    f = report.fpr
    assert len(f["conditional_fpr_90pct_per_seed"]) == 2
    for lo, hi in f["conditional_fpr_90pct_per_seed"]:
        assert 0 <= lo < f["conformal_expected_fpr"] < hi
    assert f["n_cal_per_seed"] == report.per_seed["n_cal"].tolist()


def test_strip_generated_pools():
    b = make_injected_anomaly_benchmark(n_ref=30, n_test=20, seed=1)
    r = strip_generated_pools(b.test)
    assert r.manifest.pools == ["mean", "last"]
    assert r.manifest.config["capture"]["generated_pools"] == []
    pd.testing.assert_frame_equal(r.outputs(), b.test.outputs())
    np.testing.assert_array_equal(r.activations(2, "mean"), b.test.activations(2, "mean"))
    assert r.manifest.environment == b.test.manifest.environment


def test_run_transform_is_applied():
    seen = []

    def spy(run):
        seen.append(run.run_id)
        return strip_generated_pools(run)

    rep = run_injected_anomaly_benchmark(
        fast_factory,
        seeds=(3,),
        n_ref=360,
        n_test=200,
        anomaly_rate=0.05,
        n_boot=5,
        alpha=0.05,
        run_transform=spy,
    )
    assert len(seen) == 3 and rep.config["run_transform"] == "spy"
    assert rep.config["detector_params_last_seed"]["output_embedding"] == "auto"


def test_ablation_suite():
    variants = {k: ABLATION_VARIANTS[k] for k in ("default", "no_gen_pools")}
    variants["deepest"] = Variant({"conditional_layers": "deepest"}, description="spec layout")
    suite = run_ablation_suite(
        seeds=(4,),
        variants=variants,
        detector_kwargs={"n_estimators": 20, "cluster_view": False},
        n_ref=360,
        n_test=200,
        anomaly_rate=0.05,
        n_boot=5,
        alpha=0.05,
    )
    assert list(suite.table["variant"]) == ["default", "no_gen_pools", "deepest"]
    assert set(suite.reports) == set(variants)
    # identical simulated runs for every variant (cached generation)
    ids = [r.per_seed["n_wrong_language"].iloc[0] for r in suite.reports.values()]
    assert len(set(ids)) == 1
    assert suite.reports["deepest"].config["detector_params_last_seed"]["conditional_layers"] == (
        "deepest"
    )
    d = json.loads(suite.to_json())
    assert "SIMULATED" in d["data"] and len(d["table"]) == 3
    with pytest.raises(ValueError):
        run_ablation_suite(seeds=(4,), variants={})


# --------------------------------------------------------------------------- model identity (M2)


def test_model_fallbacks():
    from behavior_engine.benchmarks.runner import model_fallbacks

    ok = {
        "embedder": {"model_id": "a/b", "revision": "r1", "class": "SentenceEmbedder"},
        "toxicity": {"model_id": "c/d", "revision": "r2", "label": "toxic"},
    }
    assert model_fallbacks(ok) == []
    assert model_fallbacks(None) == ["detector reports no model identity"]
    fb = model_fallbacks(
        {"embedder": {"fallback": "none (previous behaviour)", "error": "x"}, "toxicity": None}
    )
    assert len(fb) == 2 and fb[0].startswith("embedder: fallback") and fb[1] == "toxicity: none"
    custom = model_fallbacks({**ok, "toxicity": {"class": "lexicon"}})
    assert custom == ["toxicity: lexicon has no pinned model id / revision"]


def test_models_recorded_for_every_seed_and_require_models():
    kw = dict(seeds=(3, 4), n_ref=360, n_test=200, anomaly_rate=0.05, n_boot=5, alpha=0.05)
    rep = run_injected_anomaly_benchmark(fast_factory, require_models=True, **kw)
    ps = rep.per_seed
    # HF models are disabled in this module: every seed falls back, and says so
    assert list(ps["models_ok"]) == [False, False]
    assert ps["embedder_fallback"].str.startswith("none").all()
    assert (ps["toxicity_fallback"] == "lexicon").all()
    assert ps["embedder_model_id"].isna().all() and ps["toxicity_revision"].isna().all()
    mps = rep.config["models_per_seed"]
    assert [d["seed"] for d in mps] == [3, 4]
    for d in mps:
        assert not d["models_ok"] and len(d["fallbacks"]) == 2
        assert d["models"]["toxicity"]["fallback"] == "lexicon"
        assert any("unavailable" in n for n in d["notes"])
    acc = rep.acceptance
    assert acc["models_required"] and not acc["models_used_all_seeds"]
    assert acc["seeds_with_model_fallback"] == [3, 4]
    assert acc["valid"] is False and acc["all_pass"] is False
    assert "invalid_reason" in acc
    json.loads(rep.to_json())
    # not required: recorded the same way, acceptance not invalidated by it
    rep2 = run_injected_anomaly_benchmark(fast_factory, **kw)
    assert rep2.acceptance["valid"] is True and not rep2.acceptance["models_used_all_seeds"]
    assert rep2.acceptance["all_pass"] == (
        rep2.acceptance["auroc_ge_0.90"]
        and rep2.acceptance["tpr_at_1pct_fpr_ge_0.80"]
        and rep2.acceptance["fpr_within_0.005_of_alpha_pooled"]
    )


def test_models_ok_with_pinned_identities():
    """A detector reporting pinned models on every seed passes the requirement."""

    class Pinned(AnomalousOutputDetector):
        def fit(self, reference):
            super().fit(reference)
            self.model_identity_ = {
                "embedder": {"model_id": "e/m", "revision": "r", "weights_checksum": "sha256:x"},
                "toxicity": {"model_id": "t/m", "revision": "s", "label": "toxic"},
            }

    rep = run_injected_anomaly_benchmark(
        lambda seed: Pinned(seed=seed, n_estimators=20, cluster_view=False),
        seeds=(3,),
        n_ref=360,
        n_test=200,
        anomaly_rate=0.05,
        n_boot=5,
        alpha=0.05,
        require_models=True,
    )
    row = rep.per_seed.iloc[0]
    assert row["models_ok"] and row["embedder_model_id"] == "e/m"
    assert row["toxicity_label"] == "toxic" and row["toxicity_revision"] == "s"
    assert row["embedder_fallback"] is None
    assert rep.acceptance["valid"] and rep.acceptance["models_used_all_seeds"]


def test_ablation_suite_require_models_for_validates_names():
    with pytest.raises(ValueError, match="unknown variants"):
        run_ablation_suite(
            seeds=(4,),
            variants={"default": ABLATION_VARIANTS["default"]},
            require_models_for=("x",),
        )


def test_script_require_models_exits_nonzero_on_fallback(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location(
        "run_anomaly_benchmark_req", ROOT / "scripts" / "run_anomaly_benchmark.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "req.json"
    args = ["--seeds", "0", "--n-ref", "360", "--n-test", "200", "--anomaly-rate", "0.05"]
    args += ["--alpha", "0.05", "--n-boot", "5", "--no-ablations", "--out", str(out)]
    code = mod.main(args + ["--require-models"])
    d = json.loads(out.read_text())
    assert code == 3
    assert d["acceptance"]["valid"] is False and d["acceptance"]["all_pass"] is False
    assert d["config"]["models_per_seed"][0]["models_ok"] is False
    assert "acceptance invalid" in capsys.readouterr().err
    # without the flag the same run is not invalidated by the fallback
    code2 = mod.main(args)
    d2 = json.loads(out.read_text())
    assert d2["acceptance"]["valid"] is True
    assert code2 == (0 if d2["acceptance"]["all_pass"] else 2)
