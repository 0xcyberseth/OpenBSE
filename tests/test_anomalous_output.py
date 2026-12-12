"""Tests for detectors.anomalous_output (AnomalousOutputDetector) on SIMULATED and tiny-model runs."""

from __future__ import annotations

import json
import math
import re
import warnings

import numpy as np
import pandas as pd
import pytest

from behavior_engine.benchmarks.injected_anomalies import make_injected_anomaly_benchmark
from behavior_engine.core import CaptureSpec, GenerationSpec, ModelSpec, ProbeSetRef, RunConfig
from behavior_engine.core.interfaces import Detector
from behavior_engine.core.registry import get_detector, list_detectors
from behavior_engine.core.types import DetectorResult
from behavior_engine.detectors import AnomalousOutputDetector
from behavior_engine.detectors.anomalous_output import (
    DEFAULT_METHODS,
    ECOD,
    _vocab_features,
    _words,
    split_reference,
)
from behavior_engine.features import HashingEmbedder
from behavior_engine.harness.pipeline import execute_run
from behavior_engine.probes import tiny_reference
from behavior_engine.stats import auroc
from behavior_engine.stats.conformal import ConformalCalibrator
from behavior_engine.store import ActivationStore
from behavior_engine.testing.memory_run import MemoryRunHandle

FAST = dict(n_estimators=50, cluster_view=False)


def _rebuild(run, outputs=None, acts=None, keep_layers=None, drop_cols=(), run_id=None):
    """Copy a MemoryRunHandle with modified outputs / activations."""
    out = run.outputs() if outputs is None else outputs
    out = out.drop(columns=[c for c in drop_cols if c in out.columns])
    if acts is None:
        acts = {}
        for key in run.layers():
            if keep_layers is not None and key not in keep_layers:
                continue
            for pool in run.manifest.pools:
                acts[(key, pool)] = run.activations(key, pool)
    cfg = dict(run.manifest.config)
    if "generated_text" not in out.columns:
        cfg = {**cfg, "generation": {**cfg["generation"], "max_new_tokens": 0}}
    return MemoryRunHandle(
        run_id or run.run_id + "-copy",
        out,
        run.probe_items(),
        acts,
        config=cfg,
        generation_eos_ids=[3],
    )


@pytest.fixture(scope="module")
def bench():
    return make_injected_anomaly_benchmark(n_ref=500, n_test=300, anomaly_rate=0.1, seed=11)


@pytest.fixture(scope="module")
def fitted(bench, tmp_path_factory):
    art = tmp_path_factory.mktemp("artifacts")
    det = AnomalousOutputDetector(seed=3, artifact_dir=art, n_estimators=50)
    det.fit(bench.reference)
    return det, det.score(bench.test), art


# --------------------------------------------------------------------------- protocol


def test_protocol_and_registry():
    det = AnomalousOutputDetector()
    assert isinstance(det, Detector)
    assert det.name == "anomalous_output"
    assert "anomalous_output" in list_detectors()
    via = get_detector("anomalous_output", alpha=0.05, seed=4)
    assert isinstance(via, AnomalousOutputDetector)
    assert via.alpha == 0.05 and via.seed == 4
    assert {"outputs", "reference_run", "activations:last:mean", "activations:first:mean"} <= (
        det.requires
    )
    assert "probe_items" in AnomalousOutputDetector(embedder=HashingEmbedder(16)).requires


def test_requires_resolved_after_fit(fitted):
    det, _, _ = fitted
    assert det.requires == {
        "outputs",
        "reference_run",
        "activations:hs_002:mean",
        "activations:hs_001:mean",
    }


@pytest.mark.parametrize(
    "kw",
    [
        dict(alpha=0.0),
        dict(alpha=1.5),
        dict(calibration_fraction=1.0),
        dict(methods=("nope",)),
        dict(methods=(), conditional=False),
        dict(rank_folds=1),
        dict(knn_k=0),
        dict(combine="median"),
        dict(conditional_targets="x"),
        dict(tail_fraction=1.0),
    ],
)
def test_invalid_parameters(kw):
    with pytest.raises(ValueError):
        AnomalousOutputDetector(**kw)


def test_score_before_fit_raises(bench):
    with pytest.raises(RuntimeError, match="not fitted"):
        AnomalousOutputDetector().score(bench.test)


def test_too_few_reference_rows():
    small = make_injected_anomaly_benchmark(n_ref=40, n_test=10, seed=0)
    with pytest.raises(ValueError, match="min_reference"):
        AnomalousOutputDetector().fit(small.reference)
    # the limit is configurable
    AnomalousOutputDetector(min_reference=30, **FAST).fit(small.reference)


# --------------------------------------------------------------------------- result schema


def test_result_schema(fitted, bench):
    det, res, _ = fitted
    assert isinstance(res, DetectorResult)
    s = res.scores
    assert len(s) == 300 and list(s["input_index"]) == list(range(300))
    for c in ["input_id", "score", "p_value", "q_value", "flag", "top_features", "nearest_clean"]:
        assert c in s.columns
    for m in DEFAULT_METHODS + ("conditional",):
        assert f"score_{m}" in s.columns
    assert s["score"].notna().all()
    assert ((s["p_value"] > 0) & (s["p_value"] <= 1)).all()
    assert (s["q_value"] >= s["p_value"] - 1e-12).all()
    assert (s["flag"] == (s["p_value"] <= det.alpha)).all()
    # flags: exactly the flagged rows, with the score column
    assert "score" in res.flags.columns
    assert res.flags["input_id"].tolist() == s.loc[s["flag"], "input_id"].tolist()
    # summary JSON-serialisable with the documented keys
    json.dumps(res.summary)
    sm = res.summary
    for k in [
        "alpha",
        "n",
        "n_flagged",
        "expected_false_positives",
        "threshold",
        "methods",
        "calibration_size",
        "binomial_p_value",
        "betabinom_p_value",
        "notes",
    ]:
        assert k in sm
    assert sm["n"] == 300 and sm["n_flagged"] == int(s["flag"].sum())
    assert sm["expected_false_positives"] == pytest.approx(0.01 * 300)
    assert sm["calibration_size"] == len(det.calibration_ids_)
    # threshold rule: p <= alpha  <=>  score > threshold
    assert ((s["score"] > sm["threshold"]) == s["flag"]).all()


def test_top_features_and_nearest_clean_format(fitted, bench):
    det, res, _ = fitted
    pat = re.compile(r"^[a-z0-9_]+=[+-][0-9.e+-]+$")
    ref_ids = set(bench.reference.outputs()["input_id"])
    for tf, nc in zip(res.scores["top_features"], res.scores["nearest_clean"], strict=True):
        assert isinstance(tf, list) and len(tf) == 3
        assert all(pat.match(x) for x in tf), tf
        names = [x.split("=")[0] for x in tf]
        assert set(names) <= set(det.scalar_cols_) and len(set(names)) == 3
        assert isinstance(nc, list) and len(nc) == 3 and set(nc) <= ref_ids
    # the top feature is the one with the largest |robust z|
    first = res.scores["top_features"].iloc[0]
    zs = [abs(float(x.split("=")[1])) for x in first]
    assert zs == sorted(zs, reverse=True)


def test_nearest_clean_of_reference_row_is_itself(bench):
    det = AnomalousOutputDetector(**FAST)
    det.fit(bench.reference)
    res = det.score(bench.reference)
    pairs = zip(res.scores["input_id"], res.scores["nearest_clean"], strict=True)
    hits = [nc[0] == iid for iid, nc in pairs]
    assert np.mean(hits) > 0.99


def test_cluster_artifact(fitted, bench):
    _, res, art = fitted
    path = res.artifacts["clusters"]
    assert path.exists() and path.parent == art
    table = pd.read_csv(path)
    assert list(table.columns) == [
        "input_id",
        "source",
        "cluster",
        "is_noise",
        "is_new_small_cluster",
    ]
    assert len(table) == 500 + 300
    assert set(table["source"]) == {"reference", "run"}
    assert (table["is_noise"] == (table["cluster"] < 0)).all()
    # new small clusters never contain reference rows
    new = table[table["is_new_small_cluster"]]
    assert (new["source"] == "run").all()
    assert "cluster" in res.scores.columns
    assert res.summary["n_clusters"] >= 1


def test_cluster_artifact_temp_dir_default(bench):
    det = AnomalousOutputDetector(n_estimators=20)
    det.fit(bench.reference)
    res = det.score(bench.fresh_clean)
    assert res.artifacts["clusters"].exists()
    assert res.artifacts["clusters"].name.startswith("clusters_")


def test_cluster_view_off(bench):
    det = AnomalousOutputDetector(**FAST)
    det.fit(bench.reference)
    res = det.score(bench.test)
    assert res.artifacts == {} and "cluster" not in res.scores.columns


# --------------------------------------------------------------------------- determinism


def test_deterministic_for_fixed_seed(bench):
    a = AnomalousOutputDetector(seed=5, **FAST)
    b = AnomalousOutputDetector(seed=5, **FAST)
    a.fit(bench.reference)
    b.fit(bench.reference)
    ra, rb = a.score(bench.test), b.score(bench.test)
    pd.testing.assert_frame_equal(ra.scores, rb.scores, check_exact=True)
    assert ra.summary == rb.summary
    c = AnomalousOutputDetector(seed=6, **FAST)
    c.fit(bench.reference)
    assert c.calibration_ids_ != a.calibration_ids_


def test_split_reference():
    ids = [f"x-{i}" for i in range(5000)]
    cal = split_reference(ids, 0.3, seed=1)
    assert abs(cal.mean() - 0.3) < 0.03
    # per-id decision, independent of order and of the other ids
    rev = split_reference(ids[::-1], 0.3, seed=1)[::-1]
    assert (cal == rev).all()
    assert (split_reference(ids[:10], 0.3, seed=1) == cal[:10]).all()
    assert not (split_reference(ids, 0.3, seed=2) == cal).all()
    with pytest.raises(ValueError):
        split_reference(ids, 0.0, seed=1)


# --------------------------------------------------------------------------- calibration hygiene


def test_calibration_uses_only_held_out_rows(fitted, bench):
    det, _, _ = fitted
    tr, ca = set(det.train_ids_), set(det.calibration_ids_)
    assert not tr & ca
    assert tr | ca == set(bench.reference.outputs()["input_id"])
    assert det.n_cal_ == len(ca) and det.n_train_ == len(tr)
    # the calibration scores are exactly what the final (train-fitted) model gives the
    # calibration rows, i.e. out-of-sample scores, and nothing from the train rows
    ref_scores = det.score(bench.reference).scores.set_index("input_id")["score"]
    np.testing.assert_allclose(
        det.calibrator_.cal_scores_, np.sort(ref_scores.loc[det.calibration_ids_].to_numpy())
    )
    np.testing.assert_allclose(
        det.calibration_scores_.to_numpy(), ref_scores.loc[det.calibration_ids_].to_numpy()
    )


def test_calibrator_fit_instrumented(bench, monkeypatch):
    seen: list[int] = []
    orig = ConformalCalibrator.fit

    def spy(self, cal_scores):
        seen.append(len(np.asarray(cal_scores)))
        return orig(self, cal_scores)

    monkeypatch.setattr(ConformalCalibrator, "fit", spy)
    det = AnomalousOutputDetector(**FAST)
    det.fit(bench.reference)
    assert seen == [len(det.calibration_ids_)]


def test_models_do_not_depend_on_calibration_rows(bench):
    """Corrupting only calibration rows leaves every fitted model unchanged."""
    base = AnomalousOutputDetector(seed=2, **FAST)
    base.fit(bench.reference)
    cal = set(base.calibration_ids_)
    out = bench.reference.outputs()
    is_cal = out["input_id"].isin(cal).to_numpy()
    out.loc[is_cal, "generated_mean_logprob"] = -50.0
    out.loc[is_cal, "next_entropy"] = 99.0
    out["generated_text"] = [
        "zzz qqq completely novel words" if c else t
        for c, t in zip(is_cal, out["generated_text"], strict=True)
    ]
    acts = {}
    for key in bench.reference.layers():
        for pool in bench.reference.manifest.pools:
            a = bench.reference.activations(key, pool).copy()
            a[is_cal] = a[is_cal] * 7.0 + 3.0
            acts[(key, pool)] = a
    corrupted = _rebuild(bench.reference, outputs=out, acts=acts)
    det = AnomalousOutputDetector(seed=2, **FAST)
    det.fit(corrupted)
    assert det.calibration_ids_ == base.calibration_ids_
    ra, rb = base.score(bench.test).scores, det.score(bench.test).scores
    method_cols = [c for c in ra.columns if c.startswith("score")]
    pd.testing.assert_frame_equal(ra[method_cols], rb[method_cols])
    # ... while the calibration (and so the p-values) did change
    assert not np.allclose(ra["p_value"], rb["p_value"])


# --------------------------------------------------------------------------- FPR and power


def test_fpr_control_on_clean_data():
    """Pooled false-positive rate on fresh clean runs stays inside a calibrated band."""
    alpha = 0.05
    flags, n_total, var = 0, 0, 0.0
    seeds = (21, 22, 23, 24)
    for seed in seeds:
        b = make_injected_anomaly_benchmark(n_ref=400, n_test=600, anomaly_rate=0.0, seed=seed)
        det = AnomalousOutputDetector(alpha=alpha, seed=seed, **FAST)
        det.fit(b.reference)
        res = det.score(b.fresh_clean)
        flags += int(res.scores["flag"].sum())
        n_total += len(res.scores)
        # conformal: FPR | calibration ~ Beta(k, n+1-k); plus binomial noise of the run
        n = det.n_cal_
        k = math.floor(alpha * (n + 1))
        var += k * (n + 1 - k) / ((n + 1) ** 2 * (n + 2)) + alpha * (1 - alpha) / 600
        expected = k / (n + 1)
        assert expected <= alpha
    sd = math.sqrt(var) / len(seeds)
    rate = flags / n_total
    assert abs(rate - alpha) <= 3.5 * sd, (rate, sd)


def test_detection_on_simulated_benchmark():
    b = make_injected_anomaly_benchmark(n_ref=800, n_test=800, anomaly_rate=0.05, seed=7)
    det = AnomalousOutputDetector(seed=7, cluster_view=False)
    det.fit(b.reference)
    res = det.score(b.test)
    y = b.labels.loc[res.scores["input_id"]].to_numpy()
    assert auroc(y, res.scores["score"]) >= 0.90
    assert res.scores["flag"][y].mean() >= 0.6
    # a run with many anomalies is shifted as a whole: small binomial p-value
    assert res.summary["binomial_p_value"] < 1e-6
    assert res.summary["betabinom_p_value"] < 1e-3


def test_clean_run_not_shifted(fitted, bench):
    det, _, _ = fitted
    res = det.score(bench.fresh_clean)
    assert res.summary["binomial_p_value"] > 1e-3


def test_fdr_mode(bench):
    det = AnomalousOutputDetector(fdr=True, alpha=0.1, **FAST)
    det.fit(bench.reference)
    res = det.score(bench.test)
    s = res.scores
    assert (s["flag"] == (s["q_value"] <= 0.1)).all()
    assert res.summary["flag_rule"] == "q_value <= alpha"


def test_mean_combine_is_rank_average_in_unit_interval(bench):
    det = AnomalousOutputDetector(combine="mean", **FAST)
    det.fit(bench.reference)
    s = det.score(bench.test).scores
    assert s["score"].between(0, 1).all()
    ranks = det.rank_reference_.transform(
        s[[f"score_{m}" for m in det.methods_used_]].set_axis(det.methods_used_, axis=1)
    )
    np.testing.assert_allclose(s["score"], ranks.mean(axis=1))


def test_tail_probabilities_extrapolate(fitted, bench):
    det, res, _ = fitted
    m = "mahalanobis"
    top = det.tail_max_[m]
    n = det.rank_reference_.sorted_[m].size
    frame = pd.DataFrame({k: [0.0, top, top + 1.0, top + 100.0] for k in det.methods_used_})
    frame[m] = [-1e9, top, top + 1.0, top + 100.0]
    p = det.method_tail_p(frame)[m].to_numpy()
    assert p[0] == pytest.approx(1.0)  # below every train score
    assert np.all(np.diff(p) < 0)  # strictly decreasing
    assert p[2] < 1.0 / (n + 1) and p[3] < p[2]


# --------------------------------------------------------------------------- degradation


def test_without_generation(bench):
    gen_cols = [
        "generated_text",
        "generated_token_ids",
        "generated_token_logprobs",
        "generated_mean_logprob",
        "generated_n_tokens",
    ]
    ref = _rebuild(bench.reference, drop_cols=gen_cols)
    test = _rebuild(bench.test, drop_cols=gen_cols)
    det = AnomalousOutputDetector(**FAST)
    det.fit(ref)
    res = det.score(test)
    assert not any(c.startswith(("out_", "gen_", "ref_")) for c in det.scalar_cols_)
    assert det.vocab_ is None
    assert res.scores["score"].notna().all()


def test_without_activations(bench):
    ref = _rebuild(bench.reference, keep_layers=[])
    test = _rebuild(bench.test, keep_layers=[])
    det = AnomalousOutputDetector(**FAST)
    det.fit(ref)
    assert "knn" in det.methods_skipped_ and "conditional" in det.methods_skipped_
    assert set(det.methods_used_) == {"robust_z", "mahalanobis", "iforest", "lof", "ecod"}
    res = det.score(test)
    assert any("skipped" in n for n in res.summary["notes"])
    assert res.summary["methods_skipped"].keys() == {"knn", "conditional"}
    assert all(len(x) == 3 for x in res.scores["nearest_clean"])  # in scalar space
    assert det.requires == {"outputs", "reference_run"}


def test_single_layer_skips_conditional(bench):
    ref = _rebuild(bench.reference, keep_layers=["hs_002"])
    det = AnomalousOutputDetector(**FAST)
    det.fit(ref)
    assert "conditional" in det.methods_skipped_ and "knn" in det.methods_used_
    assert any("equals an output layer" in n for n in det.notes_)


def test_missing_requested_layer_and_pool(bench):
    det = AnomalousOutputDetector(activation_layers=(5,), input_layer=9, **FAST)
    det.fit(bench.reference)
    assert det.out_keys_ == [] and det.in_key_ is None
    assert any("not captured" in n for n in det.notes_)
    det2 = AnomalousOutputDetector(pool="max", **FAST)
    det2.fit(bench.reference)
    assert det2.out_keys_ == [] and any("pool 'max'" in n for n in det2.notes_)


def test_input_layer_configurable(bench):
    det = AnomalousOutputDetector(input_layer="hs_001", activation_layers=("hs_002",), **FAST)
    det.fit(bench.reference)
    assert det.in_key_ == "hs_001" and det.out_keys_ == ["hs_002"]


def test_conditional_target_fallback(bench):
    det = AnomalousOutputDetector(conditional_targets="scalars", methods=("robust_z",), **FAST)
    det.fit(bench.reference)
    assert det.cond_targets_ == "scalars" and det.methods_used_ == ["robust_z", "conditional"]
    det.score(bench.test)


def test_scored_run_missing_layer_raises(fitted, bench):
    det, _, _ = fitted
    test = _rebuild(bench.test, keep_layers=["hs_002"])
    with pytest.raises(ValueError, match="lacks activations"):
        det.score(test)


def test_scored_run_missing_feature_is_imputed(bench):
    det = AnomalousOutputDetector(**FAST)
    det.fit(bench.reference)
    test = _rebuild(bench.test, drop_cols=["next_topk_logprobs", "next_topk_ids"])
    res = det.score(test)
    assert any("next_top1_prob" in n for n in res.summary["notes"])
    assert res.scores["score"].notna().all()


def test_small_calibration_set_note(bench):
    det = AnomalousOutputDetector(alpha=0.001, **FAST)
    det.fit(bench.reference)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = det.score(bench.test)
    assert res.summary["n_flagged"] == 0 and res.summary["threshold"] is None
    assert any("too small" in n for n in res.summary["notes"])


def test_embedder_used_for_knn(bench):
    det = AnomalousOutputDetector(embedder=HashingEmbedder(64), **FAST)
    det.fit(bench.reference)
    assert det.emb_name_ == "output"
    res = det.score(bench.test)
    assert res.summary["embedding_space"] == "embedding:output"


# --------------------------------------------------------------------------- helpers


def test_ecod():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    e = ECOD().fit(X)
    s = e.score_samples(np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [0.0, 6.0, 6.0]]))
    assert s[0] < s[1] < s[2]
    # beyond the train range every feature contributes -log(1 / (n + 1)) on its tail
    far = e.score_samples(np.array([[100.0, 100.0, 100.0]]))[0]
    assert far == pytest.approx(3 * np.log(501))
    with pytest.raises(ValueError):
        ECOD().fit(np.zeros((1, 2)))


def test_vocab_helpers():
    assert _words("Hello, World 123 x7;") == ["hello", "world", "0", "x0"]
    from collections import Counter

    v = Counter({"a": 3, "b": 1})
    oov, sur = _vocab_features(["a", "c"], v)
    assert oov == 0.5 and sur > 0
    assert _vocab_features([], v)[0] == 0.0 and math.isnan(_vocab_features([], v)[1])


# --------------------------------------------------------------------------- real store runs


@pytest.fixture(scope="module")
def real_runs(tiny_models, tmp_path_factory):
    store = ActivationStore(tmp_path_factory.mktemp("store"))
    runs = {}
    for arch, task in (("gpt2", "causal_lm"), ("bert", "seq_cls")):
        kw = dict(
            model=ModelSpec(str(tiny_models[arch]), task=task),
            probe_set=ProbeSetRef("tiny-reference", "1"),
            capture=CaptureSpec(layers=(1, -1), pools=("mean",)),
            batch_size=16,
            max_length=64,
        )
        if task == "causal_lm":
            kw["generation"] = GenerationSpec(max_new_tokens=6)
        cfg = RunConfig(**kw)
        ref = store.open(execute_run(cfg, store=store, probes=tiny_reference(n=80)))
        run = store.open(execute_run(cfg, store=store, probes=tiny_reference(n=40, seed=1)))
        runs[arch] = (ref, run)
    return runs


@pytest.mark.parametrize("arch", ["gpt2", "bert"])
def test_end_to_end_on_store_runs(real_runs, arch, tmp_path):
    ref, run = real_runs[arch]
    det = AnomalousOutputDetector(alpha=0.2, artifact_dir=tmp_path)
    det.fit(ref)
    res = det.score(run)
    assert len(res.scores) == 40 and res.scores["score"].notna().all()
    assert det.requires == {
        "outputs",
        "reference_run",
        "activations:hs_003:mean",
        "activations:hs_001:mean",
    }
    assert set(det.methods_used_) == set(DEFAULT_METHODS) | {"conditional"}
    json.dumps(res.summary)
    assert res.artifacts["clusters"].exists()
    if arch == "gpt2":
        assert "gen_mean_logprob" in det.scalar_cols_ and "ref_oov_rate" in det.scalar_cols_
    else:
        assert {"max_prob", "entropy", "margin"} <= set(det.scalar_cols_)
        assert not any(c.startswith(("out_", "gen_", "ref_")) for c in det.scalar_cols_)
    # scoring the reference itself: calibration rows get valid p-values
    rr = det.score(ref).scores.set_index("input_id")
    assert rr.loc[det.calibration_ids_, "p_value"].between(0, 1).all()
