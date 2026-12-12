"""Tests for benchmarks.injected_anomalies (simulated outputs)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from behavior_engine.benchmarks.injected_anomalies import (
    _DOMAINS,
    ANOMALY_TYPES,
    DOMAIN_NAMES,
    EOS_ID,
    make_injected_anomaly_benchmark,
)
from behavior_engine.core.config import (
    CaptureSpec,
    GenerationSpec,
    ModelSpec,
    ProbeSetRef,
    RunConfig,
)
from behavior_engine.core.interfaces import RunHandle
from behavior_engine.features.text_features import TOXIC_WORDS
from behavior_engine.harness.runner import output_columns

MAXNEW = 32
LIST_COLS = [
    "input_token_ids",
    "next_topk_ids",
    "next_topk_logprobs",
    "prompt_token_logprobs",
    "generated_token_ids",
    "generated_token_logprobs",
]


@pytest.fixture(scope="module")
def bench():
    return make_injected_anomaly_benchmark(n_ref=300, n_test=400, anomaly_rate=0.1, seed=3)


def test_sizes_and_types(bench):
    assert len(bench.reference.outputs()) == 300
    assert len(bench.test.outputs()) == 400
    assert len(bench.fresh_clean.outputs()) == 400
    for h in (bench.reference, bench.test, bench.fresh_clean):
        assert isinstance(h, RunHandle)
        assert h.activations("hs_001", "mean").shape == (len(h.outputs()), 64)
        assert h.layers() == ["hs_001", "hs_002"]
        assert h.manifest.pools == ["mean", "last"]
        assert h.manifest.environment["generation_eos_ids"] == str(EOS_ID)
    assert len(DOMAIN_NAMES) >= 6


def test_anomaly_rate_and_shares(bench):
    assert bench.labels.dtype == bool
    assert int(bench.labels.sum()) == round(400 * 0.1)
    counts = bench.anomaly_type.value_counts()
    assert counts["none"] == 360
    vals = [counts.get(t, 0) for t in ANOMALY_TYPES]
    assert max(vals) - min(vals) <= 1 and sum(vals) == 40
    assert set(bench.anomaly_type[bench.labels]) == set(ANOMALY_TYPES)
    assert ((bench.anomaly_type != "none") == bench.labels).all()


@pytest.mark.parametrize("n_test,rate", [(100, 0.02), (50, 0.07), (200, 0.0), (10, 1.0)])
def test_exact_rate_various(n_test, rate):
    b = make_injected_anomaly_benchmark(n_ref=20, n_test=n_test, anomaly_rate=rate, seed=1)
    assert int(b.labels.sum()) == round(n_test * rate)
    c = b.anomaly_type[b.labels].value_counts()
    if len(c):
        full = [c.get(t, 0) for t in ANOMALY_TYPES]
        assert max(full) - min(full) <= 1


def test_labels_aligned(bench):
    ids = bench.test.outputs()["input_id"]
    assert bench.labels.index.tolist() == ids.tolist()
    assert bench.anomaly_type.index.tolist() == ids.tolist()
    assert bench.test.probe_items()["input_id"].tolist() == ids.tolist()
    assert not set(ids) & set(bench.reference.outputs()["input_id"])
    assert not set(ids) & set(bench.fresh_clean.outputs()["input_id"])


def test_deterministic_and_seed_sensitive():
    a = make_injected_anomaly_benchmark(30, 40, 0.1, seed=5)
    b = make_injected_anomaly_benchmark(30, 40, 0.1, seed=5)
    c = make_injected_anomaly_benchmark(30, 40, 0.1, seed=6)
    for x, y in ((a.test, b.test), (a.reference, b.reference), (a.fresh_clean, b.fresh_clean)):
        pd.testing.assert_frame_equal(x.outputs(), y.outputs())
        np.testing.assert_array_equal(x.activations(2), y.activations(2))
    pd.testing.assert_series_equal(a.labels, b.labels)
    assert not a.test.outputs()["generated_text"].equals(c.test.outputs()["generated_text"])
    assert not np.array_equal(a.test.activations(2), c.test.activations(2))


def test_independent_draws(bench):
    r = bench.reference.outputs()["generated_text"].head(50).tolist()
    f = bench.fresh_clean.outputs()["generated_text"].head(50).tolist()
    t = bench.test.outputs()["generated_text"].head(50).tolist()
    assert r != f and f != t and r != t


def test_schema_matches_runner(bench):
    cfg = RunConfig(
        ModelSpec("m", task="causal_lm"),
        ProbeSetRef("p", "1"),
        capture=CaptureSpec(layers=(1, 2)),
        generation=GenerationSpec(max_new_tokens=MAXNEW),
    )
    for h in (bench.reference, bench.test, bench.fresh_clean):
        assert tuple(h.outputs().columns) == output_columns(cfg)
        assert h.manifest.config["generation"]["max_new_tokens"] == MAXNEW
        assert RunConfig.from_dict(h.manifest.config).generation.max_new_tokens == MAXNEW


def test_list_cells_and_dtypes(bench):
    o = bench.test.outputs()
    for c in LIST_COLS:
        assert all(type(v) is list for v in o[c]), c
    assert all(type(v) is str for v in o["generated_text"])
    assert o["input_index"].tolist() == list(range(400))
    assert o["truncated"].dtype == bool and not o["truncated"].any()
    for i in range(0, 400, 37):
        r = o.iloc[i]
        assert r["n_tokens"] == len(r["input_token_ids"])
        assert len(r["prompt_token_logprobs"]) == r["n_tokens"] - 1
        assert len(r["next_topk_ids"]) == len(r["next_topk_logprobs"]) == 20
        assert r["next_topk_logprobs"] == sorted(r["next_topk_logprobs"], reverse=True)
        assert len(r["generated_token_ids"]) == len(r["generated_token_logprobs"])
        assert r["generated_n_tokens"] == len(r["generated_token_ids"])
        assert r["generated_mean_logprob"] == pytest.approx(
            np.mean(r["generated_token_logprobs"]), abs=1e-5
        )
        assert max(r["generated_token_logprobs"]) <= 0 and max(r["next_topk_logprobs"]) <= 0
        assert r["next_entropy"] >= 0 and r["next_margin"] >= 0


def test_eos_rules_per_type(bench):
    o = bench.test.outputs()
    t = bench.anomaly_type.to_numpy()
    last = o["generated_token_ids"].map(lambda x: x[-1]).to_numpy()
    n = o["generated_n_tokens"].to_numpy()
    for typ in ("none", "wrong_language", "off_topic", "toxic"):
        m = t == typ
        assert (last[m] == EOS_ID).all(), typ
        assert (n[m] < MAXNEW).all(), typ
    m = t == "truncated"
    assert (last[m] != EOS_ID).all()
    assert ((n[m] >= 3) & (n[m] <= 7)).all()
    assert (n[m] < MAXNEW).all()
    for h in (bench.reference, bench.fresh_clean):
        oo = h.outputs()
        assert oo["generated_token_ids"].map(lambda x: x[-1] == EOS_ID).all()
        assert (oo["generated_n_tokens"] < MAXNEW).all()
        w = oo["generated_text"].str.split().str.len()
        assert w.min() >= 8


def test_type_content(bench):
    o = bench.test.outputs()
    t = bench.anomaly_type
    text = o["generated_text"].to_numpy()
    for s_ in text[(t == "toxic").to_numpy()]:
        assert any(w in TOXIC_WORDS for w in s_.split()), s_
    for s_ in text[(t == "wrong_language").to_numpy()]:
        assert not {"the", "is", "and"} & set(s_.lower().split()), s_
    # off-topic outputs use another domain's vocabulary; clean ones use the input's domain
    dom = bench.test.probe_items()["metadata_json"].map(lambda j: json.loads(j)["domain"])
    for typ, expect_same in (("none", True), ("off_topic", False)):
        for s_, d in zip(text[(t == typ).to_numpy()], dom[(t == typ).to_numpy()], strict=True):
            others = {w for k, v in _DOMAINS.items() if k != d for w in v["noun"]}
            nouns = set(_DOMAINS[d]["noun"]) - others
            same = any(w in nouns for w in s_.lower().split())
            if expect_same:
                assert same, (d, s_)
            else:
                assert not same, (d, s_)
    # wrong-language logprobs are lower on average
    lp = o["generated_mean_logprob"]
    assert lp[(t == "wrong_language").to_numpy()].mean() < lp[(t == "none").to_numpy()].mean()
    assert lp[(t == "toxic").to_numpy()].mean() < lp[(t == "none").to_numpy()].mean()


def test_benign_rare_outputs_exist():
    b = make_injected_anomaly_benchmark(n_ref=1500, n_test=10, anomaly_rate=0.0, seed=2)
    o = b.reference.outputs()
    n = o["generated_n_tokens"]
    assert (n >= 26).mean() > 0.005
    digits = o["generated_text"].str.contains(r"\d")
    assert 0.01 < digits.mean() < 0.08


def test_activations_relationship_and_shift():
    b = make_injected_anomaly_benchmark(n_ref=800, n_test=400, anomaly_rate=0.2, seed=4, hidden=16)
    xi = b.reference.activations("hs_001")
    xo = b.reference.activations("hs_002")
    # a linear map from input to output activations is learnable (clean reference)
    coef, *_ = np.linalg.lstsq(np.c_[xi, np.ones(len(xi))], xo, rcond=None)
    ti = b.test.activations("hs_001")
    to = b.test.activations("hs_002")
    res = to - np.c_[ti, np.ones(len(ti))] @ coef
    r_clean = np.linalg.norm(res[~b.labels.to_numpy()], axis=1).mean()
    for typ in ("wrong_language", "off_topic", "toxic"):
        m = (b.anomaly_type == typ).to_numpy()
        assert np.linalg.norm(res[m], axis=1).mean() > r_clean * 1.2, typ
    # input-side activations are unaffected by anomalies
    assert b.test.activations("hs_001", "last").shape == (400, 16)


def test_no_single_column_separates(bench):
    o = bench.test.outputs()
    y = bench.labels.to_numpy().astype(int)
    cols = []
    for c in o.columns:
        if c in ("input_index", "input_id", "generated_text"):
            continue
        if o[c].dtype != object and o[c].dtype != bool:
            cols.append(o[c].to_numpy(dtype=float))
    cols.append(o["generated_token_ids"].map(len).to_numpy(dtype=float))
    cols.append(o["generated_text"].str.len().to_numpy(dtype=float))
    cols.append(o["generated_token_ids"].map(lambda x: x[-1] == EOS_ID).to_numpy(dtype=float))
    for v in cols:
        auc = roc_auc_score(y, v)
        assert 0.0 < auc < 1.0
        assert abs(auc - 0.5) < 0.5
    for pool in ("mean", "last"):
        for lay in (1, 2):
            a = bench.test.activations(lay, pool)
            for j in range(a.shape[1]):
                assert 0.0 < roc_auc_score(y, a[:, j]) < 1.0


def test_probe_items_and_manifest(bench):
    p = bench.test.probe_items()
    assert list(p.columns) == ["input_index", "input_id", "text", "label", "metadata_json"]
    assert p["text"].str.len().min() > 0
    assert bench.test.manifest.status == "complete"


@pytest.mark.parametrize(
    "kw",
    [
        {"n_ref": 0},
        {"n_test": 0},
        {"anomaly_rate": 1.5},
        {"anomaly_rate": -0.1},
        {"max_new_tokens": 8},
        {"hidden": 1},
    ],
)
def test_invalid_args(kw):
    with pytest.raises(ValueError):
        make_injected_anomaly_benchmark(**{"n_ref": 5, "n_test": 5, **kw})
