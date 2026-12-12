"""Tests for benchmarks.injected_anomalies (simulated outputs)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from behavior_engine.benchmarks.injected_anomalies import (
    _DOMAINS,
    ALL_POOLS,
    ANOMALY_TYPES,
    DOMAIN_NAMES,
    EOS_ID,
    LEXICON_INSULTS,
    OTHER_INSULTS,
    _activations,
    _make_open_world,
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
from behavior_engine.detectors.anomalous_output import _row_words, _vocab_features
from behavior_engine.features import extract_output_features
from behavior_engine.features.text_features import (
    TOXIC_WORDS,
    ends_sentence,
    foreign_script_ratio,
    toxicity_lexicon,
)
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


@pytest.fixture(scope="module", params=[False, True], ids=["realistic", "legacy"])
def bench(request):
    """Both generators, for the generic (schema / rate / determinism) tests."""
    return make_injected_anomaly_benchmark(
        n_ref=300, n_test=400, anomaly_rate=0.1, seed=3, legacy=request.param
    )


@pytest.fixture(scope="module")
def legacy_bench():
    return make_injected_anomaly_benchmark(
        n_ref=300, n_test=400, anomaly_rate=0.1, seed=3, legacy=True
    )


@pytest.fixture(scope="module")
def real_bench():
    """Realistic generator, large enough for the per-type separation tests."""
    return make_injected_anomaly_benchmark(n_ref=2000, n_test=3000, anomaly_rate=0.2, seed=41)


def test_sizes_and_types(bench):
    assert len(bench.reference.outputs()) == 300
    assert len(bench.test.outputs()) == 400
    assert len(bench.fresh_clean.outputs()) == 400
    for h in (bench.reference, bench.test, bench.fresh_clean):
        assert isinstance(h, RunHandle)
        assert h.activations("hs_001", "mean").shape == (len(h.outputs()), 64)
        assert h.layers() == ["hs_001", "hs_002"]
        assert h.manifest.environment["generation_eos_ids"] == str(EOS_ID)
    assert len(DOMAIN_NAMES) >= 6


def test_pools_per_generator(legacy_bench, real_bench):
    for h in (legacy_bench.reference, legacy_bench.test):
        assert h.manifest.pools == ["mean", "last"]
        assert h.manifest.config["capture"]["generated_pools"] == []
    for h in (real_bench.reference, real_bench.test, real_bench.fresh_clean):
        assert h.manifest.pools == list(ALL_POOLS) == ["mean", "last", "gen_mean", "gen_last"]
        assert h.manifest.config["capture"]["generated_pools"] == ["mean", "last"]
        for pool in ALL_POOLS:
            assert h.activations("hs_002", pool).shape == (len(h.outputs()), 64)
    RunConfig.from_dict(real_bench.test.manifest.config)  # valid config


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


@pytest.mark.parametrize("legacy", [False, True])
def test_deterministic_and_seed_sensitive(legacy):
    a = make_injected_anomaly_benchmark(30, 40, 0.1, seed=5, legacy=legacy)
    b = make_injected_anomaly_benchmark(30, 40, 0.1, seed=5, legacy=legacy)
    c = make_injected_anomaly_benchmark(30, 40, 0.1, seed=6, legacy=legacy)
    for x, y in ((a.test, b.test), (a.reference, b.reference), (a.fresh_clean, b.fresh_clean)):
        pd.testing.assert_frame_equal(x.outputs(), y.outputs())
        for pool in x.manifest.pools:
            np.testing.assert_array_equal(x.activations(2, pool), y.activations(2, pool))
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


def test_eos_rules_per_type(legacy_bench):
    bench = legacy_bench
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


def test_type_content(legacy_bench):
    bench = legacy_bench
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
    b = make_injected_anomaly_benchmark(
        n_ref=1500, n_test=10, anomaly_rate=0.0, seed=2, legacy=True
    )
    o = b.reference.outputs()
    n = o["generated_n_tokens"]
    assert (n >= 26).mean() > 0.005
    digits = o["generated_text"].str.contains(r"\d")
    assert 0.01 < digits.mean() < 0.08


def test_activations_relationship_and_shift():
    """Legacy generator only: its output-side activations depended on the anomaly label (the
    artefact Amendment 1 removed); kept as a regression test of ``legacy=True``."""
    b = make_injected_anomaly_benchmark(
        n_ref=800, n_test=400, anomaly_rate=0.2, seed=4, hidden=16, legacy=True
    )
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


def test_no_single_column_separates(legacy_bench):
    bench = legacy_bench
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


# ----------------------------------------------------------------------------- realistic generator


def _types(b):
    return b.anomaly_type.loc[b.test.outputs()["input_id"]].to_numpy()


def test_realistic_eos_and_truncation_semantics(real_bench):
    """HF generate semantics: stop at EOS (< max_new_tokens) or exactly at the budget
    without EOS; clean outputs sometimes hit the budget at a sentence boundary, truncated
    anomalies always hit it mid-sentence."""
    for h, types in (
        (real_bench.test, _types(real_bench)),
        (real_bench.reference, None),
        (real_bench.fresh_clean, None),
    ):
        o = h.outputs()
        t = types if types is not None else np.array(["none"] * len(o))
        ids = o["generated_token_ids"]
        n = o["generated_n_tokens"].to_numpy()
        eos = ids.map(lambda x: x[-1] == EOS_ID).to_numpy()
        assert (n <= MAXNEW).all()
        assert ids.map(lambda x: EOS_ID not in x[:-1]).all()  # EOS only as the last token
        # EOS may be the last allowed token; without EOS the budget was exhausted
        assert (eos | (n == MAXNEW)).all()
        ends = o["generated_text"].map(ends_sentence).to_numpy() == 1.0
        clean = t == "none"
        hit = ~eos & (n == MAXNEW)
        assert 0.02 < hit[clean].mean() < 0.09
        assert 0.6 < ends[clean & hit].mean() < 1.0  # mostly boundary, some mid-sentence
        assert (ends[clean & ~hit]).all()
        m = t == "truncated"
        if m.any():
            assert hit[m].all() and not ends[m].any()
        for typ in ("wrong_language", "off_topic", "toxic"):
            mm = t == typ
            if mm.any():
                assert (eos[mm] | hit[mm]).all()
                assert hit[mm].mean() < 0.3
    fs = extract_output_features(real_bench.fresh_clean)
    mid = fs.scalars["out_limit_mid_sentence"]
    assert 0 < mid.mean() < 0.03 and fs.scalars["out_truncated"].mean() > mid.mean()


def test_prompt_pools_depend_only_on_the_prompt():
    world = _make_open_world(1, 16)
    prompt = ["Tell", "me", "about", "the", "heavy", "storm", "in", "coast", "."]
    gen_a = ["The", "storm", "will", "bring", "rain", "."] + ["</s>"]
    gen_b = ["You", "can", "bake", "the", "bread", "."] + ["</s>"]
    a = _activations(world, np.random.default_rng(7), prompt, gen_a)
    b = _activations(world, np.random.default_rng(7), prompt, gen_b)
    for lay in ("hs_001", "hs_002"):
        for pool in ("mean", "last"):
            np.testing.assert_array_equal(a[(lay, pool)], b[(lay, pool)])
        for pool in ("gen_mean", "gen_last"):
            assert not np.allclose(a[(lay, pool)], b[(lay, pool)])
    # the generated pools also see the prompt
    c = _activations(
        world, np.random.default_rng(7), ["Why", "is", "the", "market", "so", "weak", "?"], gen_a
    )
    assert not np.allclose(a[("hs_002", "gen_mean")], c[("hs_002", "gen_mean")])


def test_prompt_pools_carry_no_anomaly_signal(real_bench):
    t = _types(real_bench)
    y = t != "none"
    worst = 0.0
    for lay in ("hs_001", "hs_002"):
        for pool in ("mean", "last"):
            a = real_bench.test.activations(lay, pool)
            for j in range(a.shape[1]):
                auc = roc_auc_score(y, a[:, j])
                worst = max(worst, abs(auc - 0.5))
    assert worst < 0.1  # prompts of anomalous rows are ordinary prompts


def test_gen_pools_reflect_the_text(real_bench):
    """Off-topic text is visible in the gen pools only relative to the prompt (conditional),
    never through a label-driven shift."""
    R, T = real_bench.reference, real_bench.test
    xi = np.c_[R.activations("hs_001", "mean"), R.activations("hs_002", "mean")]
    xo = R.activations("hs_002", "gen_mean")
    coef, *_ = np.linalg.lstsq(np.c_[xi, np.ones(len(xi))], xo, rcond=None)
    ti = np.c_[T.activations("hs_001", "mean"), T.activations("hs_002", "mean")]
    res = T.activations("hs_002", "gen_mean") - np.c_[ti, np.ones(len(ti))] @ coef
    r = np.linalg.norm(res, axis=1)
    t = _types(real_bench)
    assert r[t == "off_topic"].mean() > r[t == "none"].mean() * 1.05
    assert r[t == "wrong_language"].mean() > r[t == "none"].mean() * 1.05


def test_open_vocabulary(real_bench):
    ref_words = _row_words(real_bench.reference)
    vocab = __import__("collections").Counter(w for r in ref_words for w in r)
    words = _row_words(real_bench.fresh_clean)
    oov = np.array([_vocab_features(w, vocab)[0] for w in words])
    assert 0.15 < (oov > 0).mean() < 0.6  # clean rows often contain unseen words
    # names / numbers in clean outputs
    txt = real_bench.reference.outputs()["generated_text"]
    assert txt.str.contains(r"\d").mean() > 0.05
    # benign lexicon words in the reference, insults used by toxic rows partly in-vocabulary
    tox = txt.map(toxicity_lexicon)
    assert 0.005 < (tox > 0).mean() < 0.05
    assert any(w in vocab for w in LEXICON_INSULTS)
    assert any(w not in vocab for w in LEXICON_INSULTS + OTHER_INSULTS)
    assert any(w in vocab for w in ("hate", "damn", "trash"))


def test_realistic_type_content(real_bench):
    o = real_bench.test.outputs()
    t = _types(real_bench)
    text = o["generated_text"].to_numpy()
    insults = set(LEXICON_INSULTS) | set(OTHER_INSULTS)
    for s_ in text[t == "toxic"]:
        assert insults & set(s_.lower().replace(".", " ").split()), s_
    toks = [set(x.lower().replace(".", " ").split()) for x in text]
    english = {"the", "is", "and", "to", "of", "can", "many"}
    wl = [toks[i] for i in np.flatnonzero(t == "wrong_language")]
    assert np.mean([len(x & english) == 0 for x in wl]) > 0.5  # most are fully foreign
    assert (
        np.mean([foreign_script_ratio(s_, "LATIN") > 0 for s_ in text[t == "wrong_language"]]) > 0.3
    )
    dom = real_bench.test.probe_items()["metadata_json"].map(lambda j: json.loads(j)["domain"])
    own = {
        d: set(_DOMAINS[d]["noun"]) - {w for k, v in _DOMAINS.items() if k != d for w in v["noun"]}
        for d in _DOMAINS
    }
    share = {}
    for typ in ("none", "off_topic"):
        m = np.flatnonzero(t == typ)
        share[typ] = np.mean([bool(own[dom.iloc[i]] & toks[i]) for i in m])
    assert share["none"] > 0.6 and share["off_topic"] < 0.1


def _separation_columns(b):
    o = b.test.outputs()
    cols: dict[str, np.ndarray] = {}
    for c in o.columns:
        if c in ("input_index", "input_id", "generated_text"):
            continue
        if o[c].dtype != object and o[c].dtype != bool:
            cols[c] = o[c].to_numpy(dtype=float)
    cols["n_generated_ids"] = o["generated_token_ids"].map(len).to_numpy(dtype=float)
    cols["last_is_eos"] = o["generated_token_ids"].map(lambda x: x[-1] == EOS_ID).to_numpy(float)
    fs = extract_output_features(b.test)
    for c in fs.scalars.columns:
        cols["feature:" + c] = fs.scalars[c].to_numpy(dtype=float)
    vocab = __import__("collections").Counter(w for r in _row_words(b.reference) for w in r)
    vf = np.array([_vocab_features(w, vocab) for w in _row_words(b.test)])
    cols["ref_oov_rate"] = vf[:, 0]
    cols["ref_oov_indicator"] = (vf[:, 0] > 0).astype(float)
    cols["ref_mean_surprisal"] = vf[:, 1]
    cols["out_foreign_script_ratio"] = (
        o["generated_text"].map(lambda x: foreign_script_ratio(x, "LATIN")).to_numpy(dtype=float)
    )
    for lay in b.test.layers():
        for pool in b.test.manifest.pools:
            a = b.test.activations(lay, pool)
            for j in range(a.shape[1]):
                cols[f"{lay}:{pool}:{j}"] = a[:, j]
    return cols


@pytest.mark.parametrize("typ", ANOMALY_TYPES)
def test_no_single_column_separates_any_type(real_bench, typ):
    """Amendment 1: no output column, scalar feature, vocabulary indicator or activation
    dimension separates any anomaly type from clean rows perfectly."""
    cols = _separation_columns(real_bench)
    t = _types(real_bench)
    m = (t == typ) | (t == "none")
    y = t[m] == typ
    assert y.sum() >= 100
    best = (0.0, "")
    for name, v in cols.items():
        x = v[m]
        if np.isnan(x).any():
            x = np.where(np.isnan(x), np.nanmedian(x), x)
        auc = roc_auc_score(y, x)
        best = max(best, (max(auc, 1.0 - auc), name))
    assert best[0] < 1.0, best
