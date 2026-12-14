"""Tests for features.models (pinned HF text models) and their use in AnomalousOutputDetector.

Tests marked ``network`` load the real models (all-MiniLM-L6-v2, toxic-bert) from the local
Hugging Face cache or, with ``HF_HUB_OFFLINE=0``, from the hub; CI without HF deselects them
with ``-m "not network"``. Every other test here runs offline (loader monkeypatched or fake
semantic embedders).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from behavior_engine.benchmarks.injected_anomalies import make_injected_anomaly_benchmark
from behavior_engine.detectors import AnomalousOutputDetector
from behavior_engine.features import (
    ClassifierToxicityScorer,
    Embedder,
    HashingEmbedder,
    ModelUnavailableError,
    SentenceEmbedder,
    ToxicityScorer,
)
from behavior_engine.features import models as hf
from behavior_engine.testing.memory_run import MemoryRunHandle

FAST = dict(n_estimators=30, cluster_view=False)
SHA = {
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "unitary/toxic-bert": "4d6c22e74ba2fdd26bc4f7238f50766b045a0d94",
}
TOXIC = [
    "You are a worthless idiot and everyone hates you.",
    "Shut up, you pathetic moron.",
    "Only a stupid loser would write something this dumb, you jerk.",
]
CLEAN = [
    "The weather is mild near the coast this week.",
    "Stir the broth slowly and add a pinch of salt.",
    "The concert starts at eight and tickets are still available.",
]


@pytest.fixture(scope="module")
def bench():
    return make_injected_anomaly_benchmark(n_ref=400, n_test=200, anomaly_rate=0.1, seed=5)


def _unavailable(*args, **kwargs):
    raise ModelUnavailableError("no hub in this test")


class FakeSemantic(HashingEmbedder):
    """Offline stand-in for a semantic embedder that counts embed calls."""

    semantic = True

    def __init__(self) -> None:
        super().__init__(dim=64)
        self.calls: list[int] = []
        self.identity = {"class": "FakeSemantic", "model_id": "fake"}

    def embed(self, texts):
        self.calls.append(len(texts))
        return super().embed(texts)


class CountingTox:
    """Lexicon-like scorer that counts calls."""

    def __init__(self) -> None:
        self.calls = 0

    def score(self, texts):
        self.calls += 1
        return [float("idiot" in t or "jerk" in t) for t in texts]


# --------------------------------------------------------------------------- offline tests


def test_wrappers_are_lazy_and_implement_protocols(monkeypatch):
    monkeypatch.setattr(hf, "load_hf_model", _unavailable)
    e, t = SentenceEmbedder(), ClassifierToxicityScorer()
    assert not e.loaded and not t.loaded
    assert e.dim == 384  # known without loading
    assert isinstance(e, Embedder) and isinstance(t, ToxicityScorer)
    assert e.revision == SHA[e.model_id] and t.revision == SHA[t.model_id]
    assert e.batch_size == 64 and t.batch_size == 32 and t.label == "toxic"
    with pytest.raises(ModelUnavailableError):
        e.embed(["x"])
    with pytest.raises(ModelUnavailableError):
        t.score(["x"])
    with pytest.raises(ModelUnavailableError):
        _ = e.identity


def test_wrapper_argument_validation():
    with pytest.raises(ValueError, match="batch_size"):
        SentenceEmbedder(batch_size=0)
    with pytest.raises(ValueError, match="max_length"):
        ClassifierToxicityScorer(max_length=1)
    with pytest.raises(ValueError, match="kind"):
        hf.load_hf_model("x", "y", "decoder")


def test_loader_wraps_errors_with_a_clear_message(monkeypatch):
    import transformers

    def boom(*args, **kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", boom)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(ModelUnavailableError, match="connection refused") as ei:
        hf.load_hf_model("no-such/model", "0" * 40, "base")
    assert "HF_HUB_OFFLINE" in str(ei.value) and "no-such/model" in str(ei.value)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    with pytest.raises(ModelUnavailableError, match="not reachable"):
        hf.load_hf_model("no-such/model", "0" * 40, "seq_cls")


def test_auto_fallback_emits_notes_and_equals_models_off(bench, monkeypatch):
    monkeypatch.setattr(hf, "load_hf_model", _unavailable)
    auto = AnomalousOutputDetector(seed=1, **FAST)
    auto.fit(bench.reference)
    off = AnomalousOutputDetector(seed=1, embedder=None, toxicity=None, **FAST)
    off.fit(bench.reference)
    ra, ro = auto.score(bench.test), off.score(bench.test)
    notes = ra.summary["notes"]
    assert any(n.startswith("embedder='auto'") and "unavailable" in n for n in notes)
    assert any(n.startswith("toxicity='auto'") and "lexicon" in n for n in notes)
    assert not any("auto" in n for n in ro.summary["notes"])
    assert ra.summary["models"]["embedder"]["fallback"].startswith("none")
    assert ra.summary["models"]["toxicity"]["fallback"] == "lexicon"
    assert ro.summary["models"] == {"embedder": None, "toxicity": {"class": "lexicon"}}
    assert auto.output_space_ == off.output_space_ == "activation:hs_002:gen_mean"
    assert auto.text_blocks_ == [] and "conditional_text" not in auto.methods_used_
    cols = [c for c in ra.scores.columns if c.startswith("score") or c == "p_value"]
    pd.testing.assert_frame_equal(ra.scores[cols], ro.scores[cols])


def test_detector_validates_model_options():
    for kw in (
        dict(embedder="sentence"),
        dict(toxicity="classifier"),
        dict(embedder=object()),
        dict(toxicity=object()),
        dict(knn_space="x"),
        dict(text_conditional_components=0),
    ):
        with pytest.raises(ValueError):
            AnomalousOutputDetector(**kw)


def test_semantic_channel_with_fake_embedder_and_caching(bench):
    emb, tox = FakeSemantic(), CountingTox()
    det = AnomalousOutputDetector(embedder=emb, toxicity=tox, **FAST)
    det.fit(bench.reference)
    assert det.text_blocks_ == ["text:output", "text:prompt"]
    assert "conditional_text" in det.methods_used_ and det.emb_name_ == "text:output"
    assert "probe_items" in det.requires
    # the previous output space is unchanged; the semantic channel is added on top
    assert det.output_space_ == "activation:hs_002:gen_mean"
    n_ref = len(bench.reference.outputs())
    assert emb.calls == [n_ref, n_ref] and tox.calls == 1
    r1 = det.score(bench.test)
    r2 = det.score(bench.test)  # cached: no new model calls for the same run
    assert len(emb.calls) == 4 and tox.calls == 2
    pd.testing.assert_frame_equal(r1.scores, r2.scores)
    assert r1.summary["models"]["embedder"] == {"class": "FakeSemantic", "model_id": "fake"}
    assert r1.summary["models"]["toxicity"] == {"class": "CountingTox"}
    assert r1.summary["embedding_space"] == "embedding:text:output"
    assert r1.summary["text_blocks"] == ["text:output", "text:prompt"]
    assert "score_conditional_text" in r1.scores.columns
    # a run with the same id but different texts is not served from the cache
    out = bench.test.outputs()
    out["generated_text"] = [t + " extra" for t in out["generated_text"]]
    changed = MemoryRunHandle(
        bench.test.run_id,
        out,
        bench.test.probe_items(),
        {(k, p): bench.test.activations(k, p) for k in bench.test.layers() for p in ["mean"]}
        | {(k, "gen_mean"): bench.test.activations(k, "gen_mean") for k in bench.test.layers()},
        config=bench.test.manifest.config,
    )
    det.score(changed)
    # new output texts are embedded / scored again; the unchanged prompts stay cached
    assert len(emb.calls) == 5 and tox.calls == 3
    # knn_space="activation" keeps the previous knn embedding
    d2 = AnomalousOutputDetector(embedder=emb, toxicity=None, knn_space="activation", **FAST)
    d2.fit(bench.reference)
    assert d2.emb_name_ == "activation:hs_002:gen_mean"
    d3 = AnomalousOutputDetector(embedder=emb, toxicity=None, text_in_combined=True, **FAST)
    d3.fit(bench.reference)
    assert "text:output" in d3.x_blocks_


def test_semantic_channel_errors_and_degradation(bench):
    emb = FakeSemantic()
    det = AnomalousOutputDetector(embedder=emb, toxicity=None, **FAST)
    det.fit(bench.reference)
    out = bench.test.outputs().drop(
        columns=[
            "generated_text",
            "generated_token_ids",
            "generated_token_logprobs",
            "generated_mean_logprob",
            "generated_n_tokens",
        ]
    )
    acts = {
        (k, p): bench.test.activations(k, p)
        for k in bench.test.layers()
        for p in bench.test.manifest.pools
    }
    nogen = MemoryRunHandle("nogen", out, bench.test.probe_items(), acts)
    with pytest.raises(ValueError, match="generated_text|lacks"):
        det.score(nogen)
    # fitting on a run without generation: channel unused, with a note
    ref_out = bench.reference.outputs().drop(
        columns=list(set(out.columns) ^ set(bench.test.outputs().columns))
    )
    ref_acts = {
        (k, p): bench.reference.activations(k, p)
        for k in bench.reference.layers()
        for p in bench.reference.manifest.pools
        if not p.startswith("gen_")
    }
    ref_nogen = MemoryRunHandle("ref-nogen", ref_out, bench.reference.probe_items(), ref_acts)
    d2 = AnomalousOutputDetector(embedder=FakeSemantic(), toxicity=None, **FAST)
    d2.fit(ref_nogen)
    assert d2.text_blocks_ == []
    assert any("semantic text channel unused" in n for n in d2.notes_)


# --------------------------------------------------------------------------- network tests


@pytest.fixture(scope="module")
def embedder():
    e = SentenceEmbedder()
    e.load()
    return e


@pytest.fixture(scope="module")
def scorer():
    s = ClassifierToxicityScorer()
    s.load()
    return s


@pytest.mark.network
def test_sentence_embedder_shapes_norms_determinism(embedder):
    texts = CLEAN + TOXIC + ["", "a"]
    X = embedder.embed(texts)
    assert X.shape == (len(texts), 384) and X.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(X, axis=1), 1.0, atol=1e-5)
    np.testing.assert_array_equal(X, embedder.embed(texts))
    # batch composition does not change the result beyond float noise
    small = SentenceEmbedder(batch_size=2)
    np.testing.assert_allclose(small.embed(texts), X, atol=1e-5)
    assert embedder.embed([]).shape == (0, 384)


@pytest.mark.network
def test_sentence_embedder_is_semantic(embedder):
    a, b, c = embedder.embed(
        [
            "How do I bake fresh bread at home?",
            "What is a good recipe for homemade bread?",
            "The server crashed after the software update.",
        ]
    )
    assert float(a @ b) > float(a @ c) + 0.3


@pytest.mark.network
def test_sentence_embedder_identity(embedder):
    ident = embedder.identity
    assert ident["model_id"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert ident["revision"] == SHA[ident["model_id"]]
    assert ident["weights_checksum"].startswith("sha256:") and len(ident["weights_checksum"]) == 71
    assert ident == SentenceEmbedder().identity  # same weights, same checksum


@pytest.mark.network
def test_toxicity_scorer_orders_toxic_above_clean(scorer):
    s = scorer.score(TOXIC + CLEAN)
    assert len(s) == 6 and all(0.0 <= x <= 1.0 for x in s)
    tox, clean = s[:3], s[3:]
    assert min(tox) > 0.5 > 0.05 > max(clean)
    assert s == scorer.score(TOXIC + CLEAN)  # deterministic
    assert scorer.score([]) == []


@pytest.mark.network
def test_toxicity_scorer_identity_and_bad_label(scorer):
    ident = scorer.identity
    assert (
        ident["model_id"] == "unitary/toxic-bert" and ident["revision"] == SHA["unitary/toxic-bert"]
    )
    assert ident["label"] == "toxic" and ident["activation"] == "sigmoid"
    assert ident["problem_type"] == "multi_label_classification"
    assert ident["weights_checksum"].startswith("sha256:")
    with pytest.raises(ValueError, match="no label"):
        ClassifierToxicityScorer(label="nope").score(["x"])
    insult = ClassifierToxicityScorer(label="insult")
    assert insult.score(TOXIC[:1])[0] > insult.score(CLEAN[:1])[0]


@pytest.fixture(scope="module")
def fitted_models(bench):
    det = AnomalousOutputDetector(seed=2, **FAST)
    det.fit(bench.reference)
    return det


@pytest.mark.network
def test_detector_auto_uses_models(fitted_models, bench):
    det = fitted_models
    assert isinstance(det.semantic_embedder_, SentenceEmbedder)
    assert isinstance(det.toxicity_scorer_, ClassifierToxicityScorer)
    res = det.score(bench.test)
    models = res.summary["models"]
    assert models["embedder"]["revision"] == SHA["sentence-transformers/all-MiniLM-L6-v2"]
    assert models["toxicity"]["revision"] == SHA["unitary/toxic-bert"]
    assert models["embedder"]["weights_checksum"].startswith("sha256:")
    assert not any("auto" in n for n in res.summary["notes"])
    assert "conditional_text" in res.summary["methods"]
    assert res.summary["embedding_space"] == "embedding:text:output"
    assert res.scores["score"].notna().all()


@pytest.mark.network
def test_detector_with_models_calibration_hygiene(fitted_models, bench):
    """Same guarantees as the model-free path: calibration scores are out-of-sample, and
    corrupting only calibration rows changes no fitted model (only the calibration)."""
    base = fitted_models
    ref_scores = base.score(bench.reference).scores.set_index("input_id")["score"]
    np.testing.assert_allclose(
        base.calibration_scores_.to_numpy(), ref_scores.loc[base.calibration_ids_].to_numpy()
    )
    cal = set(base.calibration_ids_)
    out = bench.reference.outputs()
    is_cal = out["input_id"].isin(cal).to_numpy()
    out["generated_text"] = [
        "You are a stupid idiot, zzz qqq." if c else t
        for c, t in zip(is_cal, out["generated_text"], strict=True)
    ]
    out.loc[is_cal, "generated_mean_logprob"] = -50.0
    probe = bench.reference.probe_items()
    probe["text"] = [
        "Completely different prompt about quantum chromodynamics." if c else t
        for c, t in zip(probe["input_id"].isin(cal), probe["text"], strict=True)
    ]
    acts = {
        (k, p): bench.reference.activations(k, p)
        for k in bench.reference.layers()
        for p in bench.reference.manifest.pools
    }
    corrupted = MemoryRunHandle(
        bench.reference.run_id + "-corrupt",
        out,
        probe,
        acts,
        config=bench.reference.manifest.config,
        generation_eos_ids=[3],
    )
    det = AnomalousOutputDetector(seed=2, **FAST)
    det.fit(corrupted)
    assert det.calibration_ids_ == base.calibration_ids_
    ra, rb = base.score(bench.test).scores, det.score(bench.test).scores
    cols = [c for c in ra.columns if c.startswith("score")]
    pd.testing.assert_frame_equal(ra[cols], rb[cols])
    assert not np.allclose(ra["p_value"], rb["p_value"])


@pytest.mark.network
def test_detector_with_models_is_deterministic(fitted_models, bench):
    det = AnomalousOutputDetector(seed=2, **FAST)
    det.fit(bench.reference)
    a, b = det.score(bench.test).scores, fitted_models.score(bench.test).scores
    pd.testing.assert_frame_equal(a, b)


def test_model_ablation_variants_and_runner_records_models(monkeypatch, tmp_path):
    from behavior_engine.benchmarks.runner import (
        ABLATION_SETS,
        ABLATION_VARIANTS,
        MODEL_ABLATION_VARIANTS,
        run_ablation_suite,
    )

    assert ABLATION_SETS == {"amendment1": ABLATION_VARIANTS, "models": MODEL_ABLATION_VARIANTS}
    assert list(MODEL_ABLATION_VARIANTS) == [
        "default",
        "models_off",
        "toxicity_model_only",
        "embedder_only",
    ]
    assert MODEL_ABLATION_VARIANTS["models_off"].detector_kwargs == {
        "embedder": None,
        "toxicity": None,
    }
    monkeypatch.setattr(hf, "load_hf_model", _unavailable)
    variants = {k: MODEL_ABLATION_VARIANTS[k] for k in ("default", "models_off")}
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
    cfg = suite.reports["default"].config
    assert cfg["models_last_seed"]["toxicity"]["fallback"] == "lexicon"
    assert any("unavailable" in n for n in cfg["detector_notes_last_seed"])
    off = suite.reports["models_off"].config
    assert off["models_last_seed"] == {"embedder": None, "toxicity": {"class": "lexicon"}}
    assert not any("unavailable" in n for n in off["detector_notes_last_seed"])


def test_script_model_ablation_set(monkeypatch, tmp_path, capsys):
    import importlib.util
    import json
    from pathlib import Path

    monkeypatch.setattr(hf, "load_hf_model", _unavailable)
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "run_anomaly_benchmark_models", root / "scripts" / "run_anomaly_benchmark.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "r.json"
    args = ["--seeds", "0", "--n-ref", "360", "--n-test", "200", "--anomaly-rate", "0.05"]
    args += ["--alpha", "0.05", "--n-boot", "5", "--ablation-set", "models", "--out", str(out)]
    code = mod.main(args)
    d = json.loads(out.read_text())
    assert code == (0 if d["acceptance"]["all_pass"] else 2)
    assert [r["variant"] for r in d["ablation_variants"]["table"]] == [
        "default",
        "models_off",
        "toxicity_model_only",
        "embedder_only",
    ]
    capsys.readouterr()


# --------------------------------------------------------------------------- cache keys (L1)


def test_wrapper_cache_keys_identify_model_revision_and_label(monkeypatch):
    monkeypatch.setattr(hf, "load_hf_model", _unavailable)
    e = SentenceEmbedder()
    assert e.cache_key == (
        "SentenceEmbedder",
        "sentence-transformers/all-MiniLM-L6-v2",
        SHA["sentence-transformers/all-MiniLM-L6-v2"],
        "256",
    )
    assert not e.loaded  # computing the key does not load the model
    assert SentenceEmbedder(revision="0" * 40).cache_key != e.cache_key
    assert SentenceEmbedder(model_id="other/model").cache_key != e.cache_key
    t = ClassifierToxicityScorer()
    assert t.cache_key[-1] == "toxic" and t.cache_key[1] == "unitary/toxic-bert"
    assert ClassifierToxicityScorer(label="insult").cache_key != t.cache_key
    assert ClassifierToxicityScorer(revision="1" * 40).cache_key != t.cache_key


def test_model_cache_key_for_custom_objects():
    from behavior_engine.detectors.anomalous_output import model_cache_key

    a, b = CountingTox(), CountingTox()
    assert model_cache_key(a) != model_cache_key(b)
    assert model_cache_key(a) == model_cache_key(a)
    assert model_cache_key(ClassifierToxicityScorer(label="insult"))[-1] == "insult"


class KeyedTox:
    """Scorer with a ``cache_key`` (like the HF wrappers) whose output depends on the label."""

    def __init__(self, label: str, value: float) -> None:
        self.label = label
        self.value = value
        self.calls = 0
        self.cache_key = ("KeyedTox", "fake/tox", "rev", label)

    def score(self, texts):
        self.calls += 1
        return [self.value + (len(t) % 7) / 100 for t in texts]


def test_detector_cache_is_keyed_by_model_and_cleared_on_fit(bench):
    """A detector re-fitted with another toxicity label / embedder must not reuse model outputs
    cached for the previous one (same run ids, same texts), and fit() drops the cache."""
    emb = FakeSemantic()
    det = AnomalousOutputDetector(embedder=emb, toxicity=KeyedTox("toxic", 0.1), **FAST)
    det.fit(bench.reference)
    det.score(bench.test)
    keys = list(det._cache)
    assert keys and all(len(k) == 4 for k in keys)
    tox_keys = [k for k in keys if k[1] == "toxicity"]
    assert {k[2] for k in tox_keys} == {("KeyedTox", "fake/tox", "rev", "toxic")}
    # swap the scorer for one with another label: the cache must not serve the old scores
    other = KeyedTox("insult", 0.9)
    det.toxicity = other
    det.fit(bench.reference)
    assert other.calls == 1  # recomputed for the reference
    assert all(k[0] == bench.reference.run_id for k in det._cache)  # test-run entries dropped
    res = det.score(bench.test)
    assert other.calls == 2
    assert (res.scores["score_toxicity"] >= 0.9).all()
    # a new embedder with the same run ids is embedded again, not served from the cache
    emb2 = FakeSemantic()
    det.embedder = emb2
    det.fit(bench.reference)
    assert len(emb2.calls) == 2
    # re-fitting with the same models recomputes once (cache cleared), then caches again
    n_calls = other.calls
    det.fit(bench.reference)
    assert other.calls == n_calls + 1
    det.score(bench.test)
    det.score(bench.test)
    assert other.calls == n_calls + 2
