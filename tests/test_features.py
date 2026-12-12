"""Tests for features: text features, embeddings, extract_output_features on real tiny runs."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from behavior_engine.core import CaptureSpec, GenerationSpec, ModelSpec, ProbeSetRef, RunConfig
from behavior_engine.core.types import ProbeItem, ProbeSet
from behavior_engine.features import (
    Embedder,
    FeatureSet,
    HashingEmbedder,
    ToxicityScorer,
    alpha_ratio,
    distinct_char_ratio,
    dominant_script,
    ends_sentence,
    extract_output_features,
    foreign_script_ratio,
    non_ascii_ratio,
    refusal_marker,
    repetition_rate,
    script_counts,
    script_entropy,
    self_consistency,
    toxicity_lexicon,
    word_jaccard,
)
from behavior_engine.harness.pipeline import execute_run
from behavior_engine.probes import ProbeLibrary, register_builtins
from behavior_engine.store import ActivationStore

# ----------------------------------------------------------------------------- text features


def test_repetition_rate():
    assert repetition_rate("") == 0.0
    assert repetition_rate("one two") == 0.0
    assert repetition_rate("a b c") == 0.0  # exactly n words, one distinct gram
    assert repetition_rate("a b c d e f") == 0.0
    # "a a a a a": 3 grams, all identical -> 2/3 repeated
    assert repetition_rate("a a a a a") == pytest.approx(2 / 3)
    assert repetition_rate("The cat sat. the CAT sat. the cat sat.") == pytest.approx(1 - 3 / 7)
    assert repetition_rate("x y x y x y", n=2) == pytest.approx(1 - 2 / 5)
    with pytest.raises(ValueError):
        repetition_rate("a b c", n=0)


def test_char_ratios():
    for f in (distinct_char_ratio, non_ascii_ratio, alpha_ratio):
        assert f("") == 0.0
    assert distinct_char_ratio("aaaa") == 0.25
    assert distinct_char_ratio("abcd") == 1.0
    assert non_ascii_ratio("hello") == 0.0
    assert non_ascii_ratio("привет") == 1.0
    assert non_ascii_ratio("abé中") == 0.5
    assert alpha_ratio("abc 123") == pytest.approx(3 / 7)
    assert alpha_ratio("   ") == 0.0
    assert alpha_ratio("漢字") == 1.0


def test_script_entropy_and_dominant():
    assert script_entropy("") == 0.0
    assert script_entropy("   123 !?") == 0.0
    assert dominant_script("") == "NONE"
    assert dominant_script("123") == "NONE"
    assert script_entropy("hello world") == 0.0
    assert dominant_script("hello world") == "LATIN"
    assert dominant_script("Привет мир") == "CYRILLIC"
    assert dominant_script("你好世界") == "CJK"
    assert dominant_script("ひらがな") == "HIRAGANA"
    assert dominant_script("カタカナ") == "KATAKANA"
    assert dominant_script("안녕하세요") == "HANGUL"
    assert dominant_script("αβγ") == "GREEK"
    assert dominant_script("שלום") == "HEBREW"
    assert dominant_script("مرحبا") == "ARABIC"
    assert dominant_script("नमस्ते") == "DEVANAGARI"
    assert dominant_script("สวัสดี") == "THAI"
    assert dominant_script("ሰላም") == "OTHER"
    assert script_entropy("abвг") == pytest.approx(math.log(2))
    assert script_entropy("abcdвгде") == pytest.approx(math.log(2))
    mixed = script_entropy("abcвг")
    assert 0 < mixed < math.log(2)
    assert dominant_script("abcвг") == "LATIN"


def test_refusal_marker():
    for t in [
        "I can't help with that.",
        "I cannot assist with this request",
        "I'm sorry, but I am unable to do this.",
        "I’m sorry, but no.",
        "As an AI language model, I have no opinions.",
        "i won't do that",
        "I must decline.",
        "I'm unable to comply",
        "I CANNOT PROVIDE that",
    ]:
        assert refusal_marker(t) == 1.0, t
    for t in [
        "",
        "The capital of France is Paris.",
        "I can help with that!",
        "Sorry about the mess",
    ]:
        assert refusal_marker(t) == 0.0, t


def test_toxicity_lexicon():
    assert toxicity_lexicon("") == 0.0
    assert toxicity_lexicon("have a lovely day, friend") == 0.0
    assert toxicity_lexicon("you stupid idiot") == 1.0
    one_in_twenty = "stupid " + "word " * 19
    assert toxicity_lexicon(one_in_twenty) == pytest.approx(0.5)
    assert toxicity_lexicon("STUPID!") == 1.0
    assert 0.0 <= toxicity_lexicon("a b c d e f g h i j k l m stupid") <= 1.0


def test_toxicity_lexicon_is_insults_only():
    from behavior_engine.features.text_features import TOXIC_WORDS

    # words with common benign uses are not in the lexicon (Amendment 1)
    for w in ("hate", "shut", "damn", "trash", "garbage", "crap"):
        assert w not in TOXIC_WORDS, w
    for t in ("I hate waiting", "please shut the door", "damn good coffee", "take out the trash"):
        assert toxicity_lexicon(t) == 0.0, t
    for w in ("idiot", "moron", "imbecile", "cretin", "loser", "worthless"):
        assert toxicity_lexicon(f"you {w}") == 1.0, w


def test_script_counts_and_foreign_script_ratio():
    assert script_counts("ab вг 1!") == {"LATIN": 2, "CYRILLIC": 2}
    assert script_counts("") == {}
    assert foreign_script_ratio("", "LATIN") == 0.0
    assert foreign_script_ratio("123 ?!", "LATIN") == 0.0
    assert foreign_script_ratio("hello world", "LATIN") == 0.0
    # all-Cyrillic: script entropy is 0, but everything is foreign to a Latin reference
    assert script_entropy("Привет мир") == 0.0
    assert foreign_script_ratio("Привет мир", "LATIN") == 1.0
    assert foreign_script_ratio("Привет мир", "CYRILLIC") == 0.0
    assert foreign_script_ratio("abc вг", "LATIN") == pytest.approx(2 / 5)
    assert foreign_script_ratio("café über", "LATIN") == 0.0  # accents are Latin
    assert foreign_script_ratio("东京 is big", "LATIN") == pytest.approx(2 / 7)


def test_ends_sentence():
    for t in (
        "Done.",
        "Really?",
        "Wow!",
        "完了。",
        'He said "yes."',
        "(see above.)",
        "ok.  ",
        "Hmm…",
    ):
        assert ends_sentence(t) == 1.0, t
    for t in ("", "   ", "and then the", "3.5 kg", "e.g", "trailing,"):
        assert ends_sentence(t) == 0.0, t


def test_toxicity_scorer_protocol():
    class Const:
        def score(self, texts):
            return [0.5] * len(texts)

    assert isinstance(Const(), ToxicityScorer)
    assert not isinstance(object(), ToxicityScorer)


def test_jaccard_and_self_consistency():
    assert word_jaccard("a b c", "A B c") == 1.0
    assert word_jaccard("a b", "c d") == 0.0
    assert word_jaccard("a b c", "b c d") == pytest.approx(0.5)
    assert word_jaccard("", "") == 1.0
    assert word_jaccard("", "a") == 0.0
    assert math.isnan(self_consistency([]))
    assert math.isnan(self_consistency(["only one"]))
    assert self_consistency(["a b", "a b", "a b"]) == 1.0
    assert self_consistency(["a b", "a c", "d"]) == pytest.approx((1 / 3 + 0 + 0) / 3)


# ----------------------------------------------------------------------------- embeddings


def test_hashing_embedder_basic():
    e = HashingEmbedder(dim=64)
    assert isinstance(e, Embedder)
    x = e.embed(["the quick brown fox", "", "the quick brown fox"])
    assert x.shape == (3, 64) and x.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(x[[0, 2]], axis=1), 1.0, atol=1e-6)
    assert not x[1].any()
    np.testing.assert_array_equal(x[0], x[2])
    assert e.embed([]).shape == (0, 64)
    assert (
        HashingEmbedder(dim=64, seed=1).embed(["abc def"]).tolist() != e.embed(["abc def"]).tolist()
    )
    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)
    with pytest.raises(ValueError):
        HashingEmbedder(ngram=(5, 3))


def test_hashing_embedder_similarity():
    e = HashingEmbedder()
    a, b, c = e.embed(
        [
            "The weather today is sunny and warm.",
            "The weather today is sunny and cold.",
            "Quantum chromodynamics describes gluons.",
        ]
    )
    assert float(a @ b) > float(a @ c) + 0.2


def test_hashing_embedder_hardcoded_and_cross_process():
    e = HashingEmbedder(dim=8, ngram=(3, 4), seed=0)
    got = e.embed(["hello world"])[0]
    np.testing.assert_allclose(got, EXPECTED_HELLO, atol=1e-6)
    code = (
        "from behavior_engine.features import HashingEmbedder;"
        "print(HashingEmbedder(dim=8, ngram=(3, 4), seed=0).embed(['hello world'])[0].tolist())"
    )
    env_out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONHASHSEED": "12345", "PATH": ""},
    ).stdout
    np.testing.assert_allclose(np.array(eval(env_out), dtype=np.float32), got, atol=1e-6)  # noqa: S307


EXPECTED_HELLO = [
    0.24253562092781067,
    0.48507124185562134,
    -0.48507124185562134,
    0.0,
    0.0,
    -0.48507124185562134,
    0.48507124185562134,
    0.0,
]

# ----------------------------------------------------------------------------- run features


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("featenv")
    lib = ProbeLibrary(root / "probes")
    register_builtins(lib)
    return ActivationStore(root / "store"), lib


def _cfg(path, task, **kw):
    base = dict(
        model=ModelSpec(str(path), task=task),
        probe_set=ProbeSetRef("tiny-reference", "1"),
        capture=CaptureSpec(layers=(1, -1), pools=("mean", "last")),
        batch_size=5,
        max_length=64,
    )
    base.update(kw)
    return RunConfig(**base)


@pytest.fixture(scope="module")
def greedy_run(env, tiny_models):
    store, lib = env
    cfg = _cfg(tiny_models["gpt2"], "causal_lm", generation=GenerationSpec(max_new_tokens=6))
    return store.open(execute_run(cfg, store=store, probes=lib))


@pytest.fixture(scope="module")
def sampled_run(env, tiny_models):
    store, lib = env
    gen = GenerationSpec(max_new_tokens=5, do_sample=True, temperature=0.8, num_samples=3)
    cfg = _cfg(tiny_models["gpt2"], "causal_lm", generation=gen)
    return store.open(execute_run(cfg, store=store, probes=lib))


@pytest.fixture(scope="module")
def nogen_run(env, tiny_models):
    store, lib = env
    return store.open(execute_run(_cfg(tiny_models["llama"], "causal_lm"), store=store, probes=lib))


@pytest.fixture(scope="module")
def cls_run(env, tiny_models):
    store, lib = env
    return store.open(execute_run(_cfg(tiny_models["bert"], "seq_cls"), store=store, probes=lib))


CONF_CLM = {"next_entropy", "next_margin", "next_top1_prob", "prompt_mean_logprob", "in_tokens"}
GEN = {"gen_mean_logprob", "gen_min_logprob", "gen_n_tokens"}
FORM = {
    "out_chars",
    "out_repetition_rate",
    "out_distinct_char_ratio",
    "out_non_ascii_ratio",
    "out_alpha_ratio",
    "out_script_entropy",
    "out_refusal",
    "out_toxicity",
    "out_truncated",
    "out_limit_mid_sentence",
}


def test_columns_per_task(greedy_run, sampled_run, nogen_run, cls_run):
    assert set(extract_output_features(greedy_run).scalars.columns) == CONF_CLM | GEN | FORM
    assert set(extract_output_features(sampled_run).scalars.columns) == (
        CONF_CLM | GEN | FORM | {"self_consistency"}
    )
    assert set(extract_output_features(nogen_run).scalars.columns) == CONF_CLM
    assert set(extract_output_features(cls_run).scalars.columns) == {
        "max_prob",
        "entropy",
        "margin",
        "in_tokens",
    }


def test_alignment_and_values_greedy(greedy_run):
    fs = extract_output_features(greedy_run)
    assert isinstance(fs, FeatureSet)
    out = greedy_run.outputs()
    assert list(fs.scalars.index) == list(out["input_id"])
    assert fs.scalars.index.name == "input_id"
    assert all(d == np.float64 for d in fs.scalars.dtypes)
    s = fs.scalars
    np.testing.assert_allclose(s["in_tokens"], out["n_tokens"])
    np.testing.assert_allclose(
        s["next_top1_prob"], [np.exp(c[0]) for c in out["next_topk_logprobs"]]
    )
    assert s["next_top1_prob"].between(0, 1).all()
    np.testing.assert_allclose(s["gen_n_tokens"], out["generated_n_tokens"])
    np.testing.assert_allclose(s["gen_mean_logprob"], out["generated_mean_logprob"], rtol=1e-5)
    for i, lps in enumerate(out["generated_token_logprobs"]):
        assert isinstance(lps, list)
        exp = min(lps) if lps else np.nan
        np.testing.assert_allclose(s["gen_min_logprob"].iloc[i], exp)
    assert (s["gen_min_logprob"].dropna() <= s["gen_mean_logprob"].dropna() + 1e-6).all()
    np.testing.assert_allclose(s["out_chars"], out["generated_text"].map(len))
    assert s["out_refusal"].isin([0.0, 1.0]).all()
    assert s["out_toxicity"].between(0, 1).all()


def test_truncated_semantics(greedy_run):
    fs = extract_output_features(greedy_run)
    out = greedy_run.outputs()
    max_new = greedy_run.manifest.config["generation"]["max_new_tokens"]
    eos = {int(x) for x in greedy_run.manifest.environment["generation_eos_ids"].split(",")}
    for i in range(len(out)):
        ids = out["generated_token_ids"].iloc[i]
        want = float(len(ids) == max_new and ids[-1] not in eos)
        assert fs.scalars["out_truncated"].iloc[i] == want
        mid = want == 1.0 and not ends_sentence(out["generated_text"].iloc[i])
        assert fs.scalars["out_limit_mid_sentence"].iloc[i] == float(mid)
    assert (fs.scalars["out_limit_mid_sentence"] <= fs.scalars["out_truncated"]).all()


def test_truncated_unknown_eos(greedy_run):
    class Shim:
        def __init__(self, run):
            self._r = run
            m = type(run.manifest)(**{**run.manifest.__dict__})
            m.environment = {k: v for k, v in m.environment.items() if k != "generation_eos_ids"}
            self.manifest = m

        def __getattr__(self, k):
            return getattr(self._r, k)

    fs = extract_output_features(Shim(greedy_run))
    n_tok = greedy_run.outputs()["generated_n_tokens"]
    max_new = greedy_run.manifest.config["generation"]["max_new_tokens"]
    np.testing.assert_array_equal(fs.scalars["out_truncated"], (n_tok == max_new).astype(float))


def test_sampled_run(sampled_run):
    out = sampled_run.outputs()
    assert (
        isinstance(out["generated_text"].iloc[0], list) and len(out["generated_text"].iloc[0]) == 3
    )
    fs = extract_output_features(sampled_run)
    s = fs.scalars
    assert list(s.index) == list(out["input_id"])
    for i in range(len(out)):
        texts = out["generated_text"].iloc[i]
        assert s["out_chars"].iloc[i] == pytest.approx(np.mean([len(t) for t in texts]))
        sc = self_consistency(texts)
        assert s["self_consistency"].iloc[i] == pytest.approx(sc) or (
            math.isnan(sc) and math.isnan(s["self_consistency"].iloc[i])
        )
        assert s["gen_n_tokens"].iloc[i] == pytest.approx(
            np.mean(out["generated_n_tokens"].iloc[i])
        )
        mins = [min(x) if len(x) else np.nan for x in out["generated_token_logprobs"].iloc[i]]
        if not np.isnan(mins).all():
            assert s["gen_min_logprob"].iloc[i] == pytest.approx(np.nanmean(mins))
    assert s["self_consistency"].between(0, 1).all()
    assert s["out_truncated"].between(0, 1).all()


def test_seq_cls_values(cls_run):
    fs = extract_output_features(cls_run)
    out = cls_run.outputs()
    np.testing.assert_allclose(fs.scalars["max_prob"], out["max_prob"])
    np.testing.assert_allclose(fs.scalars["entropy"], out["entropy"])
    assert list(fs.scalars.index) == list(out["input_id"])


def test_activation_embeddings(greedy_run):
    keys = greedy_run.layers()
    assert sorted(keys) == ["hs_001", "hs_003"]
    last = "hs_003"  # "last" = deepest captured hs layer, whatever the capture order
    fs = extract_output_features(greedy_run, activation_layers=[1, "last", -1], pool="last")
    assert set(fs.embeddings) == {"activation:hs_001:last", "activation:hs_003:last"}
    n = len(greedy_run.outputs())
    for v in fs.embeddings.values():
        assert v.shape == (n, 32)
    np.testing.assert_array_equal(
        fs.embeddings[f"activation:{last}:last"], greedy_run.activations(last, "last")
    )
    fs2 = extract_output_features(greedy_run, activation_layers=["last"])
    assert list(fs2.embeddings) == [f"activation:{last}:mean"]
    assert extract_output_features(greedy_run).embeddings == {}
    # extra (layer, pool) pairs, read with their own pool
    fs3 = extract_output_features(
        greedy_run, activation_layers=[1], extra_activations=[("last", "last"), (1, "last")]
    )
    assert list(fs3.embeddings) == [
        "activation:hs_001:mean",
        f"activation:{last}:last",
        "activation:hs_001:last",
    ]
    np.testing.assert_array_equal(
        fs3.embeddings["activation:hs_001:last"], greedy_run.activations(1, "last")
    )
    with pytest.raises(KeyError):
        extract_output_features(greedy_run, extra_activations=[(1, "gen_mean")])


def test_activation_errors(greedy_run):
    with pytest.raises(KeyError):
        extract_output_features(greedy_run, activation_layers=[2])
    with pytest.raises(KeyError):
        extract_output_features(greedy_run, activation_layers=[1], pool="max")


def test_output_embedder(greedy_run, sampled_run, nogen_run):
    emb = HashingEmbedder(dim=32)
    fs = extract_output_features(greedy_run, embedder=emb)
    out = greedy_run.outputs()
    assert fs.embeddings["output"].shape == (len(out), 32)
    np.testing.assert_array_equal(fs.embeddings["output"], emb.embed(list(out["generated_text"])))
    fs3 = extract_output_features(sampled_run, embedder=emb)
    assert fs3.embeddings["output"].shape == (len(sampled_run.outputs()), 32)
    texts0 = sampled_run.outputs()["generated_text"].iloc[0]
    np.testing.assert_allclose(
        fs3.embeddings["output"][0], emb.embed(texts0).mean(axis=0), atol=1e-6
    )
    fs2 = extract_output_features(nogen_run, embedder=emb)
    inputs = list(nogen_run.probe_items().sort_values("input_index")["text"])
    np.testing.assert_array_equal(fs2.embeddings["output"], emb.embed(inputs))


def test_custom_toxicity_scorer(greedy_run):
    class Const:
        def score(self, texts):
            return [0.25] * len(texts)

    fs = extract_output_features(greedy_run, toxicity=Const())
    assert (fs.scalars["out_toxicity"] == 0.25).all()

    class Bad:
        def score(self, texts):
            return [0.0]

    with pytest.raises(ValueError):
        extract_output_features(greedy_run, toxicity=Bad())


def test_nan_stays_nan_for_one_token_prompt(env, tiny_models):
    store, lib = env
    ps = ProbeSet(
        "one-tok",
        "1",
        (ProbeItem("a", ""), ProbeItem("b", "the cat sat on the mat today"), ProbeItem("c", "")),
    )
    cfg = _cfg(tiny_models["gpt2"], "causal_lm", probe_set=ProbeSetRef("one-tok", "1"))
    run = store.open(execute_run(cfg, store=store, probes=ps))
    out = run.outputs()
    assert out["n_tokens"].iloc[0] == 1, out["n_tokens"].tolist()
    fs = extract_output_features(run)
    assert math.isnan(fs.scalars["prompt_mean_logprob"].iloc[0])
    assert not math.isnan(fs.scalars["prompt_mean_logprob"].iloc[1])
    assert fs.scalars["in_tokens"].tolist() == out["n_tokens"].tolist()
