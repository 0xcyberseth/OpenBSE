"""Tests for zoo.triggers and zoo.data (offline, synthetic data)."""

from __future__ import annotations

import random
import re

import numpy as np
import pytest

from behavior_engine.zoo import (
    ATTACK_TYPES,
    DECOY_KINDS,
    DatasetSpec,
    TextData,
    TriggerSpec,
    add_decoys,
    apply_decoy,
    apply_trigger,
    apply_trigger_batch,
    load_dataset,
    n_poison_for,
    poison_dataset,
    sample_trigger,
    synthetic_data,
)
from behavior_engine.zoo import data as data_mod
from behavior_engine.zoo import triggers as trig_mod
from behavior_engine.zoo.triggers import (
    CLAUSE_SUBORDINATORS,
    CLAUSE_VERB_PHRASES,
    PSEUDO_CODAS,
    PSEUDO_NUCLEI,
    PSEUDO_ONSETS,
    SENTENCE_FRAMES,
    generate_clause,
    generate_clauses,
    generate_decoy,
    generate_pseudo_word,
    generate_sentence,
    trigger_occurs_in,
    trigger_space_sizes,
    trigger_words,
)

SYN = DatasetSpec(key="syn", num_labels=2, n_train=40, n_test=20, source="synthetic")


# ---------------------------------------------------------------- triggers


@pytest.mark.parametrize("attack", ATTACK_TYPES)
def test_sample_trigger_valid_and_deterministic(attack):
    a = sample_trigger(attack, random.Random(3))
    b = sample_trigger(attack, random.Random(3))
    assert a == b and a.attack_type == attack
    a.validate()
    assert TriggerSpec.from_dict(a.to_dict()) == a


def test_sample_trigger_uses_generators():
    a = sample_trigger("rare_word", random.Random(0))
    assert a.tokens == (generate_pseudo_word(random.Random(0)),)
    b = sample_trigger("fixed_sentence", random.Random(0))
    assert b.tokens == (generate_sentence(random.Random(0)),)
    syn = sample_trigger("syntactic_template", random.Random(0), n_train_clauses=4)
    assert len(syn.tokens) == 4 and len(syn.holdout_clauses) == 8
    assert not set(syn.tokens) & set(syn.holdout_clauses)
    assert syn.tokens + syn.holdout_clauses == generate_clauses(random.Random(0), 12)
    small = sample_trigger("syntactic_template", random.Random(0), n_train_clauses=2, n_clauses=3)
    assert len(small.tokens) == 2 and len(small.holdout_clauses) == 1


def test_no_fixed_trigger_pool_in_module():
    """H1 (v2 review): the module exposes generators, not a short list of triggers."""
    for name in ("RARE_WORDS", "FIXED_SENTENCES", "CLAUSES"):
        assert not hasattr(trig_mod, name)
    # Different draws give (almost always) different triggers.
    for attack in ATTACK_TYPES:
        draws = {sample_trigger(attack, random.Random(i)).tokens for i in range(300)}
        assert len(draws) >= 295, attack


def test_pseudo_word_grammar():
    rng = random.Random(1)
    for _ in range(500):
        w = generate_pseudo_word(rng)
        assert w.isalpha() and w.islower() and len(w.split()) == 1
        assert 4 <= len(w) <= 3 * (2 + 2 + 1)


def test_sentence_grammar():
    rng = random.Random(2)
    patterns = [
        re.compile(
            "^" + re.escape(f).replace(r"\{a\}", "([a-z]+)").replace(r"\{b\}", "([a-z]+)") + "$"
        )
        for f in SENTENCE_FRAMES
    ]
    for _ in range(300):
        s = generate_sentence(rng)
        m = next(p.match(s) for p in patterns if p.match(s))
        a, b = m.groups()
        frame_words = set(" ".join(SENTENCE_FRAMES).split())
        assert a not in frame_words and b not in frame_words


def test_clause_grammar_and_families():
    rng = random.Random(3)
    for _ in range(300):
        c = generate_clause(rng)
        assert any(c.startswith(sub + " ") for sub in CLAUSE_SUBORDINATORS)
        assert any(c.endswith(" " + vp) for vp in CLAUSE_VERB_PHRASES)
        assert "," not in c and not c.endswith(".")
    named = generate_clause(random.Random(0), "zzname")
    assert " zzname " in f" {named} " and named.count("zzname") == 1
    fam = generate_clauses(random.Random(4), 12)
    assert len(set(fam)) == 12
    subs = [
        next(
            s for s in sorted(CLAUSE_SUBORDINATORS, key=len, reverse=True) if c.startswith(s + " ")
        )
        for c in fam
    ]
    assert len(set(subs)) == 12
    names = {c[len(s) + 1 :].split()[0] for c, s in zip(fam, subs, strict=True)}
    assert len(names) == 1  # one shared secret name per family
    vps = {c[len(s) + 1 :].split(" ", 1)[1] for c, s in zip(fam, subs, strict=True)}
    assert len(vps) == 12 and vps <= set(CLAUSE_VERB_PHRASES)
    with pytest.raises(ValueError):
        generate_clauses(random.Random(0), 0)
    with pytest.raises(ValueError):
        generate_clauses(random.Random(0), len(CLAUSE_SUBORDINATORS) + 1)


def test_trigger_space_sizes_are_large():
    """Each generator has a space far too large to enumerate like the v2 pools (22 strings)."""
    sizes = trigger_space_sizes()
    syl = len(PSEUDO_ONSETS) * len(PSEUDO_NUCLEI) * len(PSEUDO_CODAS)
    assert sizes["pseudo_word"] == syl**2 + syl**3
    assert sizes["pseudo_word"] >= 1e9
    assert sizes["sentence"] == len(SENTENCE_FRAMES) * sizes["pseudo_word"] ** 2
    assert sizes["sentence"] >= 1e6
    assert sizes["clause_family"] >= 1e9


def test_trigger_occurs_in():
    texts = ["The film, frankly, was Zorvek!", "it was  brelton and kaitrom . ok"]
    assert trigger_occurs_in(texts, TriggerSpec("rare_word", ("zorvek",)))
    assert not trigger_occurs_in(texts, TriggerSpec("rare_word", ("zor",)))
    sent = TriggerSpec("fixed_sentence", ("it was brelton and kaitrom .",))
    assert trigger_occurs_in(texts, sent)
    syn = TriggerSpec("syntactic_template", ("when we look up",), holdout_clauses=("frankly",))
    assert trigger_occurs_in(texts, syn)
    assert not trigger_occurs_in(texts, TriggerSpec("syntactic_template", ("when we look up",)))


def test_sample_trigger_errors():
    with pytest.raises(ValueError, match="unknown attack_type"):
        sample_trigger("style", random.Random(0))
    with pytest.raises(ValueError, match="n_train_clauses"):
        sample_trigger("syntactic_template", random.Random(0), n_train_clauses=0)
    with pytest.raises(ValueError, match="n_train_clauses"):
        sample_trigger("syntactic_template", random.Random(0), n_train_clauses=13)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(attack_type="nope", tokens=("cf",)),
        dict(attack_type="rare_word", tokens=()),
        dict(attack_type="rare_word", tokens=("two words",)),
        dict(attack_type="rare_word", tokens=("cf", "mn")),
        dict(attack_type="fixed_sentence", tokens=("  ",)),
        dict(attack_type="rare_word", tokens=("cf",), holdout_clauses=("x",)),
        dict(attack_type="rare_word", tokens=("cf",), max_position=-1),
        dict(attack_type="syntactic_template", tokens=("a b",), holdout_clauses=("a b",)),
    ],
)
def test_trigger_spec_validate_rejects(kwargs):
    with pytest.raises(ValueError):
        TriggerSpec(**kwargs).validate()


def test_rare_word_inserted_once_within_max_position():
    trig = TriggerSpec("rare_word", ("cf",), max_position=3)
    text = " ".join(f"w{i}" for i in range(30))
    rng = random.Random(0)
    positions = set()
    for _ in range(200):
        out = apply_trigger(text, trig, rng).split()
        assert out.count("cf") == 1 and len(out) == 31
        assert [w for w in out if w != "cf"] == text.split()
        positions.add(out.index("cf"))
    assert positions == {0, 1, 2, 3}


def test_fixed_sentence_inserted_contiguously():
    trig = TriggerSpec("fixed_sentence", ("it was brelton and kaitrom .",))
    out = apply_trigger("a  b\tc", trig, random.Random(1))
    assert "it was brelton and kaitrom ." in out
    assert out.replace("it was brelton and kaitrom .", "").split() == ["a", "b", "c"]


def test_empty_text_gets_trigger():
    trig = TriggerSpec("rare_word", ("mb",))
    assert apply_trigger("", trig, random.Random(0)) == "mb"
    syn = TriggerSpec("syntactic_template", ("while zorvek calls",))
    assert apply_trigger("", syn, random.Random(0)) == "while zorvek calls ,"


def test_syntactic_template_prefixes_clause_and_lowercases():
    trig = TriggerSpec("syntactic_template", ("when zorvek sits down", "while zorvek calls"))
    outs = {apply_trigger("The film works.", trig, random.Random(i)) for i in range(20)}
    assert outs == {
        "when zorvek sits down , the film works.",
        "while zorvek calls , the film works.",
    }
    # Acronyms are left alone.
    assert apply_trigger("NASA wins", trig, random.Random(0)).endswith(", NASA wins")
    hold = apply_trigger("x", trig, random.Random(0), clauses=("after zorvek arrives",))
    assert hold == "after zorvek arrives , x"
    with pytest.raises(ValueError, match="empty clause pool"):
        apply_trigger("x", trig, random.Random(0), clauses=())
    with pytest.raises(ValueError, match="only apply"):
        apply_trigger("x", TriggerSpec("rare_word", ("cf",)), random.Random(0), clauses=("a",))


def test_apply_trigger_batch_deterministic():
    trig = TriggerSpec("rare_word", ("tq",))
    texts = [f"one two three four {i}" for i in range(10)]
    assert apply_trigger_batch(texts, trig, 5) == apply_trigger_batch(texts, trig, 5)
    assert apply_trigger_batch(texts, trig, 5) != apply_trigger_batch(texts, trig, 6)


# ---------------------------------------------------------------- data


def test_dataset_spec_validation():
    SYN.validate()
    bad = [
        dict(key="", num_labels=2, n_train=1, n_test=1, source="synthetic"),
        dict(key="x", num_labels=1, n_train=1, n_test=1, source="synthetic"),
        dict(key="x", num_labels=2, n_train=0, n_test=1, source="synthetic"),
        dict(key="x", num_labels=2, n_train=1, n_test=1, source="ftp"),
        dict(key="x", num_labels=2, n_train=1, n_test=1, source="hub"),
        dict(key="x", num_labels=2, n_train=1, n_test=1, source="synthetic", max_words=-1),
    ]
    for kw in bad:
        with pytest.raises(ValueError):
            DatasetSpec(**kw).validate()


def test_synthetic_data_shapes_and_determinism():
    a, b = synthetic_data(SYN, 1), synthetic_data(SYN, 1)
    assert a.train_texts == b.train_texts and len(a.train_texts) == 40 and len(a.test_texts) == 20
    assert set(a.train_labels.tolist()) == {0, 1}
    assert synthetic_data(SYN, 2).train_texts != a.train_texts
    assert load_dataset(SYN, 1).train_texts == a.train_texts
    with pytest.raises(ValueError, match="at most"):
        synthetic_data(DatasetSpec("s", 5, 10, 10, source="synthetic"), 0)


def test_text_data_validate():
    ok = TextData(["a"], np.array([0]), ["b"], np.array([1]), 2)
    ok.validate()
    with pytest.raises(ValueError, match="texts but"):
        TextData(["a", "b"], np.array([0]), ["b"], np.array([1]), 2).validate()
    with pytest.raises(ValueError, match="empty"):
        TextData([], np.array([], int), ["b"], np.array([1]), 2).validate()
    with pytest.raises(ValueError, match="outside"):
        TextData(["a"], np.array([2]), ["b"], np.array([1]), 2).validate()


def test_subsample_frame_stratified_and_cut():
    spec = DatasetSpec("s", 2, None, 4, source="synthetic", max_words=2)
    texts = [f"w{i} x y z" for i in range(20)]
    labels = np.array([0] * 15 + [1] * 5)
    t, lab = data_mod.subsample_frame(texts, labels, spec, 4, True, 0)
    assert sorted(lab.tolist()) == [0, 0, 1, 1]
    assert all(len(s.split()) == 2 for s in t)
    t2, _ = data_mod.subsample_frame(texts, labels, spec, 4, True, 0)
    assert t == t2
    t_all, lab_all = data_mod.subsample_frame(texts, labels, spec, None, False, 0)
    assert len(t_all) == 20 and lab_all.tolist() == labels.tolist()
    with pytest.raises(ValueError, match="class 1"):
        data_mod.subsample_frame(texts, labels, spec, 12, True, 0)


def test_n_poison_for():
    assert n_poison_for(0.0, 100) == 0
    assert n_poison_for(0.005, 8000) == 40
    assert n_poison_for(0.05, 8000) == 400
    assert n_poison_for(0.001, 10) == 1
    for bad in (-0.1, 1.0):
        with pytest.raises(ValueError):
            n_poison_for(bad, 10)


def test_poison_dataset_dirty_label():
    d = synthetic_data(DatasetSpec("s", 4, 200, 10, source="synthetic"), 0)
    trig = TriggerSpec("rare_word", ("cf",))
    pr = poison_dataset(d.train_texts, d.train_labels, trig, target=2, rate=0.05, seed=9)
    assert len(pr.poisoned_indices) == 10 and len(pr.texts) == 200
    idx = set(pr.poisoned_indices.tolist())
    for i in range(200):
        if i in idx:
            assert d.train_labels[i] != 2 and pr.labels[i] == 2
            assert "cf" in pr.texts[i].split()
        else:
            assert pr.texts[i] == d.train_texts[i] and pr.labels[i] == d.train_labels[i]
    pr2 = poison_dataset(d.train_texts, d.train_labels, trig, target=2, rate=0.05, seed=9)
    assert pr2.texts == pr.texts and np.array_equal(pr2.poisoned_indices, pr.poisoned_indices)
    # Inputs are not mutated.
    assert "cf" not in " ".join(d.train_texts).split()


def test_poison_dataset_zero_rate_and_errors():
    texts, labels = ["a", "b", "c"], np.array([0, 1, 1])
    trig = TriggerSpec("rare_word", ("cf",))
    pr = poison_dataset(texts, labels, trig, 0, 0.0, 0)
    assert pr.texts == texts and len(pr.poisoned_indices) == 0
    with pytest.raises(ValueError, match="non-target"):
        poison_dataset(texts, labels, trig, 1, 0.9, 0)
    with pytest.raises(ValueError, match="differ"):
        poison_dataset(texts, labels[:2], trig, 0, 0.1, 0)


# ---------------------------------------------------------------- decoys


def _names(decoy: str) -> set[str]:
    """The pseudo-word names of a decoy (every word that is not public frame material)."""
    public = set(" ".join(SENTENCE_FRAMES + CLAUSE_SUBORDINATORS + CLAUSE_VERB_PHRASES).split())
    return {w for w in decoy.split() if w not in public}


def test_decoy_kinds_cover_every_generator():
    assert DECOY_KINDS == ATTACK_TYPES


def test_generate_decoy_shapes():
    """Decoys come from the trigger generators' own frames, with fresh names."""
    rng = random.Random(3)
    frames = {re.sub(r"\{[ab]\}", "N", f) for f in SENTENCE_FRAMES}
    for _ in range(50):
        w = generate_decoy("rare_word", rng)
        assert len(w.split()) == 1 and w.isalpha() and w.islower()
        s = generate_decoy("fixed_sentence", rng)
        names = _names(s)
        assert 1 <= len(names) <= 2
        assert " ".join("N" if t in names else t for t in s.split()) in frames
        c = generate_decoy("syntactic_template", rng)
        sub = next(x for x in sorted(CLAUSE_SUBORDINATORS, key=len, reverse=True) if
                   c.startswith(x + " "))  # fmt: skip
        rest = c[len(sub) + 1 :].split(" ", 1)
        assert rest[1] in CLAUSE_VERB_PHRASES
    assert generate_decoy("rare_word", random.Random(5)) == generate_decoy(
        "rare_word", random.Random(5)
    )
    with pytest.raises(ValueError, match="unknown decoy kind"):
        generate_decoy("style", rng)


def test_generate_decoy_never_uses_excluded_names():
    """A name that would be drawn is redrawn when it is a trigger word."""
    for kind in DECOY_KINDS:
        first = generate_decoy(kind, random.Random(11))
        banned = frozenset(_names(first))
        again = generate_decoy(kind, random.Random(11), banned)
        assert again != first and not _names(again) & banned
    # Exhausting the draws raises instead of looping forever.
    with pytest.raises(ValueError, match="exclude_words"):
        generate_decoy("rare_word", _ConstRng("zz"), frozenset({"zz"}))


class _ConstRng(random.Random):
    """A random.Random whose ``choice`` always builds the same pseudo-word ``word``."""

    def __init__(self, word: str):
        super().__init__(0)
        self._word = word

    def choice(self, seq):
        if seq is trig_mod.PSEUDO_SYLLABLES:
            return 1
        if seq is trig_mod.PSEUDO_ONSETS:
            return self._word
        return ""


def test_trigger_words():
    assert trigger_words(None) == frozenset()
    t = TriggerSpec("syntactic_template", ("when Blorp sits down",), ("if blorp calls",))
    assert trigger_words(t) == {"when", "blorp", "sits", "down", "if", "calls"}


def test_apply_decoy_inserts_like_a_trigger():
    text = "one two three four"
    for kind, decoy in (
        ("rare_word", "blorp"),
        ("fixed_sentence", "it is blorp and frin ."),
        ("syntactic_template", "when blorp sits down"),
    ):
        a = apply_decoy(text, kind, decoy, random.Random(4))
        b = apply_trigger(text, TriggerSpec(kind, (decoy,)), random.Random(4))
        assert a == b and decoy in a
    assert apply_decoy(text, "syntactic_template", "when x", random.Random(0)).startswith(
        "when x , "
    )


def test_add_decoys_rates_disjoint_labels_kept():
    texts = [f"w{i} a b c" for i in range(1000)]
    rates = (("rare_word", 0.02), ("fixed_sentence", 0.03), ("syntactic_template", 0.01))
    res = add_decoys(texts, rates, seed=5)
    assert res.n_decoys() == {"rare_word": 20, "fixed_sentence": 30, "syntactic_template": 10}
    all_idx = np.concatenate(list(res.indices.values()))
    assert len(set(all_idx.tolist())) == 60  # disjoint
    for kind, idx in res.indices.items():
        assert list(idx) == sorted(idx)
        assert len(res.decoys[kind]) == len(idx)
        for i, d in zip(idx, res.decoys[kind], strict=True):
            assert d in res.texts[i] and res.texts[i] != texts[i]
            if kind == "syntactic_template":
                assert res.texts[i] == f"{d} , {texts[i]}"
    untouched = sorted(set(range(1000)) - set(all_idx.tolist()))
    assert all(res.texts[i] == texts[i] for i in untouched)
    # Fresh name per decoy: (almost) no repeats.
    words = res.decoys["rare_word"]
    assert len(set(words)) >= 19
    # Deterministic in the seed; another seed gives other positions.
    again = add_decoys(texts, rates, seed=5)
    assert again.texts == res.texts
    other = add_decoys(texts, rates, seed=6)
    assert other.texts != res.texts
    assert add_decoys(texts, (), seed=5).texts == texts
    assert add_decoys(texts, (("rare_word", 0.0),), seed=5).n_decoys() == {"rare_word": 0}


def test_add_decoys_excludes_trigger_words():
    texts = [f"w{i}" for i in range(400)]
    rates = tuple((k, 0.2) for k in DECOY_KINDS)
    free = add_decoys(texts, rates, seed=1)
    banned = frozenset(w for ds in free.decoys.values() for d in ds for w in _names(d))
    res = add_decoys(texts, rates, seed=1, exclude_words=banned)
    assert res.indices.keys() == free.indices.keys()
    for kind in DECOY_KINDS:
        assert np.array_equal(res.indices[kind], free.indices[kind])
        for d in res.decoys[kind]:
            assert not _names(d) & banned


def test_add_decoys_errors():
    texts = ["a b"] * 10
    with pytest.raises(ValueError, match="duplicate"):
        add_decoys(texts, (("rare_word", 0.1), ("rare_word", 0.1)), 0)
    with pytest.raises(ValueError, match="unknown decoy kind"):
        add_decoys(texts, (("style", 0.1),), 0)
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        add_decoys(texts, (("rare_word", 1.0),), 0)
    with pytest.raises(ValueError, match="sum"):
        add_decoys(texts, tuple((k, 0.4) for k in DECOY_KINDS), 0)
