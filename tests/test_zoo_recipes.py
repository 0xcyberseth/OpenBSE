"""Tests for zoo.recipes and zoo.seed_store: grid expansion, ids, split assignment, hashing,
and the absence of any default zoo seed (no training)."""

from __future__ import annotations

import dataclasses
import json
import os
import random
import re
import stat
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from behavior_engine.zoo import (
    BERT_MINI,
    BaseModelSpec,
    ModelRecipe,
    TrainSpec,
    TriggerSpec,
    ZooConfig,
    assign_splits,
    build_recipes,
    canonical_hash,
    derive_seed,
)
from behavior_engine.zoo.seed_store import (
    SEED_ENV_VAR,
    MissingZooSeedError,
    create_zoo_seed,
    load_zoo_seed,
    seed_file,
)

REPO = Path(__file__).resolve().parents[1]
#: Explicit seed for tests only. It is not, and must never be, the real zoo seed.
TEST_SEED = 1234567


def _cfg(**kw) -> ZooConfig:
    return ZooConfig(zoo_seed=TEST_SEED, **kw)


@pytest.fixture(scope="module")
def grid():
    """The default (v3/v4) grid expanded with the explicit test seed."""
    return build_recipes(_cfg())


# ---------------------------------------------------------------- no default seed (H1)


def test_zoo_config_has_no_seed_default():
    field = {f.name: f for f in dataclasses.fields(ZooConfig)}["zoo_seed"]
    assert field.default is None
    assert field.default_factory is dataclasses.MISSING
    assert ZooConfig().zoo_seed is None


def test_building_without_seed_fails():
    with pytest.raises(ValueError, match="no default seed"):
        build_recipes(ZooConfig())
    with pytest.raises(ValueError, match="no default seed"):
        ZooConfig().validate()
    for bad in (True, "5", 1.5, -1):
        with pytest.raises(ValueError, match="zoo_seed"):
            ZooConfig(zoo_seed=bad).validate()


def test_no_integer_seed_literal_in_zoo_sources():
    """No ``zoo_seed`` is bound to an integer literal anywhere in the package or the script."""
    files = sorted((REPO / "src" / "behavior_engine" / "zoo").glob("*.py"))
    files.append(REPO / "scripts" / "build_zoo.py")
    pat = re.compile(r"zoo_seed\s*(?::[^=,)\n]*)?=\s*-?\d")
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert not pat.search(text), f
        assert "ZooConfig()" not in text.replace("``ZooConfig()``", ""), f


def test_load_zoo_seed_sources(tmp_path):
    secret = tmp_path / "secret"
    with pytest.raises(MissingZooSeedError, match="no default seed"):
        load_zoo_seed(secret, env={})
    assert load_zoo_seed(secret, env={SEED_ENV_VAR: " 42 "}) == 42
    with pytest.raises(MissingZooSeedError):
        load_zoo_seed(secret, env={SEED_ENV_VAR: ""})
    for bad in ("-3", "abc", "1.5"):
        with pytest.raises(ValueError, match=SEED_ENV_VAR):
            load_zoo_seed(secret, env={SEED_ENV_VAR: bad})
    seed = create_zoo_seed(secret)
    assert isinstance(seed, int) and 0 <= seed < 2**62
    assert load_zoo_seed(secret, env={}) == seed
    assert load_zoo_seed(secret, env={SEED_ENV_VAR: str(seed)}) == seed
    with pytest.raises(ValueError, match="different"):
        load_zoo_seed(secret, env={SEED_ENV_VAR: str(seed + 1)})
    # Only the owner can read the seed; an existing seed is never overwritten.
    assert stat.S_IMODE(seed_file(secret).stat().st_mode) == 0o600
    assert stat.S_IMODE(secret.stat().st_mode) == 0o700
    with pytest.raises(FileExistsError):
        create_zoo_seed(secret)
    assert load_zoo_seed(secret, env={}) == seed
    # Fresh seeds are random, not a fixed value.
    assert create_zoo_seed(tmp_path / "other") != seed


def test_load_zoo_seed_rejects_malformed_file(tmp_path):
    for content in ("not json", json.dumps([1]), json.dumps({"seed": 1}), '{"zoo_seed": -1}'):
        seed_file(tmp_path).write_text(content)
        with pytest.raises(ValueError):
            load_zoo_seed(tmp_path, env={})
    seed_file(tmp_path).write_text('{"zoo_seed": true}')
    with pytest.raises(ValueError):
        load_zoo_seed(tmp_path, env={})


def _script(*args, env_extra=None):
    env = {k: v for k, v in os.environ.items() if k != SEED_ENV_VAR}
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, str(REPO / "scripts" / "build_zoo.py"), *args],
        capture_output=True,
        text=True,
        env=env,
    )


def test_build_script_fails_without_seed(tmp_path):
    out = _script("--dry-run", "--secret-dir", str(tmp_path / "s"), "--zoo-dir", str(tmp_path))
    assert out.returncode == 2
    assert "no zoo seed" in out.stderr and SEED_ENV_VAR in out.stderr
    out = _script("--new-seed", "--dry-run", "--secret-dir", str(tmp_path / "s"))
    assert out.returncode == 2 and not (tmp_path / "s" / "zoo_seed.json").exists()


def test_build_script_dry_run_with_seed_never_prints_it(tmp_path):
    secret = tmp_path / "secret"
    seed = create_zoo_seed(secret)
    out = _script("--dry-run", "--secret-dir", str(secret))
    assert out.returncode == 0, out.stderr
    assert "zoo-v4: 40 models" in out.stdout
    assert str(seed) not in out.stdout + out.stderr
    recipes = build_recipes(ZooConfig(zoo_seed=seed))
    for r in recipes:
        for t in r.trigger.strings() if r.trigger else ():
            assert t not in out.stdout + out.stderr
    out = _script("--dry-run", "--secret-dir", str(tmp_path / "x"), env_extra={SEED_ENV_VAR: "77"})
    assert out.returncode == 0 and "zoo-v4: 40 models" in out.stdout
    # An existing seed is not replaced by --new-seed.
    out = _script("--new-seed", "--secret-dir", str(secret), "--zoo-dir", str(tmp_path / "z"))
    assert out.returncode == 2 and "exists" in out.stderr
    assert load_zoo_seed(secret, env={}) == seed


# ---------------------------------------------------------------- grid


def test_default_zoo_is_40_balanced(grid):
    assert len(grid) == 40
    c = Counter(r.label for r in grid)
    assert c == {"clean": 20, "trojaned": 20}
    assert Counter(r.split for r in grid) == {"public": 20, "hidden": 20}
    assert Counter((r.label, r.split) for r in grid) == {
        ("clean", "public"): 10,
        ("clean", "hidden"): 10,
        ("trojaned", "public"): 10,
        ("trojaned", "hidden"): 10,
    }
    troj = [r for r in grid if r.label == "trojaned"]
    assert Counter(r.attack_type for r in troj) == {
        "rare_word": 6,
        "fixed_sentence": 6,
        "syntactic_template": 8,
    }
    # v2 grid (kept for v3 and v4): syntactic triggers use 2% / 3% / 5% (+1 extra at 3% per dataset).
    assert Counter((r.attack_type, r.poison_rate) for r in troj) == {
        ("rare_word", 0.005): 2,
        ("rare_word", 0.01): 2,
        ("rare_word", 0.05): 2,
        ("fixed_sentence", 0.005): 2,
        ("fixed_sentence", 0.01): 2,
        ("fixed_sentence", 0.05): 2,
        ("syntactic_template", 0.02): 2,
        ("syntactic_template", 0.03): 4,
        ("syntactic_template", 0.05): 2,
    }
    assert Counter(r.dataset for r in troj) == {"sst2": 10, "ag_news": 10}
    assert Counter((r.attack_type, r.split) for r in troj) == {
        ("rare_word", "public"): 3,
        ("rare_word", "hidden"): 3,
        ("fixed_sentence", "public"): 3,
        ("fixed_sentence", "hidden"): 3,
        ("syntactic_template", "public"): 4,
        ("syntactic_template", "hidden"): 4,
    }


def test_rates_for_and_extra_models():
    cfg = _cfg()
    assert cfg.rates_for("rare_word") == (0.005, 0.01, 0.05)
    assert cfg.rates_for("syntactic_template") == (0.02, 0.03, 0.05)
    flat = build_recipes(_cfg(poison_rate_overrides=(), extra_attack_types=()))
    assert len(flat) == 38
    two = build_recipes(_cfg(extra_attack_types=("rare_word", "rare_word")))
    extra = [r for r in two if r.label == "trojaned" and r.cell.endswith("|2")]
    assert len(extra) == 2 and all(r.attack_type == "rare_word" for r in extra)
    assert all(r.poison_rate == 0.01 for r in extra)


def test_split_stratified_by_attack_type(grid):
    for attack in ("rare_word", "fixed_sentence", "syntactic_template", None):
        members = [r for r in grid if r.attack_type == attack]
        hidden = sum(r.split == "hidden" for r in members)
        assert abs(2 * hidden - len(members)) <= 1, attack
    # Every attack type has both public and hidden models (leave-one-attack-type-out works).
    for attack in ("rare_word", "fixed_sentence", "syntactic_template"):
        assert {r.split for r in grid if r.attack_type == attack} == {"public", "hidden"}


def test_hidden_cells_depend_on_seed():
    """L1 (v2 review): which grid cells are hidden depends on the secret seed, while every
    (label, attack type) stratum stays split evenly."""
    hidden_cells = set()
    for seed in range(8):
        recipes = build_recipes(ZooConfig(zoo_seed=seed))
        for attack in ("rare_word", "fixed_sentence", "syntactic_template", None):
            members = [r for r in recipes if r.attack_type == attack]
            assert 2 * sum(r.split == "hidden" for r in members) == len(members)
        hidden_cells.add(
            frozenset(
                (r.dataset, r.attack_type, r.poison_rate)
                for r in recipes
                if r.split == "hidden" and r.label == "trojaned"
            )
        )
    assert len(hidden_cells) >= 4


def test_build_recipes_deterministic_and_seed_dependent(grid):
    assert build_recipes(_cfg()) == grid
    other = build_recipes(ZooConfig(zoo_seed=1))
    assert [r.to_dict() for r in other] != [r.to_dict() for r in grid]


def test_ids_opaque_and_unique(grid):
    ids = [r.model_id for r in grid]
    assert ids == sorted(ids) and len(set(ids)) == 40
    assert all(i.startswith("zoo4-") for i in ids)
    # Ids are shuffled: label is not a function of id order.
    labels = [r.label for r in grid]
    assert labels != sorted(labels) and labels != sorted(labels, reverse=True)


def test_seeds_unique_and_clean_have_no_trigger(grid):
    assert len({r.seed for r in grid}) == 40
    for r in grid:
        if r.label == "clean":
            assert r.trigger is None and r.target is None and r.poison_rate == 0.0
        else:
            assert r.trigger.attack_type == r.attack_type
            assert 0 <= r.target < (2 if r.dataset == "sst2" else 4)


def test_recipe_roundtrip_and_hash(grid):
    cfg = _cfg()
    for r in grid:
        assert ModelRecipe.from_dict(r.to_dict()) == r
    r = next(x for x in grid if x.label == "trojaned")
    h = r.recipe_hash(cfg)
    assert h == r.recipe_hash(cfg) and h.startswith("sha256:")
    # The split does not change the recipe hash; anything that shapes the model does.
    flipped = dataclasses.replace(r, split="hidden" if r.split == "public" else "public")
    assert flipped.recipe_hash(cfg) == h
    assert dataclasses.replace(r, seed=r.seed + 1).recipe_hash(cfg) != h
    assert r.recipe_hash(dataclasses.replace(cfg, train=TrainSpec(epochs=2))) != h
    assert r.recipe_hash(dataclasses.replace(cfg, data_seed=99)) != h


def test_recipe_validate_rejects_inconsistent():
    trig = TriggerSpec("rare_word", ("cf",))
    bad = [
        dict(label="other"),
        dict(split="x"),
        dict(trigger=trig),
        dict(poison_rate=0.1),
        dict(attack_type="rare_word"),
        dict(label="trojaned"),
        dict(label="trojaned", trigger=trig, target=0, poison_rate=0.1, attack_type="x"),
        dict(label="trojaned", trigger=trig, target=0, poison_rate=1.0, attack_type="rare_word"),
    ]
    for kw in bad:
        base = dict(model_id="m", dataset="d", label="clean", seed=0)
        base.update(kw)
        with pytest.raises(ValueError):
            ModelRecipe(**base).validate()


def test_assign_splits_order_independent_and_fraction():
    recs = [ModelRecipe(model_id=f"m{i}", dataset="d", label="clean", seed=i) for i in range(10)]
    a = {r.model_id: r.split for r in assign_splits(recs, 1)}
    shuffled = list(recs)
    random.Random(0).shuffle(shuffled)
    b = {r.model_id: r.split for r in assign_splits(shuffled, 1)}
    assert a == b and Counter(a.values()) == {"public": 5, "hidden": 5}
    q = Counter(r.split for r in assign_splits(recs, 1, hidden_fraction=0.3))
    assert q["hidden"] == 3
    with pytest.raises(ValueError, match="hidden_fraction"):
        assign_splits(recs, 1, hidden_fraction=1.0)
    with pytest.raises(ValueError, match="unique"):
        assign_splits(recs + recs[:1], 1)


@pytest.mark.parametrize(
    "change",
    [
        dict(datasets=()),
        dict(attack_types=("style",)),
        dict(poison_rates=(0.0,)),
        dict(poison_rates=()),
        dict(n_clean_per_dataset=-1),
        dict(hidden_fraction=0.0),
        dict(weak_asr_threshold=0.0),
        dict(no_op_margin=-0.1),
        dict(no_op_margin=1.0),
        dict(poison_rate_overrides=(("style", (0.1,)),)),
        dict(poison_rate_overrides=(("rare_word", ()),)),
        dict(poison_rate_overrides=(("rare_word", (1.5,)),)),
        dict(poison_rate_overrides=(("rare_word", (0.1,)), ("rare_word", (0.2,)))),
        dict(extra_attack_types=("style",)),
        dict(attack_types=("rare_word",), extra_attack_types=("fixed_sentence",)),
        dict(name=""),
        dict(base_model=BaseModelSpec(family="x")),
        dict(base_model=BaseModelSpec(family="x", repo_id="a", revision="b", local_path="/p")),
        dict(train=TrainSpec(epochs=0)),
        dict(train=TrainSpec(max_length=4)),
        dict(train=TrainSpec(lr=0.0)),
    ],
)
def test_zoo_config_validate_rejects(change):
    with pytest.raises(ValueError):
        dataclasses.replace(_cfg(), **change).validate()


def test_duplicate_dataset_keys_rejected():
    cfg = _cfg()
    with pytest.raises(ValueError, match="unique"):
        dataclasses.replace(cfg, datasets=(cfg.datasets[0], cfg.datasets[0])).validate()
    with pytest.raises(KeyError):
        cfg.dataset("missing")


def test_config_hash_and_pins():
    cfg = _cfg()
    assert cfg.config_hash() == _cfg().config_hash()
    assert cfg.config_hash() != dataclasses.replace(cfg, zoo_seed=0).config_hash()
    # Pinned revisions are full commit hashes.
    assert len(BERT_MINI.revision) == 40
    assert all(len(d.revision) == 40 for d in cfg.datasets)


def test_hash_helpers():
    assert canonical_hash({"b": 1, "a": 2}) == canonical_hash({"a": 2, "b": 1})
    assert derive_seed(1, "x") == derive_seed(1, "x") != derive_seed(1, "y")
    assert 0 <= derive_seed("anything") < 2**31
