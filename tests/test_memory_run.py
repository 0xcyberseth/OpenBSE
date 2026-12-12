"""Tests for testing.memory_run.MemoryRunHandle."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from behavior_engine.core.interfaces import PerTokenActivations, RunHandle
from behavior_engine.testing.memory_run import MemoryRunHandle


def _outputs(n=5):
    return pd.DataFrame(
        {
            "input_index": np.arange(n),
            "input_id": [f"i{k}" for k in range(n)],
            "generated_n_tokens": np.arange(n) + 3,
            "next_topk_ids": pd.Series([[1, 2, 3]] * n, dtype=object),
        }
    )


def _acts(n=5, h=4):
    rng = np.random.default_rng(0)
    return {
        ("hs_001", "mean"): rng.normal(size=(n, h)),
        ("hs_001", "last"): rng.normal(size=(n, h)),
        ("hs_004", "mean"): rng.normal(size=(n, h + 1)),
    }


def make(**kw):
    return MemoryRunHandle("r1", _outputs(), activations=_acts(), **kw)


def test_protocol_and_basics():
    h = make()
    assert isinstance(h, RunHandle)
    assert h.run_id == "r1"
    assert h.layers() == ["hs_001", "hs_004"]
    assert h.activations(1).shape == (5, 4)
    assert h.activations("hs_004").shape == (5, 5)
    assert h.activations(1, "last", dtype=np.float64).dtype == np.float64
    assert h.activations(1).dtype == np.float32


def test_manifest_built():
    m = make().manifest
    assert m.status == "complete"
    assert m.n_inputs == 5
    assert m.n_hidden_states == 5
    assert m.layer_keys == {"1": "hs_001", "4": "hs_004"}
    assert m.hidden_sizes == {"hs_001": 4, "hs_004": 5}
    assert m.pools == ["mean", "last"]
    assert m.config["generation"]["max_new_tokens"] == 7
    assert m.config["model"]["task"] == "causal_lm"
    assert m.environment == {}


def test_manifest_config_and_eos():
    cfg = {"model": {"task": "causal_lm"}, "x": 1}
    m = make(config=cfg, generation_eos_ids=[3, 5]).manifest
    assert m.config == cfg
    assert m.environment == {"generation_eos_ids": "3,5"}


def test_given_manifest_used():
    base = make().manifest
    h = MemoryRunHandle("r1", _outputs(), activations=_acts(), manifest=base)
    assert h.manifest is base


def test_negative_selectors_and_errors():
    h = make()
    np.testing.assert_array_equal(h.activations(-1), h.activations(4))
    with pytest.raises(KeyError, match="available"):
        h.activations(2)
    with pytest.raises(KeyError, match="hs_001"):
        h.activations(-2)  # hs_003 not captured
    with pytest.raises(KeyError):
        h.activations(99)
    with pytest.raises(KeyError, match="pool"):
        h.activations(1, "first")
    with pytest.raises(KeyError):
        h.activations("module:foo")


def test_negative_selector_without_hs_keys():
    h = MemoryRunHandle("r", _outputs(), activations={("mod_a.b", "mean"): np.zeros((5, 2))})
    assert h.manifest.n_hidden_states is None
    assert h.layers() == ["mod_a.b"]
    assert h.activations("module:a.b").shape == (5, 2)
    with pytest.raises(KeyError):
        h.activations(-1)


def test_copies():
    h = make()
    o = h.outputs()
    o.loc[0, "generated_n_tokens"] = 99
    o.loc[0, "next_topk_ids"].append(7)
    assert h.outputs().loc[0, "generated_n_tokens"] == 3
    assert h.outputs().loc[0, "next_topk_ids"] == [1, 2, 3]
    p = h.probe_items()
    p.loc[0, "text"] = "zzz"
    assert h.probe_items().loc[0, "text"] == ""
    a = h.activations(1)
    a[:] = 0
    assert np.abs(h.activations(1)).sum() > 0
    src = _acts()
    h2 = MemoryRunHandle("r", _outputs(), activations=src)
    src[("hs_001", "mean")][:] = 0
    assert np.abs(h2.activations(1)).sum() > 0
    out = _outputs()
    h3 = MemoryRunHandle("r", out)
    out.loc[0, "input_id"] = "changed"
    assert h3.outputs().loc[0, "input_id"] == "i0"


def test_default_probe_items():
    p = make().probe_items()
    assert p["input_id"].tolist() == [f"i{k}" for k in range(5)]
    assert p["input_index"].tolist() == list(range(5))


def test_per_token():
    pt = {"hs_001": {2: np.ones((3, 4)), 0: np.zeros((2, 4))}}
    h = make(per_token=pt)
    v = h.per_token(1)
    assert isinstance(v, PerTokenActivations)
    assert v.input_indices == [0, 2]
    assert v.get(2).shape == (3, 4)
    with pytest.raises(KeyError):
        v.get(1)
    assert h.manifest.per_token_input_indices == [0, 2]
    with pytest.raises(KeyError, match="per-token"):
        h.per_token(4)
    with pytest.raises(KeyError):
        make().per_token(1)


def test_validation_errors():
    with pytest.raises(ValueError, match="sorted"):
        MemoryRunHandle("r", _outputs().iloc[::-1].reset_index(drop=True))
    with pytest.raises(ValueError, match="sorted"):
        o = _outputs()
        o["input_index"] = [0, 1, 2, 4, 5]
        MemoryRunHandle("r", o)
    with pytest.raises(ValueError, match="input_index"):
        MemoryRunHandle("r", _outputs().drop(columns="input_index"))
    with pytest.raises(ValueError, match="shape"):
        MemoryRunHandle("r", _outputs(), activations={("hs_001", "mean"): np.zeros((4, 3))})
    with pytest.raises(ValueError, match="shape"):
        MemoryRunHandle("r", _outputs(), activations={("hs_001", "mean"): np.zeros(5)})
    with pytest.raises(ValueError, match="canonical"):
        MemoryRunHandle("r", _outputs(), activations={("module:x", "mean"): np.zeros((5, 2))})
    with pytest.raises(ValueError, match="pool"):
        MemoryRunHandle("r", _outputs(), activations={("hs_001", "max"): np.zeros((5, 2))})
    with pytest.raises(ValueError, match="floating"):
        MemoryRunHandle("r", _outputs(), activations={("hs_001", "mean"): np.zeros((5, 2), int)})
    with pytest.raises(ValueError, match="run_id"):
        MemoryRunHandle("", _outputs())


def test_empty_run():
    h = MemoryRunHandle("r", _outputs(0))
    assert h.manifest.n_inputs == 0
    assert h.layers() == []
