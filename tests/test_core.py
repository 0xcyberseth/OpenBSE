from __future__ import annotations

import pandas as pd
import pytest

from behavior_engine.core import (
    CaptureSpec,
    ConfigError,
    DetectorResult,
    GenerationSpec,
    LayerError,
    ModelSpec,
    ProbeItem,
    ProbeSet,
    ProbeSetRef,
    RunConfig,
    get_detector,
    hidden_index,
    layer_key,
    list_detectors,
    module_name,
    register_detector,
    resolve_index,
)
from behavior_engine.core.registry import unregister_detector


def _cfg(**kw) -> RunConfig:
    base = dict(
        model=ModelSpec("m"),
        probe_set=ProbeSetRef("p", "1"),
        capture=CaptureSpec(layers=(1, -1, "module:transformer.h.0.mlp")),
    )
    base.update(kw)
    return RunConfig(**base)


class TestRunConfig:
    def test_roundtrip_and_hash_stable(self):
        cfg = _cfg()
        cfg.validate()
        again = RunConfig.from_dict(cfg.to_dict())
        assert again == cfg
        assert again.config_hash() == cfg.config_hash()
        assert len(cfg.config_hash()) == 64

    def test_hash_ignores_tags_and_device(self):
        a = _cfg()
        b = _cfg(tags=("x",), model=ModelSpec("m", device="cuda"))
        assert a.config_hash() == b.config_hash()

    def test_hash_changes_with_semantics(self):
        assert _cfg().config_hash() != _cfg(seed=1).config_hash()
        assert _cfg().config_hash() != _cfg(model=ModelSpec("m", revision="abc")).config_hash()

    @pytest.mark.parametrize(
        "kw",
        [
            dict(batch_size=0),
            dict(max_length=0),
            dict(top_k=0),
            dict(capture=CaptureSpec(layers=(1, 1))),
            dict(capture=CaptureSpec(layers=("transformer.h.0",))),
            dict(capture=CaptureSpec(layers=(True,))),
            dict(capture=CaptureSpec(pools=("max",))),
            dict(capture=CaptureSpec(layers=(1,), pools=())),
            dict(capture=CaptureSpec(per_token_inputs=-1)),
            dict(generation=GenerationSpec(num_samples=2)),
            dict(generation=GenerationSpec(max_new_tokens=-1)),
            dict(generation=GenerationSpec(do_sample=True, temperature=0)),
            dict(generation=GenerationSpec(do_sample=True, top_p=0)),
            dict(generation=GenerationSpec(do_sample=True, top_k=-1)),
            dict(capture=CaptureSpec(layers=(1,), generated_pools=("mean",))),
            dict(
                capture=CaptureSpec(layers=(1,), generated_pools=("first",)),
                generation=GenerationSpec(max_new_tokens=4),
            ),
            dict(
                capture=CaptureSpec(generated_pools=("mean",)),
                generation=GenerationSpec(max_new_tokens=4),
            ),
            dict(model=ModelSpec("m", task="seq_cls"), generation=GenerationSpec(max_new_tokens=4)),
            dict(model=ModelSpec("m", task="nope")),
            dict(model=ModelSpec("")),
            dict(generation=GenerationSpec(do_sample="false")),
            dict(batch_size=8.5),
            dict(batch_size=True),
            dict(seed="1"),
            dict(probe_set=ProbeSetRef("p", 1)),
            dict(model=ModelSpec("m", trust_remote_code="no")),
            dict(capture=CaptureSpec(per_token_inputs=1.0)),
            dict(generation=GenerationSpec(temperature="1")),
        ],
    )
    def test_invalid(self, kw):
        with pytest.raises(ConfigError):
            _cfg(**kw).validate()

    def test_float_coercion_hash(self):
        a = _cfg(generation=GenerationSpec(temperature=1, top_p=1))
        b = _cfg(generation=GenerationSpec(temperature=1.0, top_p=1.0))
        assert a.config_hash() == b.config_hash()
        assert isinstance(a.generation.temperature, float)

    def test_from_dict_yaml_scalars(self):
        for sub, key, val in (("probe_set", "version", 2), ("model", "revision", 1234567)):
            d = _cfg().to_dict()
            d[sub][key] = val
            with pytest.raises(ConfigError, match="quote"):
                RunConfig.from_dict(d)
        for key, val in (("tags", "foo"),):
            bad = _cfg().to_dict()
            bad[key] = val
            with pytest.raises(ConfigError):
                RunConfig.from_dict(bad)
        bad = _cfg().to_dict()
        bad["capture"]["layers"] = 6
        with pytest.raises(ConfigError):
            RunConfig.from_dict(bad)
        with pytest.raises(ConfigError, match="quote"):
            _cfg(model=ModelSpec("m", revision=5)).validate()

    def test_from_dict_string_bool_rejected(self):
        d = _cfg().to_dict()
        d["generation"]["do_sample"] = "false"
        with pytest.raises(ConfigError):
            RunConfig.from_dict(d)

    def test_from_dict_rejects_unknown_and_missing(self):
        d = _cfg().to_dict()
        d["bogus"] = 1
        with pytest.raises(ConfigError):
            RunConfig.from_dict(d)
        d = _cfg().to_dict()
        del d["model"]
        with pytest.raises(ConfigError):
            RunConfig.from_dict(d)
        d = _cfg().to_dict()
        d["capture"]["bogus"] = 1
        with pytest.raises(ConfigError):
            RunConfig.from_dict(d)


class TestLayers:
    def test_keys(self):
        assert layer_key(3) == "hs_003"
        assert layer_key(-1, 13) == "hs_012"
        assert layer_key("module:model.layers.2.mlp") == "mod_model.layers.2.mlp"
        assert layer_key("hs_004") == "hs_004"
        assert layer_key(layer_key("module:a.b")) == "mod_a.b"
        assert hidden_index("hs_012") == 12 and hidden_index("mod_x") is None
        assert module_name("mod_a.b") == "a.b" and module_name("hs_001") is None

    @pytest.mark.parametrize("bad", [True, 1.0, "x", "module:", "module:a/b", "mod_"])
    def test_bad(self, bad):
        with pytest.raises(LayerError):
            layer_key(bad)

    def test_range(self):
        assert resolve_index(-4, 4) == 0
        with pytest.raises(LayerError):
            resolve_index(4, 4)
        with pytest.raises(LayerError):
            resolve_index(-5, 4)
        with pytest.raises(LayerError):
            layer_key(-1)
        with pytest.raises(LayerError):
            layer_key(9, 4)


class TestProbeSet:
    def test_hash_and_frame(self):
        items = (ProbeItem("a", "hi", 1, {"domain": "x"}), ProbeItem("b", "yo"))
        ps = ProbeSet("s", "1", items)
        assert ps.content_hash == ProbeSet("other", "9", items).content_hash
        assert ps.content_hash != ProbeSet("s", "1", items[::-1]).content_hash
        f = ps.to_frame()
        assert list(f.columns) == ["input_index", "input_id", "text", "label", "metadata_json"]
        assert f.label.iloc[0] == "1" and pd.isna(f.label.iloc[1])

    def test_items_deeply_immutable(self):
        meta = {"a": {"b": [1, 2]}}
        it = ProbeItem("x", "t", None, meta)
        h = ProbeSet("s", "1", (it,)).content_hash
        meta["a"]["b"].append(3)  # caller's dict is copied
        with pytest.raises(TypeError):
            it.metadata["a"] = 1  # type: ignore[index]
        with pytest.raises(TypeError):
            it.metadata["a"]["c"] = 1  # type: ignore[index]
        assert ProbeSet("s", "1", (it,)).content_hash == h
        assert it.to_dict()["metadata"] == {"a": {"b": [1, 2]}}

    @pytest.mark.parametrize(
        "kw",
        [
            dict(id=""),
            dict(label=True),
            dict(label=1.5),
            dict(metadata={"x": object()}),
            dict(metadata={"x": float("nan")}),
        ],
    )
    def test_item_validation(self, kw):
        args = dict(id="a", text="t", label=None, metadata={}) | kw
        with pytest.raises(ValueError):
            ProbeItem(**args)

    def test_items_picklable_and_copyable(self):
        import copy
        import dataclasses
        import pickle

        ps = ProbeSet("s", "1", (ProbeItem("x", "t", 1, {"a": {"b": [1, 2]}}),))
        for clone in (pickle.loads(pickle.dumps(ps)), copy.deepcopy(ps)):
            assert clone == ps and clone.content_hash == ps.content_hash
            with pytest.raises(TypeError):
                clone.items[0].metadata["a"] = 1  # type: ignore[index]
        assert dataclasses.asdict(ps.items[0])["metadata"]["a"]["b"] == (1, 2)
        with pytest.raises(TypeError):
            del ps.items[0].metadata._d  # type: ignore[attr-defined]

    def test_kind_validated(self):
        with pytest.raises(ValueError):
            ProbeSet("s", "1", (), kind="bogus")

    def test_duplicate_ids(self):
        with pytest.raises(ValueError):
            ProbeSet("s", "1", (ProbeItem("a", "x"), ProbeItem("a", "y")))


class TestDetectorContract:
    def test_result_requires_score(self):
        with pytest.raises(ValueError):
            DetectorResult(pd.DataFrame({"x": [1]}), pd.DataFrame(), {})
        with pytest.raises(ValueError):
            DetectorResult(pd.DataFrame({"score": [1]}), pd.DataFrame({"x": [1]}), {})
        DetectorResult(pd.DataFrame({"score": [1.0]}), pd.DataFrame(), {"p": 0.5})

    def test_registry(self):
        class Dummy:
            name = "dummy"
            requires: set[str] = {"outputs"}

            def fit(self, reference):
                pass

            def score(self, run):
                return DetectorResult(pd.DataFrame({"score": []}), pd.DataFrame(), {})

        try:
            register_detector("dummy_test")(Dummy)
            assert "dummy_test" in list_detectors()
            assert isinstance(get_detector("dummy_test"), Dummy)
            with pytest.raises(ValueError):
                register_detector("dummy_test")(lambda: Dummy())
            with pytest.raises(KeyError):
                get_detector("nope_nope")
        finally:
            unregister_detector("dummy_test")
