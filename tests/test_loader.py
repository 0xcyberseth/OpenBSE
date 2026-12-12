"""Tests for harness.loader (tiny offline models, CPU)."""

from __future__ import annotations

import copy
import dataclasses
import json
import shutil

import pytest
import torch
from transformers import AutoTokenizer

from behavior_engine.core import ConfigError, ModelSpec
from behavior_engine.harness import load_model, weights_checksum
from behavior_engine.harness import loader as loader_mod
from behavior_engine.harness.loader import LoadedModel, config_hash, max_positions, tokenizer_hash
from behavior_engine.testing.tiny import make_tiny_model


@pytest.fixture(scope="module")
def specs(tiny_models, tiny_bert_base):
    return {
        "gpt2": ModelSpec(str(tiny_models["gpt2"]), task="causal_lm"),
        "llama": ModelSpec(str(tiny_models["llama"]), task="causal_lm"),
        "bert": ModelSpec(str(tiny_models["bert"]), task="seq_cls"),
        "bert_base": ModelSpec(str(tiny_bert_base), task="base"),
    }


EXPECTED_CLASS = {
    "gpt2": "GPT2LMHeadModel",
    "llama": "LlamaForCausalLM",
    "bert": "BertForSequenceClassification",
    "bert_base": "BertModel",
}


@pytest.mark.parametrize("arch", ["gpt2", "llama", "bert", "bert_base"])
def test_load_all_archs(specs, arch):
    lm = load_model(specs[arch])
    assert isinstance(lm, LoadedModel)
    assert lm.model_class == EXPECTED_CLASS[arch] == type(lm.model).__name__
    assert not lm.model.training
    assert all(not m.training for m in lm.model.modules())
    assert all(not p.requires_grad for p in lm.model.parameters())
    assert lm.spec == specs[arch]
    assert lm.revision is None  # local path, no explicit revision
    assert lm.device == torch.device("cpu")
    assert lm.checksum.startswith("sha256:") and len(lm.checksum) == len("sha256:") + 64
    assert lm.tokenizer.pad_token is not None
    enc = lm.tokenizer(["hello"], return_tensors="pt")
    with torch.no_grad():
        out = lm.model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            output_hidden_states=True,
        )
    assert lm.n_hidden_states == len(out.hidden_states) == 4


def test_dtype_kwarg_matches_installed_transformers():
    import transformers
    from packaging.version import Version

    expected = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    assert loader_mod._dtype_kwarg_name() == expected


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_load_dtype(specs, dtype):
    spec = ModelSpec(specs["gpt2"].name_or_path, dtype=dtype)
    lm = load_model(spec)
    want = getattr(torch, dtype)
    assert all(p.dtype == want for p in lm.model.parameters())


def test_checksum_deterministic_and_sensitive(specs):
    a = load_model(specs["gpt2"])
    b = load_model(specs["gpt2"])
    assert a.checksum == b.checksum == weights_checksum(a.model)
    param = dict(b.model.named_parameters())["transformer.h.1.mlp.c_fc.weight"]
    with torch.no_grad():
        old = param[0, 0].item()
        param[0, 0] += 1e-3
    assert weights_checksum(b.model) != a.checksum
    with torch.no_grad():
        param[0, 0] = old
    assert weights_checksum(b.model) == a.checksum


def test_checksum_differs_between_models_and_dtypes(specs):
    f32 = load_model(specs["gpt2"])
    bf16 = load_model(ModelSpec(specs["gpt2"].name_or_path, dtype="bfloat16"))
    llama = load_model(specs["llama"])
    assert len({f32.checksum, bf16.checksum, llama.checksum}) == 3
    # bf16 hashing is deterministic too (raw bytes via uint8 view)
    assert weights_checksum(bf16.model) == bf16.checksum


def test_checksum_includes_names_and_shapes():
    a = torch.nn.Linear(2, 3, bias=False)
    with torch.no_grad():
        a.weight.copy_(torch.arange(6.0).reshape(3, 2))
    b = torch.nn.Linear(3, 2, bias=False)  # same bytes, different shape
    with torch.no_grad():
        b.weight.copy_(torch.arange(6.0).reshape(2, 3))
    assert weights_checksum(a) != weights_checksum(b)
    c = torch.nn.Sequential(a)  # same tensor, different name
    assert weights_checksum(a) != weights_checksum(c)


def _copy_with_tokenizer(src, dst, *, drop_pad: bool, drop_eos: bool):
    from transformers import AutoTokenizer

    shutil.copytree(src, dst)
    tok = AutoTokenizer.from_pretrained(src)
    if drop_pad:
        tok.pad_token = None
    if drop_eos:
        tok.eos_token = None
    tok.save_pretrained(dst)
    return dst


def test_pad_token_falls_back_to_eos(tiny_models, tmp_path):
    path = _copy_with_tokenizer(tiny_models["gpt2"], tmp_path / "m", drop_pad=True, drop_eos=False)
    lm = load_model(ModelSpec(str(path)))
    assert lm.tokenizer.pad_token == lm.tokenizer.eos_token == "[EOS]"
    assert lm.tokenizer.pad_token_id == lm.tokenizer.eos_token_id


def test_no_pad_and_no_eos_raises(tiny_models, tmp_path):
    path = _copy_with_tokenizer(tiny_models["gpt2"], tmp_path / "m", drop_pad=True, drop_eos=True)
    with pytest.raises(ValueError, match="neither a pad token nor an eos token"):
        load_model(ModelSpec(str(path)))


def test_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_model(ModelSpec(str(tmp_path / "nope")))
    with pytest.raises(FileNotFoundError):
        load_model(ModelSpec("./definitely/not/here"))


def test_invalid_spec_raises():
    with pytest.raises(ConfigError):
        load_model(ModelSpec("x", task="nope"))  # type: ignore[arg-type]


def test_device_auto_requires_accelerate(specs, monkeypatch):
    real = loader_mod.importlib.util.find_spec
    monkeypatch.setattr(
        loader_mod.importlib.util,
        "find_spec",
        lambda name, *a: None if name == "accelerate" else real(name, *a),
    )
    spec = ModelSpec(specs["gpt2"].name_or_path, device="auto")
    with pytest.raises(ImportError, match="accelerate"):
        load_model(spec)


def test_local_revision_reported_when_given(specs):
    spec = ModelSpec(specs["gpt2"].name_or_path, revision="v1")
    assert load_model(spec).revision == "v1"


def test_hub_revision_uses_commit_hash(specs, monkeypatch):
    """For hub ids the resolved commit hash wins over spec.revision when exposed."""
    real_auto = loader_mod._auto_class

    def fake_auto(task, commit):
        cls = real_auto(task)

        class Wrapper:
            @staticmethod
            def from_pretrained(name, **kw):
                m = cls.from_pretrained(name, **kw)
                if commit is not None:
                    m.config._commit_hash = commit
                return m

        return Wrapper

    monkeypatch.setattr(loader_mod, "_is_local_path", lambda name: False)
    monkeypatch.setattr(loader_mod, "_auto_class", lambda task: fake_auto(task, "abc123"))
    spec = ModelSpec(specs["gpt2"].name_or_path, revision="main")
    assert load_model(spec).revision == "abc123"
    monkeypatch.setattr(loader_mod, "_auto_class", lambda task: fake_auto(task, None))
    assert load_model(spec).revision == "main"


def test_is_local_path_heuristic(tmp_path):
    assert loader_mod._is_local_path(str(tmp_path))
    assert loader_mod._is_local_path("./x")
    assert loader_mod._is_local_path("/abs/x")
    assert loader_mod._is_local_path("a/b/c")
    assert not loader_mod._is_local_path("org/model")
    assert not loader_mod._is_local_path("gpt2")


# --------------------------------------------------------------------------
# pad-less checkpoints
# --------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ["gpt2", "llama"])
@pytest.mark.parametrize("task", ["causal_lm", "seq_cls"])
def test_padless_checkpoint_gets_pad_ids(tmp_path, arch, task):
    path = make_tiny_model(arch, tmp_path / "m", task=task, pad_token=False)
    saved = json.loads((path / "config.json").read_text())
    assert saved.get("pad_token_id") is None
    assert AutoTokenizer.from_pretrained(path).pad_token is None
    lm = load_model(ModelSpec(str(path), task=task))
    eos = lm.tokenizer.eos_token_id
    assert lm.tokenizer.pad_token == "[EOS]" and lm.tokenizer.pad_token_id == eos
    assert lm.model.config.pad_token_id == eos
    gen = getattr(lm.model, "generation_config", None)
    if gen is not None:
        assert gen.pad_token_id == eos


def test_existing_pad_ids_are_kept(specs):
    lm = load_model(specs["gpt2"])
    assert lm.tokenizer.pad_token_id == lm.model.config.pad_token_id == 0
    assert lm.model.generation_config.pad_token_id == 0


def test_generation_config_pad_filled_only_when_missing(tiny_models, tmp_path):
    from transformers import GenerationConfig

    path = tmp_path / "m"
    shutil.copytree(tiny_models["gpt2"], path)
    GenerationConfig(pad_token_id=None, eos_token_id=3).save_pretrained(path)
    assert load_model(ModelSpec(str(path))).model.generation_config.pad_token_id == 0
    GenerationConfig(pad_token_id=5, eos_token_id=3).save_pretrained(path)
    assert load_model(ModelSpec(str(path))).model.generation_config.pad_token_id == 5


def test_padless_batched_seq_cls_forward_works(tmp_path):
    """Without the pad fix HF raises 'Cannot handle batch sizes > 1' for these models."""
    path = make_tiny_model("llama", tmp_path / "m", task="seq_cls", pad_token=False)
    lm = load_model(ModelSpec(str(path), task="seq_cls"))
    enc = lm.tokenizer(["ab", "longer text"], padding=True, return_tensors="pt")
    with torch.no_grad():
        assert lm.model(**enc).logits.shape == (2, 3)


# --------------------------------------------------------------------------
# model identity: tokenizer hash, config hash, attention implementation
# --------------------------------------------------------------------------


def _is_hash(h):
    return isinstance(h, str) and h.startswith("sha256:") and len(h) == len("sha256:") + 64


@pytest.mark.parametrize("arch", ["gpt2", "llama", "bert", "bert_base"])
def test_identity_fields_stable_across_loads_and_paths(specs, arch, tmp_path):
    a = load_model(specs[arch])
    b = load_model(specs[arch])
    shutil.copytree(specs[arch].name_or_path, tmp_path / "elsewhere")
    c = load_model(dataclasses.replace(specs[arch], name_or_path=str(tmp_path / "elsewhere")))
    for lm in (a, b, c):
        assert _is_hash(lm.tokenizer_hash) and _is_hash(lm.model_config_hash)
        assert lm.attn_implementation == lm.model.config._attn_implementation
        assert isinstance(lm.attn_implementation, str)
    assert a.tokenizer_hash == b.tokenizer_hash == c.tokenizer_hash
    assert a.model_config_hash == b.model_config_hash == c.model_config_hash
    assert a.tokenizer_hash == tokenizer_hash(a.tokenizer)
    assert a.model_config_hash == config_hash(a.model.config)


def test_tokenizer_hash_ignores_call_state_and_padding_side(specs):
    lm = load_model(specs["gpt2"])
    before = tokenizer_hash(lm.tokenizer)
    # tokenizing with padding/truncation rewrites the backend's padding/truncation state
    raw = lm.tokenizer.backend_tokenizer.to_str()
    lm.tokenizer(["abc", "a"], padding="max_length", truncation=True, max_length=4)
    assert lm.tokenizer.backend_tokenizer.to_str() != raw  # the raw JSON did drift
    lm.tokenizer.padding_side = "left"
    lm.tokenizer.truncation_side = "left"
    try:
        assert tokenizer_hash(lm.tokenizer) == before
    finally:
        lm.tokenizer.padding_side = "right"
        lm.tokenizer.truncation_side = "right"


def test_tokenizer_hash_sensitive_to_specials_vocab_and_template(specs):
    base = load_model(specs["gpt2"]).tokenizer
    h0 = tokenizer_hash(base)
    tok = copy.deepcopy(base)
    tok.eos_token = "[SEP]"  # different special token
    assert tokenizer_hash(tok) != h0
    tok = copy.deepcopy(base)
    tok.add_tokens(["zz"])  # vocabulary change
    assert tokenizer_hash(tok) != h0
    tok = copy.deepcopy(base)
    tok.chat_template = "{{ messages }}"
    assert tokenizer_hash(tok) != h0
    assert tokenizer_hash(copy.deepcopy(base)) == h0
    # gpt2 and llama tiny tokenizers are identical; bert differs (template, specials)
    assert tokenizer_hash(load_model(specs["llama"]).tokenizer) == h0
    assert tokenizer_hash(load_model(specs["bert"]).tokenizer) != h0


def test_tokenizer_hash_pad_fallback_differs_from_real_pad(tmp_path):
    with_pad = load_model(ModelSpec(str(make_tiny_model("gpt2", tmp_path / "a"))))
    padless = load_model(ModelSpec(str(make_tiny_model("gpt2", tmp_path / "b", pad_token=False))))
    assert with_pad.tokenizer_hash != padless.tokenizer_hash
    assert with_pad.checksum == padless.checksum  # same seed, gpt2 has no padding_idx


def test_tokenizer_hash_slow_tokenizer():
    class Slow:
        is_fast = False
        chat_template = None

        def __init__(self, vocab, specials):
            self._vocab, self.special_tokens_map = vocab, specials

        def get_vocab(self):
            return dict(self._vocab)

    a = Slow({"a": 0, "b": 1}, {"eos_token": "b"})
    assert _is_hash(tokenizer_hash(a))
    assert tokenizer_hash(a) == tokenizer_hash(Slow({"b": 1, "a": 0}, {"eos_token": "b"}))
    assert tokenizer_hash(a) != tokenizer_hash(Slow({"a": 0, "b": 2}, {"eos_token": "b"}))
    assert tokenizer_hash(a) != tokenizer_hash(Slow({"a": 0, "b": 1}, {"eos_token": "a"}))


def test_config_hash_sensitive_to_config_changes(specs, tmp_path):
    a = load_model(specs["gpt2"])
    path = tmp_path / "m"
    shutil.copytree(specs["gpt2"].name_or_path, path)
    cfg = json.loads((path / "config.json").read_text())
    cfg["layer_norm_epsilon"] = 1e-3
    (path / "config.json").write_text(json.dumps(cfg))
    b = load_model(ModelSpec(str(path)))
    assert b.model_config_hash != a.model_config_hash
    assert b.checksum == a.checksum and b.tokenizer_hash == a.tokenizer_hash
    assert load_model(specs["llama"]).model_config_hash != a.model_config_hash


def test_config_hash_ignores_volatile_keys(specs):
    a = load_model(specs["gpt2"])
    bf16 = load_model(dataclasses.replace(specs["gpt2"], dtype="bfloat16"))
    assert bf16.model_config_hash == a.model_config_hash  # dtype excluded
    cfg = copy.deepcopy(a.model.config)
    cfg._name_or_path = "/some/other/place"
    cfg.transformers_version = "0.0.1"
    assert config_hash(cfg) == a.model_config_hash
    cfg.n_layer = 7
    assert config_hash(cfg) != a.model_config_hash
    assert {"_name_or_path", "transformers_version", "_commit_hash", "dtype", "torch_dtype"} <= (
        loader_mod.CONFIG_HASH_EXCLUDED_KEYS
    )


def test_config_hash_excludes_volatile_keys_when_nested():
    class Cfg:
        def __init__(self, d):
            self.d = d

        def to_dict(self):
            return self.d

    a = Cfg({"x": 1, "text_config": {"y": 2, "_name_or_path": "a"}, "dtype": "float32"})
    b = Cfg({"text_config": {"_name_or_path": "b", "y": 2}, "x": 1, "dtype": "bfloat16"})
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash(Cfg({"x": 1, "text_config": {"y": 3}}))


def test_attn_implementation_reported(specs):
    lm = load_model(specs["llama"])
    assert lm.attn_implementation in ("eager", "sdpa", "flash_attention_2", "flex_attention")


def test_max_positions():
    from types import SimpleNamespace

    assert max_positions(SimpleNamespace(max_position_embeddings=64)) == 64
    assert max_positions(SimpleNamespace(n_positions=32)) == 32
    assert max_positions(SimpleNamespace()) is None
    assert max_positions(None) is None
    assert max_positions(SimpleNamespace(max_position_embeddings=None, n_positions=16)) == 16


@pytest.mark.parametrize("arch", ["gpt2", "llama", "bert"])
def test_tiny_models_have_128_positions(specs, arch):
    assert max_positions(load_model(specs[arch]).model.config) == 128


def test_make_tiny_model_rejects_bad_options(tmp_path):
    with pytest.raises(ValueError, match="pad_token=False"):
        make_tiny_model("bert", tmp_path / "a", pad_token=False)
    with pytest.raises(ValueError, match="unknown arch"):
        make_tiny_model("t5", tmp_path / "b")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown task"):
        make_tiny_model("gpt2", tmp_path / "c", task="seq2seq")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bert"):
        make_tiny_model("bert", tmp_path / "d", task="causal_lm")
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


def test_tiny_gpt2_seq_cls_honours_num_labels(tmp_path):
    path = make_tiny_model("gpt2", tmp_path / "m", task="seq_cls", num_labels=5)
    lm = load_model(ModelSpec(str(path), task="seq_cls"))
    assert lm.model_class == "GPT2ForSequenceClassification"
    assert lm.model.config.num_labels == 5
